"""Adapt Miowtion's learned BF16 sparse attention to H3's packed TP/SP path.

The pinned SGLang release has no external-backend registration API. Its Cube
dispatch supplies the required packed-layout metadata and dense token-refiner
exception. Only that dispatch is replaced, explicitly and in memory; no Cube
mask or FlexAttention computation runs in a Veda scenario. Upstream model,
collectives, sampling, text/audio handling and decoding remain in SGLang.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import hashlib
import inspect
import itertools
import json
import math
import os
from pathlib import Path
import re

import torch

from miowtion.h3 import geometry as h3_geometry
from miowtion.h3.layout import VideoSpan
from miowtion.kernels import fa4_sm8x
from miowtion.veda import attention, bundle, mask, plan, tiling

from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_tp_rank, get_tp_world_size, get_ulysses_parallel_rank,
    get_ulysses_parallel_world_size, get_ring_parallel_world_size,
)
from sglang.multimodal_gen.runtime.managers.forward_context import get_forward_context

from .veda_plans import aspect_from_grid

NUM_HEADS = 56
NUM_LAYERS = 50
HEAD_DIM = 128
_BUILDS = itertools.count(1)


def head_range(tp_size: int, tp_rank: int, sp_size: int, sp_rank: int) -> tuple[int, int]:
    """Global head interval after TP projection and destination-major Ulysses."""
    if (tp_size < 1 or sp_size < 1 or NUM_HEADS % (tp_size * sp_size)
            or not 0 <= tp_rank < tp_size or not 0 <= sp_rank < sp_size):
        raise ValueError("Invalid H3 TP/Ulysses head partition")
    count = NUM_HEADS // (tp_size * sp_size)
    start = tp_rank * (NUM_HEADS // tp_size) + sp_rank * count
    return start, start + count


@dataclasses.dataclass(frozen=True)
class PackedVideoLayout:
    """The structural fields consumed by Miowtion's ClipTiling."""

    seq_len: int
    used: int
    spans: tuple[VideoSpan, ...]

    task: str = "t2va"

    @property
    def condition_spans(self) -> tuple[VideoSpan, ...]:
        return self.spans[:-1]

    @property
    def target(self) -> VideoSpan:
        return self.spans[-1]


def packed_layout(packed: dict) -> PackedVideoLayout:
    """Validate SGLang's row streams and expose only visual latent spans.

    Ref2VA omits hybrid keyframes from stream_layout; their prefix length is
    the frozen visual row count minus the explicitly described references.
    Audio update-mask presence identifies the ref2va packing family.
    """
    streams = packed["stream_layout"]
    grid = tuple(int(v) for v in streams["target_shape"])
    if len(grid) != 3 or min(grid) <= 0:
        raise ValueError("Invalid video grid")
    img = packed["img_pos"].detach().cpu().view(-1).long()
    audio = packed["audio_pos"].detach().cpu().view(-1).long()
    text = packed["text_pos"].detach().cpu().view(-1).long()
    update = packed["update_mask"].detach().cpu().view(-1).bool()
    ref2va = "audio_update_mask" in packed
    total = int(packed["seq_len"])
    used = text.numel() + audio.numel() + img.numel()
    bounds = tuple(int(v) for v in packed["cu_seqlens"].detach().cpu().view(-1))
    frozen = img.numel() - math.prod(grid)
    if (frozen < 0 or update.numel() != img.numel()
            or bool(update[:frozen].any()) or not bool(update[frozen:].all())):
        raise ValueError("Visual update mask must describe frozen conditions then target; "
                         "unconditioned T2VA requires every visual row updated")
    if (bounds != (0, used, total) or used > total or total % 64
            or not torch.equal(text, torch.arange(text.numel()))):
        raise ValueError("Packed rows must be contiguous with [0, used, seq_len] bounds")
    # The minimal unconditioned structural schema has no condition fields.
    # Once any descriptor is present, all descriptors are required.
    fields = ("cond_image_shapes", "cond_image_roles", "cond_event_orders", "cond_audio_stream_lens")
    described = any(key in streams for key in fields)
    if frozen or ref2va or described:
        shapes = tuple(tuple(int(v) for v in g) for g in streams[fields[0]])
        roles = tuple(streams[fields[1]])
        events = tuple(streams[fields[2]])
        audio_lens = tuple(int(v) for v in streams[fields[3]])
    else:
        shapes, roles, events, audio_lens = (), (), (), ()
    if (len(shapes) != len(roles) or any(len(g) != 3 or min(g) <= 0 for g in shapes)
            or any(n < 0 for n in audio_lens)):
        raise ValueError("Invalid condition shapes, roles or audio lengths")
    keyframe_rows = frozen - sum(math.prod(g) for g in shapes)
    frame_rows = math.prod(grid[1:])
    if (keyframe_rows < 0 or keyframe_rows % frame_rows
            or keyframe_rows // frame_rows > 2 or (keyframe_rows and not ref2va)):
        raise ValueError("Unaccounted visual rows must be a Ref2VA first/last keyframe prefix")
    cursor = text.numel()
    spans, image_parts, audio_parts = [], [], []
    def visual(shape, role):
        nonlocal cursor
        spans.append(VideoSpan(cursor, shape, role))
        count = math.prod(shape)
        image_parts.append(torch.arange(cursor, cursor + count))
        cursor += count
    for _ in range(keyframe_rows // frame_rows):
        visual((1, *grid[1:]), "keyframe")
    image_index = audio_index = 0
    for kind, index in events:
        if kind == "imgvid" and index == image_index and index < len(shapes):
            role = roles[index]
            allowed = {"dense_prefix": "ref_image", "independent_cube": "ref_video"} if ref2va else {"joint_cube": "keyframe"}
            if role not in allowed:
                raise ValueError(f"Invalid condition role {role!r} for packed family")
            shape = shapes[index]
            if role in ("joint_cube", "dense_prefix") and shape[0] != 1:
                raise ValueError("Keyframe/image conditions must have temporal size 1")
            if role == "joint_cube" and shape[1:] != grid[1:]:
                raise ValueError("Keyframes must share the target spatial grid")
            visual(shape, allowed[role])
            image_index += 1
        elif kind == "audio" and index == audio_index and index < len(audio_lens) and ref2va:
            count = audio_lens[index]
            audio_parts.append(torch.arange(cursor, cursor + count))
            cursor += count
            audio_index += 1
        else:
            raise ValueError(f"Invalid condition event {(kind, index)!r}")
    if image_index != len(shapes) or audio_index != len(audio_lens):
        raise ValueError("Condition event order does not cover every stream")
    if not ref2va and len(shapes) > 2:
        raise ValueError("FL2VA supports at most first and last keyframes")
    ref_audio_rows = sum(audio_lens)
    target_audio_rows = audio.numel() - ref_audio_rows
    if target_audio_rows < 0:
        raise ValueError("Reference audio exceeds packed audio rows")
    if ref2va:
        audio_update = packed["audio_update_mask"].detach().cpu().view(-1).bool()
        if (audio_update.numel() != audio.numel() or bool(audio_update[:ref_audio_rows].any())
                or not bool(audio_update[ref_audio_rows:].all())):
            raise ValueError("Audio update mask must describe references then target audio")
    audio_parts.append(torch.arange(cursor, cursor + target_audio_rows))
    cursor += target_audio_rows
    visual(grid, "target")
    if (cursor != used or not torch.equal(img, torch.cat(image_parts))
            or not torch.equal(audio, torch.cat(audio_parts))):
        raise ValueError("Packed rows must be contiguous [text, keyframes, references, audio, video, padding]")
    task = "ref2va" if ref2va else "fl2va" if frozen else "t2va"
    return PackedVideoLayout(total, used, tuple(spans), task)


def trained_config(loaded, layout, ratios, collect_bytes):
    """Apply trained budgets; 0.1 is only a schedule marker for tile bundles."""
    sparse = {value for value in ratios if value < 1.0}
    target = loaded.target_budget
    if target.tiles is None:
        if sparse != {target.ratio}:
            raise ValueError(f"Launch sparse ratio {sparse} differs from trained target ratio {target.ratio}")
    elif sparse != {0.1} or any(value == 1.0 for value in ratios):
        raise ValueError("Tile-budget predictors require sparse schedule marker 0.1 and no dense steps")
    options = dict(target_budget=target, collect_bytes=collect_bytes)
    if layout.condition_spans:
        ref = loaded.ref_budget
        if ref is None:
            if target.ratio is None:
                raise ValueError("Conditional visual spans require a trained reference budget")
            # Official ComfyUI bundle._budget: absent reference fields use
            # keep_ratio. Conditions are tiled by this adapter's policy.
            ref = mask.Budget(ratio=target.ratio)
        elif not loaded.tile_conditions:
            raise ValueError("Bundle reference budget requires tile_conditions=true")
        options.update(ref_budget=ref, tile_conditions=True)
    return attention.VedaConfig(**options)


def select_bundle_plan(loaded, grid):
    """Use Miowtion geometry and selection, enforcing the native spatial grid."""
    available = loaded.plans.plans
    spatial = tuple(grid[1:])
    from .veda_plans import ASPECTS
    if spatial not in ASPECTS:
        raise ValueError(f"Unsupported requested geometry {grid}; available plans: {list(available)}")
    if len(grid) != 3 or grid[0] < 2 or (grid[0] - 2) % 5:
        raise ValueError(f"Unsupported requested geometry {grid}; available plans: {list(available)}")
    geometry = h3_geometry.geometry_from_latent_t(aspect_from_grid(grid), grid[0])
    aspect = ASPECTS[spatial].replace(":", "x")
    mirror = "x".join(reversed(aspect.split("x")))
    if not any(n.split("_t")[0] in (aspect, mirror) for n in available):
        raise ValueError(f"Unsupported requested geometry {grid}; available plans: {list(available)}")
    searched = loaded.plans.select(geometry)
    if tuple(searched.grid[1:]) != spatial:
        raise ValueError(f"Unsupported requested geometry {grid}; selected {searched.geometry} "
                         f"grid {searched.grid}; available plans: {list(available)}")
    return searched


def budget_record(budget):
    if budget is None:
        return None
    return {"kind": "ratio" if budget.tiles is None else "tiles",
            "value": budget.ratio if budget.tiles is None else budget.tiles}


# Reuse the rank predictor between requests; pipeline groups slice its weights.
# Loading still forks the CPU RNG exactly as in the sequential path.
@functools.lru_cache(maxsize=NUM_HEADS + 1)
def _load_predictor(path: str, first: int, stop: int, device: str):
    # Loading initializes a temporary CPU module. Do not perturb the sampler's
    # RNG state while replacing those initial parameters with released weights.
    with torch.random.fork_rng(devices=[]):
        loaded = bundle.load(path, device="cpu")
    if (int(loaded.metadata["num_layers"]) != NUM_LAYERS
            or int(loaded.metadata["num_heads"]) != NUM_HEADS
            or int(loaded.metadata["head_dim"]) != HEAD_DIM):
        raise ValueError("Predictor is not the 50-layer, 56-head H3 release")
    for layer in loaded.predictor.layers:
        for name, value in list(layer.named_parameters(recurse=False)):
            if value.shape[0] != NUM_HEADS:
                raise ValueError(f"Predictor parameter {name} lacks the expected head axis")
            layer.register_parameter(name, torch.nn.Parameter(
                value[first:stop].contiguous(), requires_grad=False))
    loaded.predictor.to(device=device, dtype=torch.bfloat16).eval()
    return loaded


@dataclasses.dataclass
class VedaState:
    layout: PackedVideoLayout
    student: attention.SparseStudent | None
    heads: tuple[int, int]
    build: int
    dense_calls: int = 0
    pipeline_groups: int | None = None
    group_students: tuple[attention.SparseStudent, ...] = ()
    pipeline_sparse_calls: int = 0
    output_overlap: object | None = None
    qkv_overlap_calls: int = 0


def build_pipeline_students(clip, searched, predictor, first, stop, groups):
    """Slice the loaded rank predictor and global plan, sharing clip tiling."""
    from .veda_pipeline import group_intervals

    parameters = tuple(predictor.parameters())
    if any(value.shape[0] != stop - first for value in parameters):
        raise ValueError("Pipeline predictor parameters must cover this rank's head interval")
    students = []
    for begin, end in group_intervals(first, stop, groups):
        # Copy module structure with parameter replacements already in the
        # deepcopy memo: no full-weight copies, RNG draws or dtype conversions.
        replacements = {
            id(value): torch.nn.Parameter(value[begin - first:end - first].contiguous(),
                                          requires_grad=False)
            for value in parameters
        }
        group_predictor = copy.deepcopy(predictor, replacements)
        local_plan = plan.TilePlan(
            searched.geometry, searched.grid, searched.shapes,
            [row[begin:end] for row in searched.head_shape], searched.provenance)
        students.append(attention.SparseStudent(clip, local_plan, group_predictor))
    return tuple(students)


def _build(self, *, packed, local_cube_size, topk_ratio_list, num_steps, device, **kwargs):
    ratios = [float(value) for value in topk_ratio_list]
    sparse = {value for value in ratios if value < 1.0}
    if (len(ratios) != num_steps or not all(0 < value <= 1 for value in ratios)
            or len(sparse) != 1):
        raise ValueError("Veda requires one sparse keep ratio and optional dense steps")
    ulysses_size = get_ulysses_parallel_world_size()
    ring_size = get_ring_parallel_world_size()
    pipeline_value = os.environ.get("H3BENCH_ULYSSES_PIPELINE_GROUPS")
    if pipeline_value is not None and (ulysses_size != 2 or ring_size != 1):
        raise ValueError("Veda pipeline requires Ulysses world size 2 and Ring world size 1")
    if ring_size != 1:
        raise ValueError("Veda adapter supports TP and Ulysses, not Ring")
    first, stop = head_range(get_tp_world_size(), get_tp_rank(),
                             ulysses_size, get_ulysses_parallel_rank())
    output_overlap_mode = None
    qkv_overlap_mode = None
    if "H3BENCH_ULYSSES_QKV_OVERLAP" in os.environ:
        from .veda_qkv_overlap import validate_environment
        qkv_overlap_mode = validate_environment()
    if "H3BENCH_ULYSSES_OUTPUT_OVERLAP" in os.environ:
        from .veda_output_overlap import validate_environment
        output_overlap_mode = validate_environment()
        if ulysses_size != 2 or ring_size != 1 or stop - first != 14:
            raise ValueError("Veda output overlap requires TP2, Ulysses world size 2 and Ring world size 1")
        if any(value == 1.0 for value in ratios):
            raise ValueError("Dense steps are not supported by Veda output overlap")
    pipeline_groups = None
    if pipeline_value is not None:
        from .veda_pipeline import parse_groups
        pipeline_groups = parse_groups(pipeline_value, stop - first)
        if any(value == 1.0 for value in ratios):
            raise ValueError("Dense steps are not supported by the Veda pipeline")
    layout = packed_layout(packed)
    loaded = _load_predictor(os.environ["H3BENCH_VEDA_PREDICTOR"], first, stop, str(device))
    searched = select_bundle_plan(loaded, layout.target.grid)
    if (len(searched.head_shape) != NUM_LAYERS
            or any(len(row) != NUM_HEADS for row in searched.head_shape)
            or searched.grid[1:] != layout.target.grid[1:] or tiling.TILE_SIZE != 128):
        raise ValueError("Predictor tile plan does not cover the H3 layers/heads/spatial grid")
    config = trained_config(loaded, layout, ratios,
                            int(os.environ["H3BENCH_VEDA_COLLECT_MIB"]) * 2**20)
    clip = attention.ClipTiling(layout, config, device)
    student = None
    group_students = ()
    if pipeline_groups is None:
        local_plan = plan.TilePlan(
            searched.geometry, searched.grid, searched.shapes,
            [row[first:stop] for row in searched.head_shape], searched.provenance)
        student = attention.SparseStudent(clip, local_plan, loaded.predictor)
    else:
        group_students = build_pipeline_students(
            clip, searched, loaded.predictor, first, stop, pipeline_groups)
    if not fa4_sm8x.installed():
        raise RuntimeError("A100 Veda must execute Miowtion's verified SM8x patch")
    output_overlap = None
    if output_overlap_mode is not None:
        from .veda_output_overlap import QueryHalfAttention
        output_overlap = QueryHalfAttention(student, get_ulysses_parallel_rank())
    from sglang.multimodal_gen.runtime.layers.attention.backends.cube_sparse_attn.backend import (
        CubeSparseAttentionMetadata,
    )
    build = next(_BUILDS)
    print("H3_VEDA_LAYOUT " + json.dumps({
        "backend": "miowtion.veda.fa4_sm8x", "dtype": "bfloat16", "device": str(device),
        "global_heads": [first, stop], "video_grid": layout.target.grid,
        "build": build, "tp_rank": get_tp_rank(), "ulysses_rank": get_ulysses_parallel_rank(),
        "used": layout.used, "seq_len": layout.seq_len,
        "selected_plan": searched.geometry, "searched_grid": searched.grid,
        "plan_rule": "Miowtion nearest latent_t at the same aspect",
        "visual_keep_ratio": config.target_budget.ratio, "num_steps": num_steps,
        "dense_steps": [i for i, value in enumerate(ratios) if value == 1.0],
        "collect_bytes": config.collect_bytes,
        "pipeline_groups": pipeline_groups,
        "output_overlap": output_overlap.mode if output_overlap is not None else None,
        "qkv_overlap": qkv_overlap_mode,
        "tile_size": tiling.TILE_SIZE, "training_visual_keep_ratio": loaded.target_budget.ratio,
        "predictor_storage_dtype": loaded.metadata.get("dtype"),
        "task": layout.task, "predictor_path": os.environ["H3BENCH_VEDA_PREDICTOR"],
        "predictor_variant": loaded.metadata.get("variant"),
        "target_budget": budget_record(config.target_budget),
        "ref_budget": budget_record(config.ref_budget) if layout.condition_spans else None,
        "tile_conditions": bool(layout.condition_spans),
        "condition_spans": [{"start": s.start, "grid": s.grid,
                             "role": "keyframe" if s.role == "keyframe" else "reference"}
                            for s in layout.condition_spans],
    }), flush=True)
    return CubeSparseAttentionMetadata(
        current_timestep=0, topk_ratio_list=ratios,
        precomputed=VedaState(layout, student, (first, stop), build,
                              pipeline_groups=pipeline_groups, group_students=group_students,
                              output_overlap=output_overlap))


def output_overlap_context(self, query, key, value, *, cu_seqlens, cu_seqlens_host, max_seqlen):
    """Validate the original local QKV and sparse schedule before the exchange."""
    ctx = get_forward_context()
    metadata = ctx.attn_metadata
    state = metadata.precomputed
    if (not isinstance(state, VedaState) or state.output_overlap is None
            or state.student is None or state.pipeline_groups is not None or state.group_students
            or state.output_overlap.student is not state.student):
        raise ValueError("Veda output overlap requires its own single-student metadata")
    bounds = tuple(cu_seqlens_host) if cu_seqlens_host is not None else tuple(cu_seqlens.tolist())
    if (bounds != (0, state.layout.used, state.layout.seq_len) or state.layout.seq_len % 2
            or max_seqlen != state.layout.used or state.heads[1] - state.heads[0] != 14
            or any(tuple(t.shape) != (state.layout.seq_len // 2, 28, HEAD_DIM)
                   or t.dtype != torch.bfloat16 or not t.is_cuda or t.device != query.device
                   or t.requires_grad for t in (query, key, value))):
        raise ValueError("Veda output overlap QKV, packing, dtype or TP/SP head mapping mismatch")
    if (torch.is_grad_enabled() or torch.cuda.is_current_stream_capturing()
            or get_ulysses_parallel_world_size() != 2 or get_ring_parallel_world_size() != 1
            or state.output_overlap.rank != get_ulysses_parallel_rank()):
        raise ValueError("Veda output overlap requires eager sparse inference on the original Ulysses rank")
    step, layer = int(ctx.current_timestep), self._veda_layer
    if not 0 <= step < len(metadata.topk_ratio_list) or not 0 <= layer < NUM_LAYERS:
        raise ValueError("Invalid Veda output-overlap timestep or layer")
    ratio = metadata.topk_ratio_list[step]
    if not 0 < ratio < 1.0 or state.dense_calls:
        raise ValueError("Dense steps are not supported by Veda output overlap")
    if state.student.calls != {"sparse": step * NUM_LAYERS + layer, "dense": 0}:
        raise ValueError("Veda output-overlap layers must execute once in denoising order")
    return state, step, ratio


def complete_output_overlap_layer(state, layer, *, step, ratio, device, qkv_overlap=None):
    """Count only a completed query-half path, once per original student layer."""
    if (state.output_overlap is None or state.output_overlap.student is not state.student
            or state.student.calls != {"sparse": step * NUM_LAYERS + layer, "dense": 0}):
        raise ValueError("Veda output overlap completed out of order or without its original student")
    if qkv_overlap is not None:
        if (not qkv_overlap.joined or not qkv_overlap.completed
                or state.qkv_overlap_calls != state.student.calls["sparse"]):
            raise ValueError("Every Veda layer must complete its QKV overlap before counting the layer")
        state.qkv_overlap_calls += 1
    elif state.qkv_overlap_calls:
        raise ValueError("Veda layers cannot mix sequential QKV and QKV overlap")
    state.student.calls["sparse"] += 1
    if layer == NUM_LAYERS - 1:
        print("H3_VEDA_STEP " + json.dumps({
            "device": str(device), "step": step, "visual_keep_ratio": ratio,
            "build": state.build, "tp_rank": get_tp_rank(), "ulysses_rank": get_ulysses_parallel_rank(),
            "sparse_calls": state.student.calls["sparse"], "dense_calls": state.dense_calls,
            "pipeline_groups": state.pipeline_groups, "output_overlap": state.output_overlap.mode,
            "qkv_overlap": qkv_overlap.mode if qkv_overlap is not None else None,
            "qkv_overlap_evidence": qkv_overlap.evidence if qkv_overlap is not None else None,
        }), flush=True)


def pipeline_context(self, query, key, value, *, groups, cu_seqlens, cu_seqlens_host, max_seqlen):
    """Validate the same packed contract before issuing any group exchanges."""
    ctx = get_forward_context()
    metadata = ctx.attn_metadata
    state = metadata.precomputed
    if not isinstance(state, VedaState):
        raise ValueError("Veda requires its own packed metadata; refusing another backend")
    if state.pipeline_groups != groups or len(state.group_students) != groups:
        raise ValueError("Veda metadata and installed pipeline group counts differ")
    bounds = tuple(cu_seqlens_host) if cu_seqlens_host is not None else tuple(cu_seqlens.tolist())
    if (bounds != (0, state.layout.used, state.layout.seq_len)
            or max_seqlen != state.layout.used or state.layout.seq_len % 2
            or query.shape != key.shape or query.shape != value.shape
            or tuple(query.shape) != (state.layout.seq_len // 2, 2 * (state.heads[1] - state.heads[0]), HEAD_DIM)
            or any(t.dtype != torch.bfloat16 or not t.is_cuda or t.device != query.device
                   for t in (query, key, value))):
        raise ValueError("Veda QKV, packing, dtype or TP/SP head mapping mismatch")
    step = int(ctx.current_timestep)
    if not 0 <= step < len(metadata.topk_ratio_list) or not 0 <= self._veda_layer < NUM_LAYERS:
        raise ValueError("Invalid Veda pipeline timestep or layer")
    ratio = metadata.topk_ratio_list[step]
    if not 0 < ratio < 1.0:
        raise ValueError("Dense steps are not supported by the Veda pipeline")
    if state.pipeline_sparse_calls != step * NUM_LAYERS + self._veda_layer:
        raise ValueError("Veda pipeline layers must execute once in denoising order")
    return state, step, ratio


def forward_pipeline_group(state, layer, group, query, key, value):
    """Run one independent student; the layer is counted only after all groups."""
    if (state.pipeline_groups is None or not 0 <= group < state.pipeline_groups
            or len(state.group_students) != state.pipeline_groups or not 0 <= layer < NUM_LAYERS):
        raise ValueError("Invalid Veda pipeline group or layer")
    heads = (state.heads[1] - state.heads[0]) // state.pipeline_groups
    if (query.shape != key.shape or query.shape != value.shape
            or tuple(query.shape) != (state.layout.seq_len, heads, HEAD_DIM)
            or any(t.dtype != torch.bfloat16 or not t.is_cuda or t.device != query.device
                   for t in (query, key, value))):
        raise ValueError("Veda group QKV does not match its global head interval")
    student = state.group_students[group]
    if student.calls != {"sparse": state.pipeline_sparse_calls, "dense": 0}:
        raise ValueError("Veda pipeline group was duplicated or did not execute sparse attention")
    return student(query, key, value, layer)


def complete_pipeline_layer(state, layer, *, step, ratio, device):
    """Join group evidence into one sparse call per original DiT layer."""
    calls = state.pipeline_sparse_calls + 1
    if (state.pipeline_groups is None or len(state.group_students) != state.pipeline_groups
            or any(student.calls != {"sparse": calls, "dense": 0} for student in state.group_students)):
        raise ValueError("Every Veda head group must complete exactly once before counting the layer")
    state.pipeline_sparse_calls = calls
    if layer == NUM_LAYERS - 1:
        print("H3_VEDA_STEP " + json.dumps({
            "device": str(device), "step": step, "visual_keep_ratio": ratio,
            "build": state.build, "tp_rank": get_tp_rank(), "ulysses_rank": get_ulysses_parallel_rank(),
            "sparse_calls": calls, "dense_calls": state.dense_calls,
            "pipeline_groups": state.pipeline_groups,
        }), flush=True)


def _forward(self, query, key, value, *, cu_seqlens, max_seqlen, cu_seqlens_host=None):
    ctx = get_forward_context()
    metadata = ctx.attn_metadata
    state = metadata.precomputed
    if not isinstance(state, VedaState):
        raise ValueError("Veda requires its own packed metadata; refusing another backend")
    if state.pipeline_groups is not None:
        raise ValueError("Sequential Veda attention cannot execute pipeline-enabled metadata")
    if state.output_overlap is not None:
        raise ValueError("Sequential Veda attention cannot execute output-overlap metadata")
    bounds = tuple(cu_seqlens_host) if cu_seqlens_host is not None else tuple(cu_seqlens.tolist())
    if (bounds != (0, state.layout.used, state.layout.seq_len)
            or max_seqlen != state.layout.used
            or query.shape != key.shape or query.shape != value.shape
            or tuple(query.shape) != (state.layout.seq_len, state.heads[1] - state.heads[0], HEAD_DIM)
            or any(t.dtype != torch.bfloat16 or not t.is_cuda for t in (query, key, value))):
        raise ValueError("Veda QKV, packing, dtype or TP/SP head mapping mismatch")
    step = int(ctx.current_timestep)
    ratio = metadata.topk_ratio_list[step]
    if ratio == 1.0:
        output = self._dense_impl.forward_varlen(
            query, key, value, cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen, cu_seqlens_host=cu_seqlens_host)
        state.dense_calls += 1
    else:
        output = state.student(query, key, value, self._veda_layer)
    if self._veda_layer == NUM_LAYERS - 1:
        print("H3_VEDA_STEP " + json.dumps({
            "device": str(query.device), "step": step, "visual_keep_ratio": ratio,
            "build": state.build, "tp_rank": get_tp_rank(), "ulysses_rank": get_ulysses_parallel_rank(),
            "sparse_calls": state.student.calls["sparse"], "dense_calls": state.dense_calls,
            "pipeline_groups": state.pipeline_groups,
        }), flush=True)
    return output


def install(module) -> None:
    """Patch only the exact pinned packed-layout dispatch, with visible logs."""
    expected = os.environ["H3BENCH_VEDA_DISPATCH_SHA256"]
    if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != expected:
        raise RuntimeError("SGLang's Cube dispatch differs from the verified adapter target")
    implementation = module.CubeSparseAttentionImpl
    if hasattr(implementation, "_h3bench_veda_installed"):
        return
    if "cu_seqlens_host" not in inspect.signature(implementation.forward_varlen).parameters:
        raise RuntimeError("Unsupported packed attention signature")
    original_init = implementation.__init__

    @functools.wraps(original_init)
    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if self.softmax_scale != HEAD_DIM**-0.5:
            raise ValueError("Veda requires the native H3 attention softmax scale")
        prefix = kwargs.get("prefix", "")
        matched = re.fullmatch(r"blocks\.(\d+)\.attn", prefix)
        if matched is None or not 0 <= int(matched[1]) < NUM_LAYERS:
            raise ValueError(f"Veda only applies to H3 DiT blocks: {prefix!r}")
        self._veda_layer = int(matched[1])

    implementation.__init__ = initialize
    implementation.forward_varlen = _forward
    def reject_unpacked(self, query, key, value, attn_metadata):
        raise ValueError("The Veda adapter requires H3's checked packed-varlen entry point")
    implementation.forward = reject_unpacked
    module.CubeSparseAttentionMetadataBuilder.build = _build
    # The model-core pipeline checks this class marker, never the Cube enum
    # alone: an unpatched Cube implementation must retain its original core.
    implementation._h3bench_veda_installed = True
    print("H3_VEDA_EXTENSION installed; active only when transformer=cube_sparse_attn "
          "is selected; that dispatch uses Miowtion Veda BF16 FA4 SM8x. "
          "Native dense FA and the text refiner keep their original dispatch.", flush=True)
