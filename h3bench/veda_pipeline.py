"""Opt-in head-group Ulysses for Veda, using NCCL or host-staged copy engines.

Only the import hook's enabled branch imports this module in inference workers.
Keep configuration and head-index helpers free of torch so they can be checked
on the benchmark controller. GPU dependencies are imported at execution time.
"""

from __future__ import annotations

from contextlib import nullcontext
import dataclasses
import hashlib
import os
from pathlib import Path
import re

PIPELINE_ENV = "H3BENCH_ULYSSES_PIPELINE_GROUPS"
TRANSPORT_ENV = "H3BENCH_ULYSSES_PIPELINE_TRANSPORT"
MODEL_MODULE = "sglang.multimodal_gen.runtime.models.dits.minimax_h3"
MODEL_SHA256 = "a3307ce217cfb65553b1e2a9b6af0f4c21c7f03c1f12cdcb9eb915145d4c62a8"


def _group_width(heads: int, groups: int) -> int:
    if type(groups) is not int or groups < 2:
        raise ValueError(f"{PIPELINE_ENV} must be an integer >= 2")
    if type(heads) is not int or heads < 1 or heads % groups:
        raise ValueError(f"{PIPELINE_ENV}={groups} must divide the post-exchange head count {heads}")
    return heads // groups


def parse_groups(value: str | None, heads_per_rank: int | None = None) -> int | None:
    """Unset disables the feature; otherwise require unsigned decimal digits.

    Installation precedes model-parallel initialization, so divisibility is
    checked once the metadata builder knows this rank's head count.
    """
    if value is None:
        return None
    if not isinstance(value, str) or re.fullmatch(r"[0-9]+", value) is None:
        raise ValueError(f"{PIPELINE_ENV} must be an integer >= 2, without signs or whitespace")
    groups = int(value)
    if groups < 2:
        raise ValueError(f"{PIPELINE_ENV} must be an integer >= 2")
    if heads_per_rank is not None:
        _group_width(heads_per_rank, groups)
    return groups


def validate_environment(environment=None):
    environment = os.environ if environment is None else environment
    if TRANSPORT_ENV not in environment:
        return None
    value = environment[TRANSPORT_ENV]
    if value != "host-staged":
        raise ValueError(f"{TRANSPORT_ENV} must be exactly 'host-staged', got {value!r}")
    if PIPELINE_ENV not in environment:
        raise ValueError(f"{TRANSPORT_ENV} requires {PIPELINE_ENV}")
    if "H3BENCH_ULYSSES_TRANSPORT" in environment:
        raise ValueError(f"{TRANSPORT_ENV} and H3BENCH_ULYSSES_TRANSPORT are mutually exclusive")
    if parse_groups(environment[PIPELINE_ENV]) is None:
        raise ValueError(f"{TRANSPORT_ENV} requires {PIPELINE_ENV}")
    return value


def group_intervals(first: int, stop: int, groups: int) -> tuple[tuple[int, int], ...]:
    """Split one rank's global head interval into contiguous student intervals."""
    if type(first) is not int or type(stop) is not int or first < 0 or stop <= first:
        raise ValueError("Invalid Veda head interval")
    width = _group_width(stop - first, groups)
    return tuple((first + group * width, first + (group + 1) * width)
                 for group in range(groups))


def head_group_ranges(local_heads: int, world_size: int, groups: int):
    """[group][peer] head ranges for both destination packing and source merging.

    Block (peer, group) is peer * groups + group, exactly as in SGLang's
    destination-major exchange. Only the two-peer transport is supported.
    """
    if type(world_size) is not int or world_size != 2:
        raise ValueError("Veda Ulysses pipelining requires world size 2")
    if type(local_heads) is not int or local_heads < 1 or local_heads % world_size:
        raise ValueError("Local heads must divide evenly across Ulysses peers")
    per_rank = local_heads // world_size
    return tuple(tuple((peer * per_rank + first, peer * per_rank + stop)
                       for peer in range(world_size))
                 for first, stop in group_intervals(0, per_rank, groups))


@dataclasses.dataclass
class _ExchangeBuffers:
    head_ranges: tuple
    send: tuple
    recv: tuple
    out_recv: tuple
    stream: object


_BUFFERS: dict[tuple, _ExchangeBuffers] = {}
_TRANSPORTS: dict[tuple, object] = {}


def _exchange_buffers(q, world_size: int, groups: int) -> _ExchangeBuffers:
    import torch

    key = (tuple(q.shape), q.dtype, q.device, groups)
    stream = torch.cuda.current_stream(q.device)
    cached = _BUFFERS.get(key)
    if cached is not None:
        # Work.wait() orders the compute stream, not the host. Reuse on a
        # different compute stream would need a separate completion event.
        if cached.stream != stream:
            raise RuntimeError("Veda pipeline buffers require one compute stream per device")
        return cached
    rows, heads, dim = q.shape
    ranges = head_group_ranges(heads, world_size, groups)
    width = ranges[0][0][1] - ranges[0][0][0]
    packed_shape = (world_size, rows, width, 3 * dim)
    out_shape = (world_size, rows, width, dim)
    cached = _ExchangeBuffers(
        ranges,
        tuple(torch.empty(packed_shape, dtype=q.dtype, device=q.device) for _ in range(groups)),
        tuple(torch.empty(packed_shape, dtype=q.dtype, device=q.device) for _ in range(groups)),
        tuple(torch.empty(out_shape, dtype=q.dtype, device=q.device) for _ in range(groups)),
        stream,
    )
    _BUFFERS[key] = cached
    return cached


def _prepare_exchange(q, k, v, ulysses_group, groups):
    import torch
    import torch.distributed as dist

    if ulysses_group is None:
        raise ValueError("Veda pipeline requires an initialized Ulysses process group")
    world_size = dist.get_world_size(group=ulysses_group)
    if world_size != 2 or dist.get_backend(ulysses_group) != "nccl":
        raise ValueError("Veda pipeline requires a two-rank NCCL Ulysses process group")
    if (q.ndim != 3 or q.shape != k.shape or q.shape != v.shape
            or q.shape[0] < 1 or q.shape[2] != 128
            or any(t.dtype != torch.bfloat16 or not t.is_cuda or t.device != q.device
                   for t in (q, k, v))):
        raise ValueError("Veda pipeline requires matching CUDA BF16 QKV with head dimension 128")
    head_group_ranges(q.shape[1], world_size, groups)
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Veda pipeline must run at the eager attention graph breakpoint")
    return _exchange_buffers(q, world_size, groups)


def _flat_exchange_tensors(send, recv, world_size):
    # An equal dim-0 split of contiguous tensors is the same byte partition
    # as an equal flat split, even for output's [world * rows, width, dim].
    if (not send.is_contiguous() or not recv.is_contiguous()
            or send.shape[0] % world_size or recv.shape[0] % world_size
            or send.numel() != recv.numel() or send.dtype != recv.dtype or send.device != recv.device):
        raise ValueError("Host-staged pipeline requires contiguous, equal-size/dtype/device tensors with even dim-0 splits")
    return send.view(-1), recv.view(-1)


def pipelined_exchange(q, k, v, *, ulysses_group, groups: int, attend, transport=None):
    """Exchange -> attend(group, q, k, v) -> inverse exchange, with cached slots.

    All inputs precede every output on the transport's FIFO side streams.
    Individual waits let attention overlap later exchanges without a cycle:
    each output's entry follows compute that only waits on an earlier input.
    Final waits and merge order buffer reuse on the single compute stream.
    This entry point is also used by the standalone four-rank exchange check.
    """
    import torch
    import torch.distributed as dist

    buffers = _prepare_exchange(q, k, v, ulysses_group, groups)
    world_size = dist.get_world_size(group=ulysses_group)
    rows, heads, dim = q.shape
    width = heads // (world_size * groups)
    shards = tuple(t.view(rows, world_size, heads // world_size, dim).permute(1, 0, 2, 3)
                   for t in (q, k, v))
    profile = os.environ.get("H3BENCH_PROFILE_ENABLED") == "1"

    def nvtx(label):
        return torch.cuda.nvtx.range("H3_VEDA_PIPELINE/" + label) if profile else nullcontext()

    def exchange(send, recv):
        if transport is None:
            return dist.all_to_all_single(recv, send, group=ulysses_group, async_op=True)
        return transport.exchange_async(*_flat_exchange_tensors(send, recv, world_size))

    input_work = []
    for group in range(groups):
        with nvtx(f"qkv/{group}"):
            first, stop = buffers.head_ranges[group][0]
            for part, tensor in enumerate(shards):
                buffers.send[group][..., part * dim:(part + 1) * dim].copy_(tensor[:, :, first:stop])
            input_work.append(exchange(buffers.send[group], buffers.recv[group]))

    output_work, output_sends = [], []
    for group in range(groups):
        with nvtx(f"attention/{group}"):
            input_work[group].wait()
            packed = buffers.recv[group].view(world_size * rows, width, 3 * dim)
            output = attend(group, *packed.split(dim, dim=-1))
            if (tuple(output.shape) != (world_size * rows, width, dim)
                    or output.dtype != q.dtype or output.device != q.device
                    or not output.is_contiguous()):
                raise ValueError("Veda group output must be contiguous and preserve shape, dtype and device")
        with nvtx(f"output/{group}"):
            # Keep the freshly allocated student outputs alive until all
            # output exchanges have been joined to the compute stream. The
            # transport also records each allocation on its consuming stream.
            output_sends.append(output)
            output_work.append(exchange(output, buffers.out_recv[group].view(world_size * rows, width, dim)))

    for group, work in enumerate(output_work):
        with nvtx(f"wait_output/{group}"):
            work.wait()
    merged = torch.empty((rows, heads, dim), dtype=q.dtype, device=q.device)
    for group in range(groups):
        with nvtx(f"merge/{group}"):
            for peer, (first, stop) in enumerate(buffers.head_ranges[group]):
                merged[:, first:stop].copy_(buffers.out_recv[group][peer])
    return merged


def _pipelined_veda(implementation, q, k, v, *, groups, cu_seqlens, cu_seqlens_host, max_seqlen):
    import torch.distributed as dist
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        get_sp_group, get_ulysses_parallel_rank, get_ulysses_parallel_world_size,
    )
    from .veda_backend import (
        pipeline_context, forward_pipeline_group, complete_pipeline_layer,
    )

    sp = get_sp_group()
    ulysses_group = sp.ulysses_group

    def prepare(first):
        if ulysses_group is None or get_ulysses_parallel_world_size() != 2:
            raise ValueError("Veda Ulysses pipelining requires world size 2")
        if dist.get_rank(group=ulysses_group) != get_ulysses_parallel_rank():
            raise ValueError("Ulysses process-group order differs from the Veda head mapping")
        context = pipeline_context(
            implementation, q, k, v, groups=groups, cu_seqlens=cu_seqlens,
            cu_seqlens_host=cu_seqlens_host, max_seqlen=max_seqlen)
        if first:
            buffers = _prepare_exchange(q, k, v, ulysses_group, groups)
            for send, recv in zip(buffers.send, buffers.recv):
                _flat_exchange_tensors(send, recv, 2)
        return context

    transport = None
    if validate_environment() is not None:
        from .host_staged_a2a import get_transport
        transport, (state, step, ratio) = get_transport(sp, q, _TRANSPORTS, prepare)
    else:
        state, step, ratio = prepare(False)
    layer = implementation._veda_layer
    output = pipelined_exchange(
        q, k, v, ulysses_group=ulysses_group, groups=groups,
        attend=lambda group, qg, kg, vg: forward_pipeline_group(state, layer, group, qg, kg, vg),
        transport=transport)
    complete_pipeline_layer(state, layer, step=step, ratio=ratio, device=q.device)
    return output


def install(module) -> None:
    """Replace both core globals only for the exact verified SGLang source."""
    transport = validate_environment()
    groups = parse_groups(os.environ.get(PIPELINE_ENV))
    if groups is None:
        return
    if (module.__name__ != MODEL_MODULE
            or hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != MODEL_SHA256):
        raise RuntimeError("SGLang's MiniMax H3 model differs from the verified pipeline target")
    decorator = getattr(module, "eager_on_graph", None)
    if not callable(decorator):
        raise RuntimeError("Veda pipeline requires MiniMax H3's eager_on_graph breakpoint")
    if hasattr(module, "_h3bench_veda_pipeline_groups"):
        if (module._h3bench_veda_pipeline_groups != groups
                or module._h3bench_veda_pipeline_transport != transport):
            raise RuntimeError("Veda pipeline group count or transport cannot change after installation")
        return
    original = module._minimax_h3_attention_core_impl
    original_bcg = module._minimax_h3_attention_core_bcg
    bind_backend = module._minimax_h3_bind_attention_backend

    def pipelined_core(
        attention, q, k, v, *, cu_seqlens, cu_seqlens_host, max_seqlen,
        ulysses_active, subblock_sparse_query_block_mask=None, ring_active=False,
        gate_compress=None,
    ):
        # The pinned core binds lazily on the first real QKV. Bind even without
        # Ulysses so an opted-in Veda implementation cannot bypass the check.
        bind_backend(attention, q.dtype)
        if getattr(type(attention._attention_impl), "_h3bench_veda_installed", False) is True:
            if not ulysses_active:
                raise ValueError("Veda pipeline requires active Ulysses with world size 2")
            if (ring_active or gate_compress is not None
                    or subblock_sparse_query_block_mask is not None):
                raise ValueError("Veda pipeline does not support Ring, gate compression or SubBlock masks")
            return _pipelined_veda(
                attention._attention_impl, q, k, v, groups=groups, cu_seqlens=cu_seqlens,
                cu_seqlens_host=cu_seqlens_host, max_seqlen=max_seqlen)
        return original(
            attention, q, k, v, cu_seqlens=cu_seqlens, cu_seqlens_host=cu_seqlens_host,
            max_seqlen=max_seqlen, ulysses_active=ulysses_active,
            subblock_sparse_query_block_mask=subblock_sparse_query_block_mask,
            ring_active=ring_active, gate_compress=gate_compress)

    wrapped = decorator(True)(pipelined_core)
    module._h3bench_veda_pipeline_originals = (original, original_bcg)
    module._minimax_h3_attention_core_impl = pipelined_core
    module._minimax_h3_attention_core_bcg = wrapped
    module._h3bench_veda_pipeline_groups = groups
    module._h3bench_veda_pipeline_transport = transport
    print(f"H3_VEDA_PIPELINE installed groups={groups}" + (f" transport={transport}" if transport else ""), flush=True)
