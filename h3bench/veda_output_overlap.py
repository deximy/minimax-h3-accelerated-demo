"""Overlap one host-staged Ulysses output exchange with query-subset FA4.

Keep the original student, head batches, predictor GEMMs and full masks. Only
the query axis of the attention kernel is partitioned. Configuration and map
construction deliberately import neither torch nor Miowtion.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import inspect
import os
from pathlib import Path

from .veda_pipeline import MODEL_MODULE, MODEL_SHA256

OVERLAP_ENV = "H3BENCH_ULYSSES_OUTPUT_OVERLAP"
TRANSPORT_ENV = "H3BENCH_ULYSSES_TRANSPORT"
MODE = "query-halves"
TILE_SIZE = 128

# The read-only feasibility target, including every dependency of the private
# preparation helpers and the SM8x kernel/launch-cache determinism argument.
MIOWTION_SHA256 = {
    "veda/attention.py": "aa58f17347e91c8347c8c6c2586a170d6ad8eca02474330dde595687420849eb",
    "veda/plan.py": "c90b262e500adae01513678b4318b017655aa08e2ea839f7fe7cf6b3fa7d5762",
    "veda/tiling.py": "ff4c61c3f90a32d7efa402761d13678b5890d8224156454a5393f5ebea24c1a8",
    "veda/mask.py": "0e58b797a535b5ac8c639c0d9cab6e0bd0716dd1fab58b342ab61d5063dabc3a",
    "veda/predictor.py": "747a92472071740bf2ea74d1f9244850687a0da01af2e6939dce26debef33109",
    "kernels/fa4.py": "9c6fabc6c532532a49a9fa43da3fcc951193e3af4c52de3e7ed342386741f9f3",
    "kernels/tile_gather_triton.py": "c9f955958b59a7de71f92717a4857a43b59637585fedab00c5781f22182e4a1a",
    "kernels/fa4_sm8x/__init__.py": "25c763c0018b6c39f97428a2c8214652faf4043579dce805ffd559b0ef4b2b3b",
    "kernels/fa4_sm8x/interface.py": "2db27ac666538a74c598f6c3feccf9b0969a7d1db9941947a8bea1ecef0acab2",
    "kernels/fa4_sm8x/flash_fwd.py": "a2e543e5a35f20747df059f692210791047f36af8cf483b788f79cef543c4fdc",
    "kernels/fa4_sm8x/flash_bwd.py": "0d7fffb59e3013d0e24172f7c897f9a0fec71549c62ed1b1b29e19358b33038c",
    "kernels/fa4_sm8x/block_sparsity.py": "9b539633f15a8475c873dfff30ee7090144b466cc6bed4665c6149c0c7d66cdf",
    "kernels/fa4_sm8x/block_sparse_utils.py": "69b7a955e7a7cb756b0b475241e771feba7497670b570dd5ddb279e2b51ac7ad",
}


def validate_environment(environment=None):
    environment = os.environ if environment is None else environment
    if OVERLAP_ENV not in environment:
        return None
    if environment[OVERLAP_ENV] != MODE:
        raise ValueError(f"{OVERLAP_ENV} must be exactly {MODE!r}")
    for name in ("H3BENCH_ULYSSES_PIPELINE_GROUPS", "H3BENCH_ULYSSES_PIPELINE_TRANSPORT"):
        if name in environment:
            raise ValueError(f"{OVERLAP_ENV} and {name} are mutually exclusive")
    if environment.get(TRANSPORT_ENV) != "host-staged":
        raise ValueError(f"{OVERLAP_ENV} requires {TRANSPORT_ENV}=host-staged")
    return MODE


def check_source_files(root):
    """Fail closed against the exact Miowtion source used by the study."""
    for name, expected in MIOWTION_SHA256.items():
        if hashlib.sha256((Path(root) / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Miowtion {name} differs from the verified output-overlap target")


def _check_signature(function, expected, source):
    signature = inspect.signature(function)
    plain = signature.replace(
        parameters=[p.replace(annotation=inspect.Parameter.empty) for p in signature.parameters.values()],
        return_annotation=inspect.Signature.empty)
    if (str(plain) != expected
            or Path(inspect.getsourcefile(inspect.unwrap(function))).resolve() != source.resolve()):
        raise RuntimeError(f"Miowtion helper {function.__qualname__} has an unverified signature or source")


@functools.cache
def verify_miowtion():
    """Run once before retaining any private helper or building any maps."""
    from miowtion.kernels import fa4, tile_gather_triton
    from miowtion.veda import attention, mask, plan, predictor, tiling

    root = Path(attention.__file__).resolve().parents[1]
    check_source_files(root)
    for function, signature, filename in (
        (attention._chunk_heads, "(tile_layout, collect_bytes)", "veda/attention.py"),
        (attention._gather_and_pool, "(x, tile_layout, heads, second=None)", "veda/attention.py"),
        (attention._gather, "(x, tile_layout, heads)", "veda/attention.py"),
        (attention._extra_features, "(predictor, tile_layout, sq_q, var_k, rows=None)", "veda/attention.py"),
        (attention.ClipTiling.__init__, "(self, layout, config, device, condition_spans=())", "veda/attention.py"),
        (tiling.least_padding_shape, "(grid)", "veda/tiling.py"),
        (mask.column_blocks, "(layout, target_budget, ref_budget=None)", "veda/mask.py"),
        (attention.ClipTiling.get, "(self, shape)", "veda/attention.py"),
        (attention.ClipTiling.blocks, "(self, tile_layout)", "veda/attention.py"),
        (plan.TilePlan.head_groups, "(self, layer, device)", "veda/plan.py"),
        (predictor.LayerPredictor.forward,
         "(self, feats_q, feats_k, heads, sq_q=None, var_k=None, log_count=None)", "veda/predictor.py"),
        (mask.select_video_blocks,
         "(scores, layout, blocks, rows=None, rule='topk', cap_mult=4.0)", "veda/mask.py"),
        (mask.dense_block_mask, "(selection, layout, global_rows=True)", "veda/mask.py"),
        (fa4.block_sparse_attention, "(q, k, v, block_mask, layout, return_lse=False)", "kernels/fa4.py"),
        (tile_gather_triton.supports, "(x)", "kernels/tile_gather_triton.py"),
    ):
        _check_signature(function, signature, root / filename)
    if tiling.TILE_SIZE != TILE_SIZE:
        raise ValueError("Veda output overlap requires MIOWTION_TILE_SIZE=128")


@dataclasses.dataclass(frozen=True)
class TilePartition:
    peer: tuple[int, ...]
    own: tuple[int, ...]
    lower_only: tuple[int, ...]
    upper_only: tuple[int, ...]
    straddling: tuple[int, ...]


def partition_tiles(perm, *, seq_len, used, rank, tile_size=TILE_SIZE):
    """Partition actual packed row IDs, computing each straddling tile first.

    This runs only during cache construction. Validate the permutation as
    well: unique used rows are essential to a copy-only scatter without races.
    Condition tiles, target tiles and global tiles use the same packed-row
    ownership rule. Entirely empty tiles belong to the own subset.
    """
    if (type(rank) is not int or rank not in (0, 1)
            or type(seq_len) is not int or seq_len <= 0 or seq_len % 2
            or type(used) is not int or not 0 < used <= seq_len
            or type(tile_size) is not int or tile_size <= 0 or len(perm) % tile_size):
        raise ValueError("Invalid two-rank tile partition dimensions")
    seen = bytearray(used)
    lower, upper, crossing, peer, own = [], [], [], [], []
    for tile in range(len(perm) // tile_size):
        sides = set()
        for row in perm[tile * tile_size:(tile + 1) * tile_size]:
            if type(row) is not int or row < -1 or row >= used:
                raise ValueError("Tile permutation must contain used row IDs or -1 padding")
            if row >= 0:
                if seen[row]:
                    raise ValueError("Duplicate row in tile permutation")
                seen[row] = 1
                sides.add(int(row >= seq_len // 2))
        if sides == {0}:
            lower.append(tile)
        elif sides == {1}:
            upper.append(tile)
        elif len(sides) == 2:
            crossing.append(tile)
        (peer if 1 - rank in sides else own).append(tile)
    if not all(seen):
        raise ValueError("Tile permutation does not cover every used row")
    return TilePartition(tuple(peer), tuple(own), tuple(lower), tuple(upper), tuple(crossing))


@dataclasses.dataclass(frozen=True)
class ScatterMap:
    slots: tuple[int, ...]
    valid_slots: tuple[int, ...]
    destination_rows: tuple[int, ...]


def scatter_map(perm, tile_ids, *, tile_size=TILE_SIZE):
    """Subset-local source slots -> original packed rows, excluding padding."""
    if (type(tile_size) is not int or tile_size <= 0 or len(perm) % tile_size
            or len(set(tile_ids)) != len(tile_ids)
            or any(type(t) is not int or not 0 <= t < len(perm) // tile_size for t in tile_ids)):
        raise ValueError("Invalid query tile IDs for scatter")
    slots = tuple(tile * tile_size + offset for tile in tile_ids for offset in range(tile_size))
    valid = tuple(index for index, slot in enumerate(slots) if perm[slot] >= 0)
    return ScatterMap(slots, valid, tuple(perm[slots[index]] for index in valid))


@dataclasses.dataclass(frozen=True)
class QuerySubset:
    tile_ids: object
    slots: object
    valid_slots: object
    destination_rows: object


@dataclasses.dataclass(frozen=True)
class BatchLayout:
    layout: object
    heads: object
    peer: QuerySubset
    own: QuerySubset


@dataclasses.dataclass
class PreparedBatch:
    spec: BatchLayout
    q_tiles: object
    k_tiles: object
    v_tiles: object
    block_mask: object
    logits: object = None  # Retained only by the acceptance check.


@functools.cache
def _scatter_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def scatter(src, dst, source_slots, destination_rows, heads, count,
                src_row_stride, src_head_stride, dst_row_stride, dst_head_stride,
                D: tl.constexpr, ROWS: tl.constexpr):
        row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        head = tl.program_id(1)
        dim = tl.arange(0, D)
        source = tl.load(source_slots + row, mask=row < count, other=0)
        destination = tl.load(destination_rows + row, mask=row < count, other=0)
        original_head = tl.load(heads + head)
        bits = tl.load(src + source[:, None] * src_row_stride
                       + head * src_head_stride + dim[None, :], mask=(row < count)[:, None], other=0)
        tl.store(dst + destination[:, None] * dst_row_stride
                 + original_head * dst_head_stride + dim[None, :], bits, mask=(row < count)[:, None])

    return scatter


def scatter_subset(out, tiled, subset, heads):
    """Copy BF16 as int16 bits; no reductions, casts, atomics or padded writes."""
    import torch

    count = subset.valid_slots.numel()
    if count:
        _scatter_kernel()[((count + 31) // 32, heads.numel())](
            tiled.view(torch.int16), out.view(torch.int16), subset.valid_slots,
            subset.destination_rows, heads, count, *tiled.stride()[:2], *out.stride()[:2],
            D=128, ROWS=32)


class QueryHalfAttention:
    """One full student with cached original batches and query/scatter maps."""

    mode = MODE

    def __init__(self, student, rank):
        import torch
        from miowtion.kernels import fa4_sm8x
        from miowtion.veda import attention

        verify_miowtion()
        self.device = torch.device(student.clip.device)
        config = student.clip.config
        if (not student.use_fa4 or not fa4_sm8x.installed()
                or torch.cuda.get_device_capability(self.device) != (8, 0)):
            raise RuntimeError("Veda output overlap requires the installed FA4 SM8x patch on SM80")
        if (config.dense_layers or config.budget_rule != "topk" or config.contiguous_tiles
                or config.zero_order_compensation
                or config.fused_compensation or config.triton_compensation or student.predictor.training):
            raise ValueError("Veda output overlap requires the sparse inference configuration")
        if (rank not in (0, 1) or type(rank) is not int
                or len(student.plan.head_shape) != 50
                or any(len(row) != 14 for row in student.plan.head_shape)):
            raise ValueError("Veda output overlap requires one 50-layer, 14-head rank student")
        self.student, self.rank = student, rank
        self.stream = torch.cuda.current_stream(self.device)
        self.shape = (student.clip.layout.seq_len, 14, 128)
        self.partitions = {}
        self.batches = []
        # Like ClipTiling itself, cache initialization may synchronize. There
        # is no nonzero, tolist, CPU transfer or data-dependent host read in a
        # warmed layer. Layout identity is retained in BatchLayout, preventing
        # id reuse; shapes, device and rank are also part of the cache key.
        for layer in range(len(student.plan.head_shape)):
            batches = []
            for group in student.plan.head_groups(layer, student.clip.device):
                layout = student.clip.get(group.shape)
                key = (id(layout), group.shape, self.shape, str(student.clip.device), rank)
                if key not in self.partitions:
                    perm = layout.perm.detach().cpu().tolist()
                    partition = partition_tiles(perm, seq_len=layout.seq_len, used=layout.used, rank=rank)

                    def subset(ids):
                        mapping = scatter_map(perm, ids)
                        return QuerySubset(*(torch.tensor(values, dtype=torch.long, device=student.clip.device)
                                             for values in (ids, mapping.slots, mapping.valid_slots,
                                                            mapping.destination_rows)))

                    self.partitions[key] = (partition, subset(partition.peer), subset(partition.own))
                _, peer, own = self.partitions[key]
                for heads in group.heads.split(attention._chunk_heads(layout, config.collect_bytes)):
                    batches.append(BatchLayout(layout, heads, peer, own))
            self.batches.append(tuple(batches))

    def _validate(self, q, k, v, layer, out):
        import torch
        from miowtion.kernels import fa4_sm8x, tile_gather_triton

        if (torch.is_grad_enabled() or any(t.requires_grad for t in (q, k, v))
                or torch.cuda.is_current_stream_capturing()):
            raise RuntimeError("Veda output overlap requires eager inference without gradients")
        if torch.cuda.current_stream(q.device) != self.stream:
            raise RuntimeError("Veda output overlap requires one compute stream per device")
        if not fa4_sm8x.installed():
            raise RuntimeError("The FA4 SM8x patch is not installed")
        if (not 0 <= layer < len(self.batches)
                or any(tuple(t.shape) != self.shape or t.dtype != torch.bfloat16
                       or t.device != self.device or not tile_gather_triton.supports(t)
                       or t.stride() != (14 * 384, 384, 1) for t in (q, k, v))
                or k.data_ptr() - q.data_ptr() != 128 * 2
                or v.data_ptr() - q.data_ptr() != 256 * 2
                or tuple(out.shape) != (self.shape[0] + 1, 14, 128)
                or out.dtype != q.dtype or out.device != q.device or not out.is_contiguous()):
            raise ValueError("Veda output overlap requires the original CUDA BF16 packed QKV and output layout")

    def prepare(self, q, k, v, layer, *, capture=False):
        """SparseStudent._attend through dense_block_mask, without head splits.

        In particular, retain global query/key tiles in both feature tensors
        and the predictor GEMM, and slice video rows only for selection.
        """
        import torch
        from miowtion.veda import attention, mask, predictor

        student = self.student
        prepared = []
        for spec in self.batches[layer]:
            layout, heads = spec.layout, spec.heads
            want = student.predictor.second_order_rank
            q_tiles, feats_q, sq_q = (
                attention._gather_and_pool(q, layout, heads, predictor.SECOND_RAW) if want
                else (*attention._gather_and_pool(q, layout, heads), None))
            k_tiles, feats_k, var_k = (
                attention._gather_and_pool(k, layout, heads, predictor.SECOND_CENTRAL) if want
                else (*attention._gather_and_pool(k, layout, heads), None))
            v_tiles = attention._gather(v, layout, heads)
            with torch.no_grad():
                logits = student.predictor.layers[layer](
                    feats_q, feats_k, heads,
                    **attention._extra_features(student.predictor, layout, sq_q, var_k))
                selection = mask.select_video_blocks(
                    logits[:, :layout.n_video_tiles], layout, student.clip.blocks(layout),
                    rule=student.clip.config.budget_rule)
                block_mask = mask.dense_block_mask(selection, layout)
            prepared.append(PreparedBatch(spec, q_tiles, k_tiles, v_tiles, block_mask,
                                           logits if capture else None))
        return tuple(prepared)

    def _phase(self, prepared, out, phase, observer):
        from miowtion.kernels import fa4

        for batch in prepared:
            subset = getattr(batch.spec, phase)
            if not subset.tile_ids.numel():
                continue
            q_part = batch.q_tiles.index_select(0, subset.slots)
            mask_part = batch.block_mask.index_select(1, subset.tile_ids)
            tiled = fa4.block_sparse_attention(
                q_part, batch.k_tiles, batch.v_tiles, mask_part, batch.spec.layout, return_lse=False)
            scatter_subset(out, tiled, subset, batch.spec.heads)
            if observer is not None:
                observer(batch, phase, tiled)

    def peer_phase(self, q, k, v, layer, out, *, capture=False, observer=None):
        self._validate(q, k, v, layer, out)
        out.zero_()  # Includes packed padding and the extra scatter sentinel.
        prepared = self.prepare(q, k, v, layer, capture=capture)
        self._phase(prepared, out, "peer", observer)
        return prepared

    def own_phase(self, prepared, out, *, observer=None):
        # Own maps exclude every straddling tile, hence every peer-range row.
        self._phase(prepared, out, "own", observer)


def destination_major(out):
    """View [S+1,H,D] as the original equal sequence splits, excluding sentinel."""
    seq_len = out.shape[0] - 1
    if seq_len <= 0 or seq_len % 2 or not out.is_contiguous():
        raise ValueError("Output exchange needs contiguous [S+1,H,D] with positive even S")
    return out[:seq_len].view(2, seq_len // 2, *out.shape[1:])


def merge_output(recv, merge_heads):
    """Exactly _usp_output_all_to_all(out[None], head_dim=2)[0]'s merge."""
    world, rows, heads, dim = recv.shape
    if world != 2:
        raise ValueError("Output overlap merge requires two source ranks")
    return merge_heads(recv.view(world, rows, 1, heads, dim)).reshape(1, rows, world * heads, dim)[0]


@dataclasses.dataclass
class ExchangeBuffers:
    out: object
    recv: object
    stream: object
    joined: bool = True
    work: object = None
    shape: tuple = ()

    def issue(self, send, transport):
        # The shared transport records storage on its side streams.
        self.work = transport.exchange_async(send.view(-1), self.recv.view(-1))

    def copy_self(self, send, rank):
        self.recv[rank].copy_(send[rank])

    def wait(self):
        self.work.wait()


_BUFFERS = {}


def _exchange_buffers(q, group):
    import torch

    key = (group, q.device, q.dtype)
    shape = tuple(q.shape)
    stream = torch.cuda.current_stream(q.device)
    buffers = _BUFFERS.get(key)
    if buffers is not None and (not buffers.joined or buffers.stream != stream):
        raise RuntimeError("Output overlap buffers must be joined and reused on the same compute stream")
    if buffers is None or buffers.shape != shape:
        # The previous pair is joined on this stream; retain only the current shape.
        rows, heads, dim = shape
        buffers = ExchangeBuffers(
            torch.empty((2 * rows + 1, heads // 2, dim), device=q.device, dtype=q.dtype),
            torch.empty((2, rows, heads // 2, dim), device=q.device, dtype=q.dtype), stream, shape=shape)
        _BUFFERS[key] = buffers
    return buffers


def exchange_output(engine, q, k, v, layer, transport, buffers, merge_heads):
    """Peer ready -> one async exchange -> own ready -> repair self -> join."""
    if not buffers.joined:
        raise RuntimeError("Output overlap buffers are still in flight")
    buffers.joined = False
    prepared = engine.peer_phase(q, k, v, layer, buffers.out)
    send = destination_major(buffers.out)
    # Cached buffers and work retain the allocations through the join.
    buffers.issue(send, transport)
    try:
        engine.own_phase(prepared, buffers.out)
        buffers.copy_self(send, engine.rank)
    except BaseException:
        buffers.wait()  # Cleanup only; a failed call cannot reuse these buffers.
        raise
    buffers.wait()
    result = merge_output(buffers.recv, merge_heads)
    buffers.work = None
    # wait() enqueues a join, not a host synchronize. The merge and every later
    # reuse follow that join on this one compute stream.
    buffers.joined = True
    return result


def _prepare_output_overlap(implementation, q, k, v, sp, *, cu_seqlens, cu_seqlens_host, max_seqlen):
    """Validate local QKV metadata and allocate before the first transport use."""
    import torch.distributed as dist
    from sglang.multimodal_gen.runtime.distributed.parallel_state import get_ulysses_parallel_rank
    from .veda_backend import output_overlap_context

    if (sp.ulysses_group is None or dist.get_world_size(group=sp.ulysses_group) != 2
            or dist.get_rank(group=sp.ulysses_group) != get_ulysses_parallel_rank()):
        raise ValueError("Output overlap requires the original two-rank Ulysses order")
    state, step, ratio = output_overlap_context(
        implementation, q, k, v, cu_seqlens=cu_seqlens,
        cu_seqlens_host=cu_seqlens_host, max_seqlen=max_seqlen)
    return state, step, ratio, _exchange_buffers(q, sp.ulysses_group)


def _overlapped_veda_received(implementation, q, k, v, transport, prepared, *, qkv_overlap=None):
    """Continue P2o with source-major QKV that has already been exchanged."""
    from sglang.multimodal_gen.runtime.layers import usp
    from .veda_backend import complete_output_overlap_layer

    state, step, ratio, buffers = prepared
    result = exchange_output(state.output_overlap, q, k, v, implementation._veda_layer,
                             transport, buffers, usp.usp_merge_heads)
    evidence = {} if qkv_overlap is None else dict(qkv_overlap=qkv_overlap)
    complete_output_overlap_layer(state, implementation._veda_layer, step=step, ratio=ratio,
                                   device=q.device, **evidence)
    return result


def _overlapped_veda(implementation, q, k, v, *, cu_seqlens, cu_seqlens_host, max_seqlen):
    from sglang.multimodal_gen.runtime.layers import usp
    from .host_staged_a2a import get_transport

    if getattr(usp, "_h3bench_host_staged", False) is not True:
        raise RuntimeError("Veda output overlap requires the installed host-staged USP hook")
    sp = usp.get_sp_group()

    def prepare(first):
        return _prepare_output_overlap(implementation, q, k, v, sp, cu_seqlens=cu_seqlens,
                                       cu_seqlens_host=cu_seqlens_host, max_seqlen=max_seqlen)

    # Construct in the existing agreed first-call protocol. USP's subsequent
    # QKV call sees exactly this entry; there is no second transport or init.
    transport, prepared = get_transport(
        sp, q, usp._h3bench_host_staged_transports, prepare)
    q, k, v = usp._usp_input_all_to_all_packed_qkv(q, k, v)
    return _overlapped_veda_received(implementation, q, k, v, transport, prepared)


def install(module):
    """Intercept the eager core only for the verified Veda implementation."""
    if validate_environment() is None:
        return
    if (module.__name__ != MODEL_MODULE
            or hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != MODEL_SHA256):
        raise RuntimeError("SGLang's MiniMax H3 model differs from the verified output-overlap target")
    decorator = getattr(module, "eager_on_graph", None)
    if not callable(decorator):
        raise RuntimeError("Veda output overlap requires the eager_on_graph breakpoint")
    if hasattr(module, "_h3bench_veda_pipeline_groups"):
        raise RuntimeError("Veda output overlap cannot replace an installed head-group pipeline")
    if getattr(module, "_h3bench_veda_output_overlap", None) == MODE:
        return
    original = module._minimax_h3_attention_core_impl
    original_bcg = module._minimax_h3_attention_core_bcg
    bind_backend = module._minimax_h3_bind_attention_backend

    def overlap_core(
        attention, q, k, v, *, cu_seqlens, cu_seqlens_host, max_seqlen,
        ulysses_active, subblock_sparse_query_block_mask=None, ring_active=False, gate_compress=None,
    ):
        bind_backend(attention, q.dtype)
        if getattr(type(attention._attention_impl), "_h3bench_veda_installed", False) is True:
            if not ulysses_active:
                raise ValueError("Veda output overlap requires active Ulysses with world size 2")
            if ring_active or gate_compress is not None or subblock_sparse_query_block_mask is not None:
                raise ValueError("Veda output overlap does not support Ring, gate compression or SubBlock masks")
            return _overlapped_veda(
                attention._attention_impl, q, k, v, cu_seqlens=cu_seqlens,
                cu_seqlens_host=cu_seqlens_host, max_seqlen=max_seqlen)
        return original(attention, q, k, v, cu_seqlens=cu_seqlens, cu_seqlens_host=cu_seqlens_host,
                        max_seqlen=max_seqlen, ulysses_active=ulysses_active,
                        subblock_sparse_query_block_mask=subblock_sparse_query_block_mask,
                        ring_active=ring_active, gate_compress=gate_compress)

    wrapped = decorator(True)(overlap_core)
    module._h3bench_veda_output_overlap_originals = (original, original_bcg)
    module._minimax_h3_attention_core_impl = overlap_core
    module._minimax_h3_attention_core_bcg = wrapped
    module._h3bench_veda_output_overlap = MODE
    print(f"H3_VEDA_OUTPUT_OVERLAP installed mode={MODE} transport=host-staged", flush=True)
