"""Overlap token-chunked H3 QKV projection with the shared SYS transport."""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import math
import os
from pathlib import Path

from .p2q_rows import load_whitelist
from .veda_pipeline import MODEL_MODULE, MODEL_SHA256

OVERLAP_ENV = "H3BENCH_ULYSSES_QKV_OVERLAP"
SELF_CHECK_ENV = "H3BENCH_P2Q_RUNTIME_SELF_CHECK"
_RUNTIME_VALIDATED = set()
WHITELIST_ENV = "H3BENCH_P2Q_VALIDATED_ROWS"
MODE = "token-chunks"
TOKEN_CHUNKS, TOKEN_ALIGNMENT = 8, 256
VALIDATED_LOCAL_ROWS = 54816
HIDDEN, LOCAL_HEADS, HEAD_DIM = 5376, 28, 128
LOCAL_WIDTH = LOCAL_HEADS * HEAD_DIM
QKV_WIDTH = 3 * LOCAL_WIDTH


@functools.cache
def _whitelist_rows(path):
    # Cache path resolution too: prepare() and forward checks run per layer.
    return _load_whitelist_once(Path(path).resolve())


@functools.cache
def _load_whitelist_once(path):
    return load_whitelist(path)


def offline_validated(rows, whitelist_path):
    """Validate supplied offline evidence unless all rows require runtime checks."""
    if runtime_self_check_enabled() and os.environ[SELF_CHECK_ENV] == "all":
        return False
    whitelist = frozenset() if whitelist_path is None else _whitelist_rows(whitelist_path)
    return rows == VALIDATED_LOCAL_ROWS or rows in whitelist


def validate_environment(environment=None):
    environment = os.environ if environment is None else environment
    runtime_self_check_enabled(environment)
    if WHITELIST_ENV in environment:
        _whitelist_rows(environment[WHITELIST_ENV])
    if OVERLAP_ENV not in environment:
        return None
    if environment[OVERLAP_ENV] != MODE:
        raise ValueError(f"{OVERLAP_ENV} must be exactly {MODE!r}")
    for name in ("H3BENCH_ULYSSES_PIPELINE_GROUPS", "H3BENCH_ULYSSES_PIPELINE_TRANSPORT"):
        if name in environment:
            raise ValueError(f"{OVERLAP_ENV} and {name} are mutually exclusive")
    for name, value in (("H3BENCH_ULYSSES_TRANSPORT", "host-staged"),
                        ("H3BENCH_ULYSSES_OUTPUT_OVERLAP", "query-halves")):
        if environment.get(name) != value:
            raise ValueError(f"{OVERLAP_ENV} requires {name}={value}")
    return MODE


def runtime_self_check_enabled(environment=None):
    environment = os.environ if environment is None else environment
    if SELF_CHECK_ENV not in environment:
        return False
    if environment[SELF_CHECK_ENV] not in ("1", "all"):
        raise ValueError(f"{SELF_CHECK_ENV} must be exactly '1' or 'all'")
    if environment[SELF_CHECK_ENV] == "all" and WHITELIST_ENV in environment:
        raise ValueError(f"{SELF_CHECK_ENV}=all and {WHITELIST_ENV} are mutually exclusive")
    return True


def shape_evidence(rows):
    """Offline evidence wins except in 'all' mode; runtime successes stay in memory."""
    path = os.environ.get(WHITELIST_ENV)
    if offline_validated(rows, path):
        return "offline"
    if runtime_self_check_enabled() and rows in _RUNTIME_VALIDATED:
        return "runtime"
    return None


def check_shape_once(rows, check, group, *, layer):
    """Collective failure boundary: cache only after both peers pass Phase A."""
    from .host_staged_a2a import agree_or_raise

    evidence = shape_evidence(rows)
    if evidence is not None:
        return evidence
    error = None
    try:
        if not runtime_self_check_enabled():
            raise ValueError(f"QKV Chunk Overlap local rows={rows} have no offline evidence; "
                             f"enable {SELF_CHECK_ENV}=1 for runtime validation")
        if layer != 0:
            raise ValueError(f"QKV Chunk Overlap rows={rows} must first be checked on layer 0, got {layer}")
        check()
    except Exception as exc:
        error = exc  # Explicit distributed boundary; agree_or_raise re-raises.
    agree_or_raise(group, "cpu", error, f"QKV Chunk Overlap runtime shape check rows={rows}")
    _RUNTIME_VALIDATED.add(rows)
    print("H3_P2Q_SHAPE_CHECK " + json.dumps(dict(
        rows=rows, result="byte-identical", evidence="runtime")), flush=True)
    return "runtime"


def _norm_pack(qkv, q_weight, k_weight, eps, cache, positions, send):
    from sglang.kernels.ops.diffusion import fused_inplace_qknorm_rope, pack_qkv_destination_major

    q, k, v = _qkv_views(qkv)
    fused_inplace_qknorm_rope(
        q, k, q_weight, k_weight, cache, positions, is_neox=True, eps=eps,
        head_dim=HEAD_DIM, rope_dim=cache.shape[-1], round_norm_before_rope=True)
    pack_qkv_destination_major(q, k, v, 2, out=send)


def runtime_shape_check(x, linear, q_weight, k_weight, eps, cache, positions):
    """Offline Phase A comparisons on the real input, with production kernels.

    Compare BF16 encodings (including signed zeros and NaN payloads), never
    floating tolerances. Retain two full references and one chunk's projection
    and packed storage. No transfer or random-number consumption occurs.
    """
    import torch

    _validate_inputs(x, q_weight, k_weight, eps, cache, positions)
    rows = x.shape[0]

    def equal(stage, expected, actual, start, stop):
        if (expected.shape != actual.shape or expected.dtype != torch.bfloat16
                or actual.dtype != torch.bfloat16
                or not torch.equal(expected.view(torch.int16), actual.view(torch.int16))):
            raise RuntimeError(f"QKV Chunk Overlap runtime self-check failed: rows={rows}, "
                               f"stage={stage}, chunk=[{start},{stop}); BF16 bytes differ")

    # The 120032-row OOM measured 8.13 GiB reserved but unallocated: release cached blocks.
    torch.cuda.empty_cache()
    raw = linear(x)
    _require_tensor(raw, (rows, QKV_WIDTH), x.dtype, x.device, "self-check full projection")
    for start, stop in chunk_plan(rows):
        part = linear(x[start:stop])
        _require_tensor(part, (stop - start, QKV_WIDTH), x.dtype, x.device, "self-check chunk projection")
        equal("raw projection", raw[start:stop], part, start, stop)
        del part

    packed = torch.empty((2, rows, LOCAL_HEADS // 2, 3 * HEAD_DIM), device=x.device, dtype=x.dtype)
    _norm_pack(raw, q_weight, k_weight, eps, cache, positions, packed)
    for start, stop in chunk_plan(rows):
        part = linear(x[start:stop])
        _require_tensor(part, (stop - start, QKV_WIDTH), x.dtype, x.device, "self-check chunk projection")
        send = torch.empty((2, stop - start, LOCAL_HEADS // 2, 3 * HEAD_DIM), device=x.device, dtype=x.dtype)
        _norm_pack(part, q_weight, k_weight, eps, cache, positions[start:stop], send)
        for name, reference, candidate in zip(("Q norm/RoPE", "K norm/RoPE", "V"),
                                              _qkv_views(raw[start:stop]), _qkv_views(part)):
            equal(name, reference, candidate, start, stop)
        equal("destination-major packed send", packed[:, start:stop], send, start, stop)
        del reference, candidate, part, send


def chunk_plan(rows):
    """Eight nearest equal shares, ties upward; retain the last partial tile."""
    if type(rows) is not int or (rows - 1) // TOKEN_ALIGNMENT < TOKEN_CHUNKS - 1:
        raise ValueError("QKV overlap needs enough rows for eight nonempty 256-aligned chunks")
    available = (rows - 1) // TOKEN_ALIGNMENT
    boundaries = [0]
    for index in range(1, TOKEN_CHUNKS):
        nearest = ((2 * rows * index + TOKEN_CHUNKS * TOKEN_ALIGNMENT)
                   // (2 * TOKEN_CHUNKS * TOKEN_ALIGNMENT)) * TOKEN_ALIGNMENT
        last = (available - (TOKEN_CHUNKS - 1 - index)) * TOKEN_ALIGNMENT
        boundaries.append(min(last, max(boundaries[-1] + TOKEN_ALIGNMENT, nearest)))
    boundaries.append(rows)
    return tuple(zip(boundaries, boundaries[1:]))


def chunk_regions(send, recv, rank, start, stop):
    """Destination-major sends -> source-major row regions, without copies."""
    return (send[1 - rank].view(-1), recv[1 - rank][start:stop].view(-1),
            send[rank].view(-1), recv[rank][start:stop].view(-1))


@dataclasses.dataclass
class QKVBuffers:
    send: tuple
    recv: object
    stream: object
    shape: tuple
    spans: tuple
    joined: bool = True
    works: list = dataclasses.field(default_factory=list)
    completed: int = 0
    evidence: str | None = None
    mode = MODE

    def issue(self, index, transport, rank):
        start, stop = self.spans[index]
        self.works.append(transport.exchange_regions_async(
            *chunk_regions(self.send[index], self.recv, rank, start, stop)))

    def wait(self):
        for work in self.works:
            work.wait()


_BUFFERS = {}


def _exchange_buffers(x, group):
    import torch

    key, shape = (group, x.device, x.dtype), tuple(x.shape)
    stream = torch.cuda.current_stream(x.device)
    buffers = _BUFFERS.get(key)
    if buffers is not None and (not buffers.joined or buffers.stream != stream):
        raise RuntimeError("QKV overlap buffers must be joined and reused on the same compute stream")
    if buffers is None or buffers.shape != shape:
        spans = chunk_plan(shape[0])
        buffers = QKVBuffers(
            tuple(torch.empty((2, stop - start, LOCAL_HEADS // 2, 3 * HEAD_DIM),
                              device=x.device, dtype=x.dtype) for start, stop in spans),
            torch.empty((2, shape[0], LOCAL_HEADS // 2, 3 * HEAD_DIM), device=x.device, dtype=x.dtype),
            stream, shape, spans)
        _BUFFERS[key] = buffers
    return buffers


def _require_tensor(tensor, shape, dtype, device, name):
    if (tuple(tensor.shape) != shape or tensor.dtype != dtype or not tensor.is_cuda
            or tensor.device != device or not tensor.is_contiguous()
            or tuple(tensor.stride()) != tuple(math.prod(shape[i + 1:]) for i in range(len(shape)))):
        raise ValueError(f"QKV overlap {name} has an unexpected shape, dtype, device or stride")


def _validate_inputs(x, q_norm_weight, k_norm_weight, eps, cos_sin_cache, positions):
    import torch
    from .host_staged_a2a import _require_eager

    _require_eager(torch)
    if torch.is_grad_enabled() or x.requires_grad:
        raise ValueError("QKV overlap requires eager inference without gradients")
    if x.ndim != 2:
        raise ValueError("QKV overlap requires x=[T,5376]")
    _require_tensor(x, (x.shape[0], HIDDEN), torch.bfloat16, x.device, "input")
    chunk_plan(x.shape[0])
    for name, weight in (("Q norm weight", q_norm_weight), ("K norm weight", k_norm_weight)):
        _require_tensor(weight, (HEAD_DIM,), x.dtype, x.device, name)
    if (cos_sin_cache.ndim != 2 or cos_sin_cache.shape[0] < 1
            or not 0 < cos_sin_cache.shape[1] <= HEAD_DIM or cos_sin_cache.shape[1] % 2):
        raise ValueError("QKV overlap requires a two-dimensional fused RoPE cache")
    _require_tensor(cos_sin_cache, tuple(cos_sin_cache.shape), x.dtype, x.device, "RoPE cache")
    _require_tensor(positions, (x.shape[0],), torch.int64, x.device, "positions")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("QKV overlap requires a positive finite QK norm epsilon")


def _qkv_views(qkv):
    return tuple(part.view(qkv.shape[0], LOCAL_HEADS, HEAD_DIM) for part in qkv.split(LOCAL_WIDTH, dim=-1))


def pipelined_qkv_exchange(x, linear, q_norm_weight, k_norm_weight, eps, cos_sin_cache,
                           positions, transport, rank, buffers):
    """Project -> fused norm/RoPE -> pack -> issue, then join all eight chunks.

    linear returns a plain [rows,10752] tensor through the caller's linear
    method. The result is the final contiguous [2,T,14,384] receive buffer.
    No environment flags, receive assembly, host waits or alternate kernels.
    """
    import torch

    _validate_inputs(x, q_norm_weight, k_norm_weight, eps, cos_sin_cache, positions)
    if type(rank) is not int or rank not in (0, 1) or rank != transport.rank or x.device.index != transport.device:
        raise ValueError("QKV overlap requires the transport's original two-rank device mapping")
    if not buffers.joined or buffers.stream != torch.cuda.current_stream(x.device):
        raise RuntimeError("QKV overlap buffers must be joined and reused on the same compute stream")
    if buffers.shape != tuple(x.shape) or buffers.spans != chunk_plan(x.shape[0]) or len(buffers.send) != TOKEN_CHUNKS:
        raise ValueError("QKV overlap buffers do not match the token chunk plan")
    _require_tensor(buffers.recv, (2, x.shape[0], LOCAL_HEADS // 2, 3 * HEAD_DIM), x.dtype, x.device, "receive")
    for send, (start, stop) in zip(buffers.send, buffers.spans):
        _require_tensor(send, (2, stop - start, LOCAL_HEADS // 2, 3 * HEAD_DIM), x.dtype, x.device, "chunk send")
    buffers.joined = False
    projected = []  # Retain every GEMM allocation until all current-stream joins.
    try:
        for index, (start, stop) in enumerate(buffers.spans):
            qkv = linear(x[start:stop])
            projected.append(qkv)
            _require_tensor(qkv, (stop - start, QKV_WIDTH), x.dtype, x.device, "projection")
            _norm_pack(qkv, q_norm_weight, k_norm_weight, eps, cos_sin_cache,
                       positions[start:stop], buffers.send[index])
            buffers.issue(index, transport, rank)
    except BaseException:
        buffers.wait()  # Cleanup only; a failed buffer set remains unavailable.
        raise
    buffers.wait()
    buffers.works.clear()
    buffers.joined = True
    buffers.completed += 1
    return buffers.recv


def _validate_layer(module, attention, x):
    import torch
    from sglang.multimodal_gen.runtime.layers.linear import UnquantizedLinearMethod

    if not attention._use_fused_qknorm_rope:
        raise ValueError("QKV overlap requires fused QK norm/RoPE")
    if (attention.hybrid is not None
            and attention._attention_backend_enum is module.AttentionBackendEnum.HYBRID_WINDOW_ATTN_H3):
        raise ValueError("QKV overlap does not support the hybrid window path")
    if (attention.to_gate_compress is not None
            and attention._attention_backend_enum is module.AttentionBackendEnum.VIDEO_SPARSE_ATTN_H3):
        raise ValueError("QKV overlap does not support gate compression")
    # SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS (default -1) needs no check: SGLang's
    # pipelined path returns None for every non-FA backend, and Veda is a Cube backend.
    if (attention.tp_size, attention.num_heads, attention.head_dim, attention.local_inner_dim) != (2, 28, 128, LOCAL_WIDTH):
        raise ValueError("QKV overlap requires the original TP2 local head layout")
    if type(attention.qkv_proj.quant_method) is not UnquantizedLinearMethod:
        raise ValueError("QKV overlap requires qkv_proj.quant_method to be exactly UnquantizedLinearMethod")
    if attention.qkv_proj.bias is not None:
        raise ValueError("QKV overlap requires a bias-free QKV projection")
    _require_tensor(attention.qkv_proj.weight, (QKV_WIDTH, HIDDEN), torch.bfloat16, x.device, "projection weight")
    for name, weight in (("Q norm weight", attention.q_norm.weight), ("K norm weight", attention.k_norm.weight)):
        _require_tensor(weight, (HEAD_DIM,), torch.bfloat16, x.device, name)
    if not math.isfinite(attention.q_norm.eps) or attention.q_norm.eps <= 0:
        raise ValueError("QKV overlap requires a positive finite QK norm epsilon")


def _validate_forward(attention, x, rope_cache, ulysses_active, ring_active,
                      x_prequant, subblock_sparse_query_block_mask):
    if x_prequant is not None or rope_cache is None:
        raise ValueError("QKV overlap requires unquantized input and a RoPE cache")
    if not ulysses_active or ring_active or subblock_sparse_query_block_mask is not None:
        raise ValueError("QKV overlap requires active Ulysses without Ring or SubBlock masks")
    if not isinstance(rope_cache, tuple) or len(rope_cache) != 2:
        raise ValueError("QKV overlap requires the original RoPE pair")
    whitelist_path = os.environ.get(WHITELIST_ENV)
    if x.ndim != 2 or (not offline_validated(x.shape[0], whitelist_path)
                       and not runtime_self_check_enabled()):
        raise ValueError(f"QKV overlap requires the validated local shape [{VALIDATED_LOCAL_ROWS},{HIDDEN}]; "
                         "validate other row counts with scripts/check-qkv-chunk-overlap.py"
                         + (f"; whitelist: {whitelist_path}" if whitelist_path is not None else ""))
    _validate_inputs(x, attention.q_norm.weight, attention.k_norm.weight, attention.q_norm.eps, *rope_cache)


def _overlapped_forward(module, attention, x, *, rope_cache, cu_seqlens, cu_seqlens_host,
                        max_seqlen, ulysses_active, ring_active, x_prequant, subblock_sparse_query_block_mask):
    from sglang.multimodal_gen.runtime.layers import usp
    from .host_staged_a2a import agree_or_raise, get_transport
    from .veda_output_overlap import _prepare_output_overlap, _overlapped_veda_received

    if getattr(usp, "_h3bench_host_staged", False) is not True:
        raise RuntimeError("QKV overlap requires the installed host-staged USP hook")
    sp = usp.get_sp_group()
    validate_layer = getattr(attention, "_h3bench_qkv_overlap_validated", False) is not True

    def prepare(first):
        if validate_layer:
            error = None
            try:
                _validate_layer(module, attention, x)
            except Exception as exc:
                if first:
                    raise  # The transport's first-call preparation agrees on this failure.
                error = exc
            if not first:
                agree_or_raise(sp.cpu_group, "cpu", error, "QKV overlap layer prerequisites")
        # Both ranks run identical code on identically shaped shards; dynamic checks stay local.
        _validate_forward(attention, x, rope_cache, ulysses_active, ring_active,
                          x_prequant, subblock_sparse_query_block_mask)
        buffers = _exchange_buffers(x, sp.ulysses_group)
        # P2o's context reads metadata only. Reinterpret the receive allocation
        # as local pre-exchange QKV to validate [T,28,128] without another buffer.
        local = _qkv_views(buffers.recv.view(x.shape[0], QKV_WIDTH))
        prepared = _prepare_output_overlap(attention._attention_impl, *local, sp, cu_seqlens=cu_seqlens,
                                           cu_seqlens_host=cu_seqlens_host, max_seqlen=max_seqlen)
        return buffers, prepared

    transport, (buffers, prepared) = get_transport(sp, x, usp._h3bench_host_staged_transports, prepare)
    attention._h3bench_qkv_overlap_validated = True  # Only after agreed preparation succeeds.
    buffers.evidence = shape_evidence(x.shape[0])
    if buffers.evidence is None:
        buffers.evidence = check_shape_once(
            x.shape[0], lambda: runtime_shape_check(
                x, lambda part: attention.qkv_proj(part)[0], attention.q_norm.weight,
                attention.k_norm.weight, attention.q_norm.eps, *rope_cache),
            sp.cpu_group, layer=attention._attention_impl._veda_layer)
    recv = pipelined_qkv_exchange(
        x, lambda part: attention.qkv_proj(part)[0], attention.q_norm.weight, attention.k_norm.weight,
        attention.q_norm.eps, *rope_cache, transport, transport.rank, buffers)
    # Exactly USP's source-major reshape and Q/K/V split; no second exchange.
    q, k, v = recv.reshape(2 * x.shape[0], LOCAL_HEADS // 2, 3 * HEAD_DIM).split(HEAD_DIM, dim=-1)
    out = _overlapped_veda_received(attention._attention_impl, q, k, v, transport, prepared, qkv_overlap=buffers)
    out, _ = attention.out_proj(out.reshape(x.shape[0], attention.num_heads * attention.head_dim))
    return out


def _forward(module, original, attention, x, *, rope_cache, cu_seqlens, cu_seqlens_host=None,
             max_seqlen, subblock_sparse_query_block_mask=None, ulysses_active=False,
             ring_active=False, x_prequant=None):
    module._minimax_h3_bind_attention_backend(attention, x.dtype)
    kwargs = dict(rope_cache=rope_cache, cu_seqlens=cu_seqlens, cu_seqlens_host=cu_seqlens_host,
                  max_seqlen=max_seqlen, subblock_sparse_query_block_mask=subblock_sparse_query_block_mask,
                  ulysses_active=ulysses_active, ring_active=ring_active, x_prequant=x_prequant)
    if getattr(type(attention._attention_impl), "_h3bench_veda_installed", False) is True:
        return _overlapped_forward(module, attention, x, **kwargs)
    return original(attention, x, **kwargs)


def install(module):
    if validate_environment() is None:
        return
    if (module.__name__ != MODEL_MODULE
            or hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != MODEL_SHA256):
        raise RuntimeError("SGLang's MiniMax H3 model differs from the verified QKV-overlap target")
    if getattr(module, "_h3bench_veda_qkv_overlap", None) == MODE:
        return
    original = module.MiniMaxH3Attention.forward

    @functools.wraps(original)
    def forward(self, x, **kwargs):
        return _forward(module, original, self, x, **kwargs)

    module._h3bench_veda_qkv_overlap_original = original
    module.MiniMaxH3Attention.forward = forward
    module._h3bench_veda_qkv_overlap = MODE
    print(f"H3_VEDA_QKV_OVERLAP installed mode={MODE} chunks={TOKEN_CHUNKS} alignment={TOKEN_ALIGNMENT}", flush=True)
