"""Opt-in observation of the pinned runtime, without changing its computation.

Normal runs record three pairs of CUDA events per request and worker. Detailed
NVTX and CUDA-profiler control are installed only for separate diagnostic runs.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import ctypes
import functools
import importlib.machinery
import json
import os
from pathlib import Path
import sys
import time

_REQUEST = ContextVar("h3bench_request", default=None)
_PENDING: dict[str, list] = {}
_CAPTURE_ACTIVE = False
_PROFILE = os.environ.get("H3BENCH_PROFILE_ENABLED") == "1"
_DEMO = (
    os.environ.get("H3BENCH_DEMO_METRICS") == "1"
    and os.environ.get("H3BENCH_METRICS_ENABLED") == "1"
)
_DEMO_DRAIN = None
_DEMO_TRANSPORT_COUNTS = {}


def _demo_drain():
    global _DEMO_DRAIN
    if _DEMO_DRAIN is None:
        from .demo.instrument import EventDrain

        _DEMO_DRAIN = EventDrain(emit)
    return _DEMO_DRAIN


_PREFIX = "sglang.multimodal_gen.runtime."
_STAGES = {
    "MiniMaxH3TextEncodingStage": "text_encoder",
    "MiniMaxH3DenoisingStage": "dit_denoise",
    "MiniMaxH3DecodingStage": "vae_decode_and_streaming_encode",
}


def emit(kind: str, value: dict) -> None:
    value = dict(value, pid=os.getpid())
    line = kind + " " + json.dumps(value, separators=(",", ":")) + "\n"
    os.write(sys.stdout.fileno(), line.encode())


def _request_id(batch) -> str:
    value = batch.request_id
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise RuntimeError("Stage measurements require one request per replica")
        value = value[0]
    return str(value)


def _rank() -> int:
    import torch.distributed as dist
    return dist.get_rank() if dist.is_initialized() else -1


def _stage_hook(module) -> None:
    original = module.PipelineStage.__call__

    @functools.wraps(original)
    def measured(self, batch, server_args):
        name = type(self).__name__
        demo_stage = _DEMO and name.startswith("MiniMaxH3") and name.endswith("Stage")
        if name not in _STAGES and not demo_stage:
            return original(self, batch, server_args)
        import torch
        request_id = _request_id(batch)
        token = _REQUEST.set(request_id)
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin = time.perf_counter()
        start.record()
        if demo_stage:
            emit(
                "H3_DEMO_STAGE",
                dict(
                    request_id=request_id, rank=_rank(), stage=name, event="begin", unix=time.time()
                ),
            )
        try:
            value = original(self, batch, server_args)
            end.record()
            finish = time.perf_counter()
            if name in _STAGES:
                _PENDING.setdefault(request_id, []).append((start, end, {
                    "request_id": request_id, "stage": _STAGES[name],
                    "rank": _rank(), "device": torch.cuda.current_device(),
                    "begin_monotonic_s": begin, "end_monotonic_s": finish,
                    "host_wall_s": finish - begin,
                }))
            if demo_stage:
                item = dict(
                    request_id=request_id,
                    rank=_rank(),
                    stage=name,
                    host_wall_s=finish - begin,
                    unix=time.time(),
                )
                emit("H3_DEMO_STAGE", dict(item, event="end"))
                _demo_drain().submit(start, end, "H3_DEMO_STAGE", dict(item, event="cuda"))
            if name == "MiniMaxH3DecodingStage":
                # Drain only at completed output, never at each denoising step.
                end.synchronize()
                for first, last, item in _PENDING.pop(request_id):
                    item["cuda_span_s"] = first.elapsed_time(last) / 1000
                    emit("H3_STAGE_METRIC", item)
                if _DEMO:
                    _demo_drain().drain()
                    calls = _DEMO_TRANSPORT_COUNTS.pop(request_id, 0)
                    emit(
                        "H3_DEMO_TRANSPORT",
                        dict(request_id=request_id, rank=_rank(), host_staged_calls=calls),
                    )
            return value
        finally:
            _REQUEST.reset(token)

    module.PipelineStage.__call__ = measured


def _cuda_bus_id(device: int) -> str:
    # PyTorch and CUDA extensions may load more than one libcudart. Query the
    # driver context actually current on this worker instead of choosing one.
    library = ctypes.CDLL("libcuda.so.1")
    current = library.cuCtxGetDevice
    current.argtypes = [ctypes.POINTER(ctypes.c_int)]
    current.restype = ctypes.c_int
    driver_device = ctypes.c_int()
    if current(ctypes.byref(driver_device)) != 0:
        raise RuntimeError(f"No active CUDA context for logical device {device}")
    function = library.cuDeviceGetPCIBusId
    function.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    function.restype = ctypes.c_int
    value = ctypes.create_string_buffer(64)
    if function(value, len(value), driver_device.value) != 0:
        raise RuntimeError("CUDA did not return the worker's PCI bus ID")
    return value.value.decode()


def _parallel_hook(module) -> None:
    original = module.initialize_model_parallel

    @functools.wraps(original)
    def initialized(*args, **kwargs):
        value = original(*args, **kwargs)
        import torch
        device = torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(device)
        tp, sp = module.get_tp_group(), module.get_sp_group()
        emit("H3_RANK_MAP", {
            "rank": module.get_world_rank(), "cuda_device": device,
            "cuda_bus_id": _cuda_bus_id(device),
            "cuda_uuid": str(getattr(properties, "uuid", "unavailable")),
            "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "tp_ranks": tp.ranks, "sp_ranks": sp.ranks,
            "tp_rank": tp.rank_in_group, "sp_rank": sp.rank_in_group,
            "tp_custom_allreduce_enabled": bool(
                tp.srt_custom_allreduce is not None
                and not tp.srt_custom_allreduce.disabled),
        })
        return value

    module.initialize_model_parallel = initialized


def _encoding_hook(module) -> None:
    cls = module.CudaVideoEncoder
    original_init, original_close = cls.__init__, cls.close

    @functools.wraps(original_init)
    def initialized(self, *args, **kwargs):
        self._h3_started = time.perf_counter()
        self._h3_request = _REQUEST.get()
        return original_init(self, *args, **kwargs)

    @functools.wraps(original_close)
    def closed(self, *args, **kwargs):
        already_finished = self._finished
        begin = time.perf_counter()
        value = original_close(self, *args, **kwargs)
        if not already_finished:
            finish = time.perf_counter()
            emit("H3_MP4_METRIC", {
                "request_id": self._h3_request, "rank": _rank(),
                "output_name": Path(self.save_file_path).name,
                "encoder_window_s": finish - self._h3_started,
                "flush_wait_s": finish - begin,
                "begin_monotonic_s": self._h3_started,
                "end_monotonic_s": finish,
                "frames": self._frames_queued,
                "overlaps_vae": self._h3_request is not None,
            })
        return value

    cls.__init__, cls.close = initialized, closed
    original_save = module.save_outputs

    @functools.wraps(original_save)
    def saved(*args, **kwargs):
        begin = time.perf_counter()
        value = original_save(*args, **kwargs)
        emit("H3_SAVE_METRIC", {
            "request_id": _REQUEST.get(), "rank": _rank(),
            "output_names": [Path(path).name for path in value],
            "save_outputs_wall_s": time.perf_counter() - begin,
        })
        return value

    module.save_outputs = saved


def _vae_hook(module) -> None:
    original = module.DecodingStage._get_vae_decode_fn

    @functools.wraps(original)
    def resolved(self, *args, **kwargs):
        function = original(self, *args, **kwargs)
        source = kwargs.get("decode_fn")
        name = "video_vae_decode" if getattr(source, "__name__", "") == "decode_base" else "audio_vae_decode"

        @functools.wraps(function)
        def decoded(*decode_args, **decode_kwargs):
            request_id = _REQUEST.get()
            if request_id is None:
                return function(*decode_args, **decode_kwargs)
            import torch
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            begin = time.perf_counter()
            start.record()
            value = function(*decode_args, **decode_kwargs)
            end.record()
            finish = time.perf_counter()
            _PENDING.setdefault(request_id, []).append((start, end, {
                "request_id": request_id, "stage": name, "rank": _rank(),
                "device": torch.cuda.current_device(),
                "begin_monotonic_s": begin, "end_monotonic_s": finish,
                "host_wall_s": finish - begin,
            }))
            return value

        return decoded

    module.DecodingStage._get_vae_decode_fn = resolved


def _api_hook(module) -> None:
    original = module.process_generation_batch

    @functools.wraps(original)
    async def processed(scheduler_client, batch, **kwargs):
        token = _REQUEST.set(_request_id(batch))
        begin = time.perf_counter()
        try:
            value = await original(scheduler_client, batch, **kwargs)
            emit("H3_API_METRIC", {
                "request_id": _request_id(batch),
                "generation_and_save_wall_s": time.perf_counter() - begin,
                "server_inference_s": value[1].metrics.total_duration_s,
            })
            return value
        finally:
            _REQUEST.reset(token)

    module.process_generation_batch = processed


def _wrap_nvtx(owner, name: str, label) -> None:
    original = getattr(owner, name)

    @functools.wraps(original)
    def ranged(*args, **kwargs):
        if not _CAPTURE_ACTIVE:
            return original(*args, **kwargs)
        import torch
        text = label(*args, **kwargs) if callable(label) else label
        torch.cuda.nvtx.range_push(text)
        try:
            return original(*args, **kwargs)
        finally:
            torch.cuda.nvtx.range_pop()

    setattr(owner, name, ranged)


def _communication_hook(module) -> None:
    for name in ("all_reduce", "all_gather", "broadcast", "all_to_all_4D"):
        def label(self, *args, _method=name, **kwargs):
            role = "TP" if self.unique_name.startswith("tp_group") else (
                "SP" if self.unique_name.startswith("sp_group") else "OTHER_COMM")
            return f"H3_{role}/{_method}"
        _wrap_nvtx(module.GroupCoordinator, name, label)


def _usp_hook(module) -> None:
    for name in ("_usp_all_to_all_single", "_usp_all_to_all_single_varlen", "_usp_all_gather"):
        _wrap_nvtx(module, name, "H3_SP/" + name.removeprefix("_usp_"))


def _dense_hook(module) -> None:
    _wrap_nvtx(module.FlashAttentionImpl, "forward_varlen", "H3_ATTENTION/Dense")


def _sparse_hook(module) -> None:
    _wrap_nvtx(module.SparseStudent, "__call__", "H3_ATTENTION/Veda_with_predictor")


def _sparse_kernel_hook(module) -> None:
    _wrap_nvtx(module, "block_sparse_attention", "H3_ATTENTION_KERNEL/Veda_FA4")


def _output_overlap_hook(module) -> None:
    _wrap_nvtx(module, "exchange_output", "H3_ATTENTION/Veda_with_predictor")
    for name in ("issue", "copy_self", "wait"):
        _wrap_nvtx(module.ExchangeBuffers, name, "H3_SP/all_to_all_single")
    _wrap_nvtx(module, "merge_output", "H3_SP/all_to_all_single")


def _qkv_overlap_hook(module) -> None:
    for name in ("issue", "wait"):
        _wrap_nvtx(module.QKVBuffers, name, "H3_SP/all_to_all_single")


def _denoise_hook(module) -> None:
    original = module.MiniMaxH3DenoisingStage._profile_denoising_step
    first = int(os.environ.get("H3BENCH_PROFILE_FIRST_STEP", "10"))
    count = int(os.environ.get("H3BENCH_PROFILE_STEP_COUNT", "2"))
    skip_requests = int(os.environ.get("H3BENCH_PROFILE_SKIP_REQUESTS", "0"))
    step_timing = os.environ.get("H3BENCH_PROFILE_STEP_TIMING") == "1"
    request_number = 0
    timings = []

    @contextmanager
    def profiled(self, step_index, *, batch):
        global _CAPTURE_ACTIVE
        nonlocal request_number
        import torch
        import torch.distributed as dist
        if step_index == 0:
            request_number += 1
            timings.clear()
        capture_request = request_number > skip_requests
        if step_index == first and capture_request:
            torch.cuda.synchronize()
            dist.barrier()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            _CAPTURE_ACTIVE = True
            torch.cuda.nvtx.range_push("H3_CAPTURE")
            emit("H3_PROFILE_START", {"rank": _rank(), "step": step_index,
                                     "request_id": _request_id(batch)})
        active = _CAPTURE_ACTIVE
        if active:
            torch.cuda.nvtx.range_push(f"H3_STEP/{step_index}")
        if step_timing:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            host_start = time.perf_counter()
        try:
            with original(self, step_index, batch=batch):
                yield
        finally:
            if step_timing:
                end.record()
                timings.append((start, end, step_index, time.perf_counter() - host_start))
            if active:
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_pop()
            capture_end = capture_request and step_index == first + count - 1
            if step_timing and (capture_end or step_index == 49):
                end.synchronize()
                for begin_event, end_event, index, host_span in timings:
                    emit("H3_PROFILE_STEP_TIMING", {
                        "request_id": _request_id(batch), "request_number": request_number,
                        "rank": _rank(), "step": index,
                        "profiled": capture_request and first <= index < first + count,
                        "cuda_span_s": begin_event.elapsed_time(end_event) / 1000,
                        "host_enqueue_s": host_span,
                    })
                timings.clear()
            if capture_end:
                dist.barrier()
                torch.cuda.synchronize()
                emit("H3_PROFILE_DONE", {"rank": _rank(), "step": step_index,
                                        "request_id": _request_id(batch)})
                # Every worker records completion before any worker can end
                # the Nsight session, which terminates the target group.
                dist.barrier()
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_pop()
                _CAPTURE_ACTIVE = False
                torch.cuda.cudart().cudaProfilerStop()
                # A diagnostic prefix is intentionally not a generated video.
                # The owning runner stops its entire process group after all
                # workers reach this point and Nsight flushes the short trace.
                while True:
                    time.sleep(1)

    module.MiniMaxH3DenoisingStage._profile_denoising_step = profiled


_HOOKS = {
    _PREFIX + "pipelines_core.stages.base": _stage_hook,
    _PREFIX + "pipelines_core.stages.decoding": _vae_hook,
    _PREFIX + "distributed.parallel_state": _parallel_hook,
    _PREFIX + "entrypoints.utils": _encoding_hook,
    _PREFIX + "entrypoints.openai.utils": _api_hook,
}
if _PROFILE:
    _HOOKS.update({
        _PREFIX + "distributed.group_coordinator": _communication_hook,
        _PREFIX + "layers.usp": _usp_hook,
        _PREFIX + "layers.attention.backends.flash_attn": _dense_hook,
        _PREFIX + "pipelines_core.stages.model_specific_stages.minimax_h3.stages.denoising": _denoise_hook,
        "miowtion.veda.attention": _sparse_hook,
        "miowtion.kernels.fa4": _sparse_kernel_hook,
        "h3bench.veda_output_overlap": _output_overlap_hook,
        "h3bench.veda_qkv_overlap": _qkv_overlap_hook,
    })
    if os.environ.get("H3BENCH_PROFILE_DETAIL") == "1":
        from .profile_detail import install_detail_hooks
        install_detail_hooks(_HOOKS)


def _demo_transport_hook(module):
    original = module.HostStagedA2A._enqueue_exchange

    @functools.wraps(original)
    def observed(self, *args, **kwargs):
        value = original(self, *args, **kwargs)
        request_id = _REQUEST.get()
        if request_id is not None:
            _DEMO_TRANSPORT_COUNTS[request_id] = _DEMO_TRANSPORT_COUNTS.get(request_id, 0) + 1
        return value

    module.HostStagedA2A._enqueue_exchange = observed


if _DEMO:
    _HOOKS["h3bench.host_staged_a2a"] = _demo_transport_hook

    def _demo_denoise_hook(module):
        from .demo.instrument import denoise_hook

        denoise_hook(module, sys.modules[__name__])

    _HOOKS[_PREFIX + "pipelines_core.stages.model_specific_stages.minimax_h3.stages.denoising"] = (
        _demo_denoise_hook
    )


class _Loader(importlib.machinery.SourceFileLoader):
    def __init__(self, fullname, path, wrapped=None):
        super().__init__(fullname, path)
        self.wrapped = wrapped or importlib.machinery.SourceFileLoader(fullname, path)

    def create_module(self, spec):
        return self.wrapped.create_module(spec)

    def wrap_before_hooks(self, loader):
        self.wrapped = loader(self.name, self.path, self.wrapped)

    def exec_module(self, module):
        self.wrapped.exec_module(module)
        _HOOKS[module.__name__](module)


class _Finder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in _HOOKS:
            return None
        if ((fullname == _PREFIX + "layers.usp" and "H3BENCH_ULYSSES_TRANSPORT" in os.environ)
                or (fullname == _PREFIX + "models.dits.minimax_h3" and any(name in os.environ for name in (
                    "H3BENCH_ULYSSES_PIPELINE_GROUPS", "H3BENCH_ULYSSES_OUTPUT_OVERLAP", "H3BENCH_ULYSSES_QKV_OVERLAP")))):
            from .veda_hook import _next_spec
            spec = _next_spec(self, fullname, path, target)
        else:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or not isinstance(spec.loader, importlib.machinery.SourceFileLoader):
            raise ImportError("Measurements require the pinned source-based runtime")
        spec.loader = _Loader(fullname, spec.origin, spec.loader)
        return spec


def install() -> None:
    if _DEMO and _PROFILE:
        raise ValueError("Demo metrics and profiling are mutually exclusive")
    # Environment validation may import these torch-free adapters before the
    # measurement finder. Wrap them now; model replacements still precede its
    # forward scopes through wrap_before_hooks, in either finder order.
    adapters = {"h3bench.veda_output_overlap", "h3bench.veda_qkv_overlap"}
    if _DEMO:
        adapters.add("h3bench.host_staged_a2a")
    if any(name in sys.modules for name in _HOOKS if name not in adapters):
        raise RuntimeError("Install measurement hooks before importing the runtime")
    for name in adapters.intersection(_HOOKS).intersection(sys.modules):
        _HOOKS[name](sys.modules[name])
    sys.meta_path.insert(0, _Finder())
