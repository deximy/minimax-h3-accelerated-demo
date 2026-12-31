"""Opt-in, version-checked Veda dispatch without editing SGLang's checkout."""

from __future__ import annotations

import importlib.machinery
import os
import sys

TARGET = "sglang.multimodal_gen.runtime.layers.attention.backends.cube_sparse_attn.backend"
PIPELINE_TARGET = "sglang.multimodal_gen.runtime.models.dits.minimax_h3"
TRANSPORT_TARGET = "sglang.multimodal_gen.runtime.layers.usp"


def _next_spec(owner, fullname, path, target):
    after_self = owner not in sys.meta_path
    for finder in sys.meta_path:
        if finder is owner:
            after_self = True
        elif after_self and not isinstance(finder, type(owner)):
            spec = finder.find_spec(fullname, path, target)
            if spec is not None:
                return spec
    return None


class _Loader(importlib.machinery.SourceFileLoader):
    def exec_module(self, module):
        super().exec_module(module)
        from h3bench.veda_backend import install
        install(module)


class _PipelineLoader(importlib.machinery.SourceFileLoader):
    def __init__(self, fullname, path, wrapped):
        super().__init__(fullname, path)
        self.wrapped = wrapped

    def create_module(self, spec):
        return self.wrapped.create_module(spec)

    def exec_module(self, module):
        self.wrapped.exec_module(module)
        from h3bench.veda_pipeline import install
        install(module)


class _TransportLoader(_PipelineLoader):
    def exec_module(self, module):
        self.wrapped.exec_module(module)
        from h3bench.host_staged_a2a import install
        install(module)


class _OutputOverlapLoader(_PipelineLoader):
    def exec_module(self, module):
        self.wrapped.exec_module(module)
        from h3bench.veda_output_overlap import install
        install(module)


class _QKVOverlapLoader(_OutputOverlapLoader):
    def exec_module(self, module):
        super().exec_module(module)
        from h3bench.veda_qkv_overlap import install
        install(module)


class _Finder:
    def __init__(self, enable_veda=True):
        self.enable_veda = enable_veda

    def find_spec(self, fullname, path=None, target=None):
        if fullname == TARGET and self.enable_veda:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        elif fullname == PIPELINE_TARGET and self.enable_veda and any(name in os.environ for name in (
                "H3BENCH_ULYSSES_PIPELINE_GROUPS", "H3BENCH_ULYSSES_OUTPUT_OVERLAP", "H3BENCH_ULYSSES_QKV_OVERLAP")):
            # Detailed profiling also hooks this model. Delegate to the next
            # finder and retain its loader instead of bypassing its wrappers.
            spec = _next_spec(self, fullname, path, target)
        elif fullname == TRANSPORT_TARGET and "H3BENCH_ULYSSES_TRANSPORT" in os.environ:
            spec = _next_spec(self, fullname, path, target)
        else:
            return None
        if spec is None or not isinstance(spec.loader, importlib.machinery.SourceFileLoader):
            raise ImportError("Veda requires the pinned source-based SGLang installation")
        if fullname == TRANSPORT_TARGET:
            # Measurement must wrap the replacement. If it is the next finder,
            # insert our loader inside its source-to-measurement boundary.
            if hasattr(spec.loader, "wrap_before_hooks"):
                spec.loader.wrap_before_hooks(_TransportLoader)
            else:
                spec.loader = _TransportLoader(fullname, spec.origin, spec.loader)
        elif fullname == TARGET:
            spec.loader = _Loader(fullname, spec.origin)
        else:
            core_loader = (_QKVOverlapLoader if "H3BENCH_ULYSSES_QKV_OVERLAP" in os.environ else
                           _OutputOverlapLoader if "H3BENCH_ULYSSES_OUTPUT_OVERLAP" in os.environ else _PipelineLoader)
            if hasattr(spec.loader, "wrap_before_hooks"):
                spec.loader.wrap_before_hooks(core_loader)
            else:
                spec.loader = core_loader(fullname, spec.origin, spec.loader)
        return spec


def install(*, enable_veda=True) -> None:
    """Install in each Python worker before SGLang imports its backend."""
    if "H3BENCH_ULYSSES_QKV_OVERLAP" in os.environ:
        from h3bench.veda_qkv_overlap import validate_environment
        validate_environment()
        if not enable_veda:
            raise ValueError("Veda QKV overlap requires the enabled Veda adapter")
        if PIPELINE_TARGET in sys.modules:
            raise RuntimeError("Install the Veda QKV-overlap hook before importing SGLang's MiniMax H3 model")
    if "H3BENCH_ULYSSES_OUTPUT_OVERLAP" in os.environ:
        from h3bench.veda_output_overlap import validate_environment
        validate_environment()
        if not enable_veda:
            raise ValueError("Veda output overlap requires the enabled Veda adapter")
        if PIPELINE_TARGET in sys.modules:
            raise RuntimeError("Install the Veda output-overlap hook before importing SGLang's MiniMax H3 model")
    if "H3BENCH_ULYSSES_PIPELINE_TRANSPORT" in os.environ:
        from h3bench.veda_pipeline import validate_environment
        validate_environment()
    if "H3BENCH_ULYSSES_TRANSPORT" in os.environ:
        from h3bench.host_staged_a2a import validate_environment
        validate_environment()
        if TRANSPORT_TARGET in sys.modules:
            raise RuntimeError("Install the host-staged hook before importing SGLang's usp module")
    if enable_veda and TARGET in sys.modules:
        raise RuntimeError("Install the Veda hook before importing SGLang's Cube backend")
    if enable_veda and "H3BENCH_ULYSSES_PIPELINE_GROUPS" in os.environ:
        from h3bench.veda_pipeline import parse_groups
        parse_groups(os.environ["H3BENCH_ULYSSES_PIPELINE_GROUPS"])
        if PIPELINE_TARGET in sys.modules:
            raise RuntimeError("Install the Veda pipeline hook before importing SGLang's MiniMax H3 model")
    existing = next((item for item in sys.meta_path if isinstance(item, _Finder)), None)
    if existing is None:
        sys.meta_path.insert(0, _Finder(enable_veda=enable_veda))
    else:
        existing.enable_veda = existing.enable_veda or enable_veda
