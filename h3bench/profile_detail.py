"""Shape and block NVTX scopes for the isolated A/B/C diagnostic experiment.

The wrappers read tensor metadata only. They do not copy tensors, synchronize
devices, change NCCL choices, or modify the pinned runtime's source files.
"""

from __future__ import annotations

import json
import math


def tensor_metadata(value):
    if hasattr(value, "shape") and hasattr(value, "element_size"):
        return {"shape": list(value.shape), "dtype": str(value.dtype),
                "bytes": value.numel() * value.element_size(),
                "stride": list(value.stride())}
    if isinstance(value, (tuple, list)):
        return [tensor_metadata(item) for item in value if hasattr(item, "shape")]
    return None


def linear_hook(module):
    from .instrumentation import _wrap_nvtx

    def label(self, layer, x, bias=None):
        weight = layer.weight
        data = {"layer": layer.prefix, "m": math.prod(x.shape[:-1]),
                "n": weight.shape[0], "k": weight.shape[1],
                "input": tensor_metadata(x), "weight": tensor_metadata(weight)}
        return "H3_GEMM/" + json.dumps(data, separators=(",", ":"))

    _wrap_nvtx(module.UnquantizedLinearMethod, "apply", label)


def model_hook(module):
    from .instrumentation import _wrap_nvtx
    _wrap_nvtx(module.MiniMaxH3DiTBlock, "forward",
               lambda self, *a, **kw: "H3_BLOCK/" + self.attn.qkv_proj.prefix.rsplit(".attn.", 1)[0])
    _wrap_nvtx(module.MiniMaxH3Attention, "forward",
               lambda self, *a, **kw: "H3_COMPONENT/attention_projection_and_core")
    _wrap_nvtx(module.MiniMaxH3MLP, "forward", "H3_COMPONENT/mlp")


def communication_hook(module):
    from .instrumentation import _communication_hook, _wrap_nvtx
    _communication_hook(module)
    for method in ("all_reduce", "all_gather", "broadcast", "all_to_all_4D"):
        def label(self, *args, _method=method, **kwargs):
            tensor = args[0] if args else kwargs.get("input_", kwargs.get("tensor"))
            role = "TP" if self.unique_name.startswith("tp_group") else (
                "SP" if self.unique_name.startswith("sp_group") else "OTHER_COMM")
            return "H3_COMM_META/" + json.dumps({
                "role": role, "operation": _method, "ranks": list(self.ranks),
                "tensor": tensor_metadata(tensor)}, separators=(",", ":"))
        _wrap_nvtx(module.GroupCoordinator, method, label)


def usp_hook(module):
    from .instrumentation import _usp_hook, _wrap_nvtx
    _usp_hook(module)
    for method in ("_usp_all_to_all_single", "_usp_all_to_all_single_varlen", "_usp_all_gather"):
        def label(*args, _method=method, **kwargs):
            tensors = [tensor_metadata(arg) for arg in args if hasattr(arg, "shape")]
            tensors += [tensor_metadata(arg) for arg in kwargs.values() if hasattr(arg, "shape")]
            return "H3_COMM_META/" + json.dumps({
                "role": "SP", "operation": _method.removeprefix("_usp_"),
                "exchange_role": kwargs.get("role", args[1] if len(args) > 1 and isinstance(args[1], str) else None),
                "ranks": list(module.get_sp_group().ranks),
                "tensors": tensors}, separators=(",", ":"))
        _wrap_nvtx(module, method, label)
    for method, stage in (("_usp_input_all_to_all_packed_qkv", "qkv_exchange"),
                          ("_usp_output_all_to_all", "output_exchange"),
                          ("pack_qkv_destination_major", "qkv_pack"),
                          ("usp_merge_heads", "output_merge")):
        _wrap_nvtx(module, method, "H3_USP_STAGE/" + stage)


def install_detail_hooks(hooks):
    prefix = "sglang.multimodal_gen.runtime."
    hooks.update({prefix + "layers.linear": linear_hook,
                  prefix + "models.dits.minimax_h3": model_hook,
                  prefix + "distributed.group_coordinator": communication_hook,
                  prefix + "layers.usp": usp_hook})
