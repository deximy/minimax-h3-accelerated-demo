"""CPU-only pinned-runtime bridge. No runtime imports at app/module import time."""

from __future__ import annotations
import importlib
from functools import cache
import threading
import json
from pathlib import Path
from .plan import sha256

PREFIX = "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3."


def cpu_module(name):
    """Load data helpers without H3's eager GPU-stage package initializer.

    This is confined to the demo process; spawned servers use normal imports.
    The functions themselves come unchanged from the installed SGLang source.
    """
    import importlib.util
    import sys
    import types

    package = PREFIX.rstrip(".")
    if package not in sys.modules:
        spec = importlib.util.find_spec("sglang")
        if spec is None or spec.submodule_search_locations is None:
            raise ImportError("Installed pinned SGLang package is required")
        source = (
            Path(next(iter(spec.submodule_search_locations)))
            / "multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3"
        )
        if not (source / "resolved_plan.py").is_file():
            raise ImportError("Pinned H3 source helpers are missing")
        namespace = types.ModuleType(package)
        namespace.__path__ = [str(source)]
        namespace.__package__ = package
        sys.modules[package] = namespace
    return importlib.import_module(PREFIX + name)


class Runtime:
    def __init__(self, config, root):
        self.config, self.root = config, Path(root)
        self.tokenizer = None

    def text_token_limit(self):
        path = Path(self.config["model"]) / "FL2VA/text_encoder/config.json"
        limit = json.loads(path.read_text())["text_config"]["max_position_embeddings"]
        if type(limit) is not int or limit <= 0:
            raise ValueError(f"Invalid text_config.max_position_embeddings in {path}")
        return limit

    def geometry(self, request):
        validation = cpu_module("request_validation")
        resolver = cpu_module("resolved_plan")
        canonical = validation.minimax_h3_validate_canonical_request(**request)
        plan = resolver.minimax_h3_resolve_plan(canonical)
        shape = dict(plan.shape)
        if shape["geometry"] == "deferred":
            first = next(c for c in request["conditions"] if c["role"] == "keyframe")
            media = cpu_module("material_io")._validate_localized_media(
                first["uri"], condition_type="image"
            )
            shape.update(
                resolver.minimax_h3_resolve_spatial_shape(
                    width=media["display_width"],
                    height=media["display_height"],
                    base_short_edge=request["target"]["short_edge"],
                )
            )
        grid = [shape["video_latent_t"], shape["height"] // 32, shape["width"] // 32]
        text_rows = None
        used = padded = None
        if request["task"] == "t2va":
            if self.tokenizer is None:
                from transformers import AutoTokenizer

                partition = Path(self.config["model"]) / "FL2VA"
                index = json.loads((partition / "model_index.json").read_text())
                self.tokenizer = AutoTokenizer.from_pretrained(
                    str(partition / "tokenizer"),
                    padding_side="right",
                    use_fast=index["tokenizer"][1] != "Qwen2Tokenizer",
                    local_files_only=True,
                )
            presentation = cpu_module("presentation")
            text_rows = int(
                presentation.minimax_h3_text_only_ids(self.tokenizer, request["prompt"]).numel()
            )
            packed = cpu_module("packed_sequence").minimax_h3_packed_sequence(
                text_len=text_rows,
                latent_t=shape["video_latent_t"],
                latent_h=shape["height"] // 16,
                latent_w=shape["width"] // 16,
                audio_t=shape["audio_latent_t"],
                include_keyframe_cond=False,
            )
            padded = packed["seq_len"]
            used = int(packed["cu_seqlens"][1])
        return dict(
            width=shape["width"],
            height=shape["height"],
            frames=shape["frame_count"],
            fps=shape["fps"],
            video_grid=grid,
            audio_rows=shape["audio_latent_t"] * 2,
            video_rows=grid[0] * grid[1] * grid[2],
            text_rows=text_rows,
            used=used,
            padded=padded,
        )

    def veda_support(self, kind, grid, capacity_rows=None):
        from h3bench.veda_plans import bundle_summary, select_plan, selected_plan_shapes

        path = Path(self.config["predictors"][kind]["path"])
        if not path.is_file():
            return dict(available=False, reason="predictor_missing")
        summary = bundle_summary(path)
        # Unsupported plans are a structured admission result, never a dense fallback.
        try:
            selected = select_plan(summary, grid)
        except ValueError as exc:
            return dict(available=False, reason="veda_geometry", detail=str(exc))
        if capacity_rows is not None:
            from h3bench.demo.veda_capacity import capacity

            return capacity(*capacity_rows, grid, selected_plan_shapes(summary, selected))
        # FL2VA/Ref2VA VLM rows are unknown until encoding; the server enforces
        # the kernel limit. Do not estimate those rows during admission.
        return dict(available=True, reason=None)

    def row_count(self, rows):
        from h3bench.p2q_rows import local_rows

        return local_rows(rows)

    def whitelisted(self, rows):
        offline_evidence = self.config["p2q_offline_evidence"]
        if type(offline_evidence) is not bool:
            raise ValueError("p2q_offline_evidence must be a boolean")
        if not offline_evidence:
            return False
        from h3bench.veda_qkv_overlap import offline_validated

        return offline_validated(rows, str(self.root / "config/p2q-validated-rows.json"))

    def checkpoint(self, variant):
        partition = Path(self.config["model"]) / {"fl2va": "FL2VA", "ref2va": "Ref2VA"}[variant]
        # Serialize cache misses because HTTP admission can run concurrently.
        with _CHECKPOINT_LOCK:
            return _checkpoint(partition)

    def verify_predictor(self, kind):
        item = self.config["predictors"][kind]
        if sha256(item["path"]) != item["sha256"]:
            raise ValueError(f"Predictor SHA256 mismatch: {kind}")


_CHECKPOINT_LOCK = threading.Lock()


@cache
def _checkpoint(partition):
    """Scan an immutable model partition once for this process."""
    index_path = partition / "model_index.json"
    if not index_path.is_file():
        return dict(available=False, reason="checkpoint_missing")
    index = json.loads(index_path.read_text())
    for component in (
        "processor",
        "text_encoder",
        "tokenizer",
        "transformer",
        "video_vae",
        "audio_vae",
    ):
        if component not in index or not (partition / component).is_dir():
            return dict(available=False, reason=f"checkpoint_missing: {component}")
    for component in ("text_encoder", "transformer", "video_vae", "audio_vae"):
        if not any((partition / component).rglob("*.safetensors")):
            return dict(available=False, reason=f"checkpoint_missing: {component} weights")
    weights = list(partition.rglob("*.safetensors"))
    import re

    for path in weights:
        shard = re.fullmatch(r"(.+)-(\d+)-of-(\d+)\.safetensors", path.name)
        if shard is not None:
            prefix, ordinal, count = shard.groups()
            for number in range(1, int(count) + 1):
                expected = path.with_name(
                    f"{prefix}-{number:0{len(ordinal)}d}-of-{count}.safetensors"
                )
                if not expected.is_file():
                    return dict(available=False, reason=f"checkpoint_missing: {expected.name}")
    indexes = list(partition.rglob("*.safetensors.index.json"))
    for manifest in indexes:
        for filename in set(json.loads(manifest.read_text())["weight_map"].values()):
            candidate = manifest.parent / filename
            if not candidate.is_file() or candidate.stat().st_size == 0:
                return dict(available=False, reason=f"checkpoint_missing: {filename}")
    if not weights:
        return dict(available=False, reason="checkpoint_missing: weights")
    # Validate safetensors headers and complete payload extents, without loading tensors.
    for path in weights:
        with path.open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            if not 0 < size < 100_000_000:
                raise ValueError(f"Invalid safetensors header: {path.name}")
            header = json.loads(stream.read(size))
        extent = max(v["data_offsets"][1] for k, v in header.items() if k != "__metadata__")
        if path.stat().st_size != 8 + size + extent:
            return dict(available=False, reason=f"checkpoint_incomplete: {path.name}")
    return dict(available=True, reason=None)
