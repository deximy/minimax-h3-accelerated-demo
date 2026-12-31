"""Torch-free Veda bundle inspection and pinned Miowtion plan selection."""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct

FORMAT = "miowtion-veda-predictor-v1"
# Native 768-short-edge canvases after Miowtion's area cap and 32px rounding.
ASPECTS = {(24, 42): "16:9", (42, 24): "9:16", (24, 32): "4:3",
           (32, 24): "3:4", (24, 24): "1:1"}


def read_bundle_metadata(path) -> dict[str, str]:
    with Path(path).open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{path}: truncated safetensors length")
        length, = struct.unpack("<Q", prefix)
        if length > Path(path).stat().st_size - 8:
            raise ValueError(f"{path}: truncated safetensors header ({length} bytes)")
        header = json.loads(stream.read(length))
    if not isinstance(header, dict):
        raise ValueError(f"{path}: safetensors header must be an object")
    metadata = header.get("__metadata__", {})
    if (not isinstance(metadata, dict)
            or any(not isinstance(k, str) or not isinstance(v, str)
                   for k, v in metadata.items())):
        raise ValueError(f"{path}: safetensors metadata must contain strings")
    if metadata.get("format") != FORMAT:
        raise ValueError(f"{path}: not a {FORMAT} bundle (format {metadata.get('format')!r})")
    return metadata


def _read_budget(metadata, prefix, legacy_ratio=None):
    kind = metadata.get(f"{prefix}_budget_kind")
    value = metadata.get(f"{prefix}_budget_value")
    if kind is None:
        if legacy_ratio is None or legacy_ratio not in metadata:
            return None
        kind, value = "ratio", metadata[legacy_ratio]
    if kind not in ("ratio", "tiles") or value is None:
        raise ValueError(f"invalid {prefix} budget metadata: kind={kind!r}, value={value!r}")
    value = float(value)
    if value <= 0:
        raise ValueError(f"{prefix} budget must be positive: {value}")
    return {"kind": kind, "value": value}


def bundle_summary(path) -> dict:
    metadata = read_bundle_metadata(path)
    target = _read_budget(metadata, "target", "keep_ratio")
    if target is None:
        raise ValueError(f"{path}: bundle has no target budget")
    ref = _read_budget(metadata, "ref")
    tile_conditions = metadata.get("tile_conditions", "false") == "true"
    if tile_conditions and ref is None:
        raise ValueError(f"{path}: tiled references need a ref budget")
    plans = json.loads(metadata["plans"])
    return {"target_budget": target, "ref_budget": ref,
            "tile_conditions": tile_conditions, "variant": metadata.get("variant"),
            "geometries": {p["geometry"]: p["grid"] for p in plans.values()},
            # Required to reproduce PlanTable's mirrored-aspect padding rule.
            "plan_shapes": {p["geometry"]: p["shapes"] for p in plans.values()}}


def aspect_from_grid(latent_grid) -> str:
    if (len(latent_grid) != 3 or any(type(v) is not int or v <= 0 for v in latent_grid)
            or latent_grid[0] < 2 or (latent_grid[0] - 2) % 5):
        raise ValueError(f"Invalid requested geometry {latent_grid}: latent_t must be 5n+2")
    spatial = tuple(latent_grid[1:])
    if spatial not in ASPECTS:
        raise ValueError(f"Unsupported requested geometry {latent_grid}: no native 768p aspect")
    return ASPECTS[spatial]


def select_plan(summary, latent_grid) -> str:
    """Exact, nearest time (lower tie), then Miowtion's mirrored padding rule.

    A mirrored result has the upstream `_T` suffix when transposed. The
    plan_shapes summary field retains the information needed for that rule.
    """
    grids = summary["geometries"]
    available = f"available plans: {grids}"
    # Validate here so every unsupported-geometry error includes the plans.
    if (len(latent_grid) != 3 or any(type(v) is not int or v <= 0 for v in latent_grid)
            or latent_grid[0] < 2 or (latent_grid[0] - 2) % 5
            or tuple(latent_grid[1:]) not in ASPECTS):
        raise ValueError(f"Unsupported requested geometry {latent_grid}; {available}")
    aspect = aspect_from_grid(latent_grid).replace(":", "x")
    exact = f"{aspect}_t{latent_grid[0]}"
    same = [name for name in grids if name.split("_t")[0] == aspect]
    transposed = False
    if exact in grids:
        selected = exact
    elif same:
        selected = min(same, key=lambda n: (abs(grids[n][0] - latent_grid[0]), grids[n][0]))
    else:
        w, h = aspect.split("x")
        mirrored = [n for n in grids if n.split("_t")[0] == f"{h}x{w}"]
        if not mirrored:
            raise ValueError(f"Unsupported requested geometry {exact} {latent_grid}; {available}")
        selected = min(mirrored, key=lambda n: abs(grids[n][0] - latent_grid[0]))
        shapes = selected_plan_shapes(summary, selected)
        def padding(transpose):
            return sum(math.prod(math.ceil(g / s) for g, s in zip(latent_grid,
                       (t, w, h) if transpose else (t, h, w))) for t, h, w in shapes)
        transposed = padding(True) < padding(False)
    spatial = list(grids[selected][1:])
    if transposed:
        spatial.reverse()
    if spatial != list(latent_grid[1:]):
        raise ValueError(f"Unsupported requested geometry {exact} {latent_grid}: selected {selected} "
                         f"spatial grid {spatial} differs; {available}")
    return selected + ("_T" if transposed else "")


def selected_plan_shapes(summary, selected):
    """Return the selected plan's shapes, applying its spatial transpose."""
    transposed = selected.endswith("_T")
    name = selected[:-2] if transposed else selected
    shapes = [tuple(int(v) for v in shape.split("x"))
              for shape in summary["plan_shapes"][name]]
    if not shapes or any(len(shape) != 3 or min(shape) <= 0
                         or math.prod(shape) != 128 for shape in shapes):
        raise ValueError("Veda plan must contain 128-row tile shapes")
    return [(t, w, h) if transposed else (t, h, w) for t, h, w in shapes]
