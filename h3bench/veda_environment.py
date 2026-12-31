"""Verify and fingerprint the optional Veda environment before timing starts."""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import os
from pathlib import Path
import subprocess

from .config import ROOT
from .metrics import records as log_records


def prepare(config: dict, predictor: Path | None) -> tuple[dict, dict]:
    extension = config.get("extensions", {}).get("veda")
    if extension is None:
        return {}, {}
    from .veda_pipeline import PIPELINE_ENV, TRANSPORT_ENV, parse_groups, validate_environment
    from .veda_output_overlap import OVERLAP_ENV, validate_environment as validate_output_overlap
    from .veda_qkv_overlap import OVERLAP_ENV as QKV_OVERLAP_ENV, validate_environment as validate_qkv_overlap

    qkv_overlap = validate_qkv_overlap()
    pipeline_transport = validate_environment()
    output_overlap = validate_output_overlap()
    pipeline_groups = parse_groups(os.environ.get(PIPELINE_ENV))
    spec = importlib.util.find_spec("miowtion")
    if spec is None or spec.origin is None:
        raise RuntimeError("Install the pinned Miowtion checkout in the isolated Veda environment")
    checkout = Path(spec.origin).resolve().parent.parent
    revision = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if revision != extension["miowtion_revision"]:
        raise ValueError("Miowtion revision does not match the Veda configuration")
    subprocess.run(["git", "-C", str(checkout), "diff", "--quiet", "HEAD", "--"], check=True)
    if importlib.metadata.version("flash-attn-4") != extension["flash_attn_version"]:
        raise ValueError("Install the pinned FA4 version required by Miowtion's SM8x patch")
    if predictor is None or not predictor.is_file():
        raise ValueError("This comparison needs --veda-predictor for both dense and sparse controls")
    predictor = predictor.resolve()
    hasher = hashlib.sha256()
    with predictor.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
    if hasher.hexdigest() != extension["predictor_sha256"]:
        raise ValueError("Veda predictor checksum differs from the pinned release")
    files = ["h3bench/veda_backend.py", "h3bench/veda_hook.py", "h3bench/veda_pipeline.py",
             "h3bench/veda_plans.py",
             "h3bench/veda_output_overlap.py", "h3bench/veda_qkv_overlap.py",
             "h3bench/host_staged_a2a.py", "h3bench/transport_benchmarks.py",
             "h3bench/veda_environment.py", "scripts/veda-startup/sitecustomize.py"]
    evidence = dict(extension, pipeline_groups=pipeline_groups, output_overlap=output_overlap, qkv_overlap=qkv_overlap,
                    pipeline_transport=(pipeline_transport or "nccl") if pipeline_groups else None, adapter_source={
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in files})
    environment = {
        "H3BENCH_VEDA_ENABLED": "1",
        "H3BENCH_VEDA_PREDICTOR": str(predictor),
        "H3BENCH_VEDA_DISPATCH_SHA256": extension["dispatch_sha256"],
        "H3BENCH_VEDA_COLLECT_MIB": str(extension["collect_mib"]),
        "MIOWTION_TILE_SIZE": "128",
    }
    environment.update({key: os.environ[key] for key in (
        PIPELINE_ENV, TRANSPORT_ENV, OVERLAP_ENV, QKV_OVERLAP_ENV, "H3BENCH_ULYSSES_TRANSPORT") if key in os.environ})
    return environment, evidence


def verify_execution(log: Path, scenario: dict, steps: int, requests: int) -> dict:
    """Require completed sparse calls from every GPU and every full request."""
    from .veda_pipeline import validate_environment
    from .veda_output_overlap import validate_environment as validate_output_overlap
    from .veda_qkv_overlap import validate_environment as validate_qkv_overlap

    qkv_overlap = validate_qkv_overlap()
    pipeline_transport = validate_environment()
    output_overlap = validate_output_overlap()
    if output_overlap is not None and (scenario["tp"] != 2 or scenario["sp"] != 2 or scenario["dense_steps"]):
        raise ValueError("Veda output overlap requires TP2/SP2 and no dense steps")
    # runner.run_scenario inherits this variable unchanged into the server's
    # environment, so the controller can require its exact value on every rank.
    pipeline_groups = None
    if "H3BENCH_ULYSSES_PIPELINE_GROUPS" in os.environ:
        from .veda_pipeline import parse_groups
        # launch_command maps SP to Ulysses and fixes Ring world size at 1.
        if scenario["sp"] != 2:
            raise ValueError("Veda pipeline requires Ulysses world size 2 and Ring world size 1")
        pipeline_groups = parse_groups(os.environ["H3BENCH_ULYSSES_PIPELINE_GROUPS"],
                                       56 // (scenario["tp"] * scenario["sp"]))
    layouts = log_records(log, "H3_VEDA_LAYOUT")
    records = [value for value in log_records(log, "H3_VEDA_STEP") if value.get("step") == steps - 1]
    expected_sparse = (steps - scenario["dense_steps"]) * 50
    expected_dense = scenario["dense_steps"] * 50
    counts, completed, groups = {}, set(), {}
    for item in layouts:
        build, device = item["build"], item["device"]
        key = (build, device)
        if (not 1 <= build <= requests or key in groups
                or item["video_grid"] != [107, 24, 42]
                or item["selected_plan"] != "16x9_t102"
                or item["searched_grid"] != [102, 24, 42]
                or item["visual_keep_ratio"] != scenario["sparse_topk"]
                or "pipeline_groups" not in item or item["pipeline_groups"] != pipeline_groups
                or item.get("output_overlap") != output_overlap
                or item.get("qkv_overlap") != qkv_overlap
                or item["num_steps"] != steps or item["tile_size"] != 128
                or item["dense_steps"] != list(range(scenario["dense_steps"]))):
            raise RuntimeError("Veda layout/plan/schedule evidence differs from this fixed workload")
        groups[key] = item
    for build in range(1, requests + 1):
        group = [value for (number, _), value in groups.items() if number == build]
        ranks = {(value["tp_rank"], value["ulysses_rank"]) for value in group}
        expected_ranks = {(tp, sp) for tp in range(scenario["tp"]) for sp in range(scenario["sp"])}
        heads = sorted(head for value in group for head in range(*value["global_heads"]))
        if len(group) != scenario["gpus"] or ranks != expected_ranks or heads != list(range(56)):
            raise RuntimeError("Veda workers do not cover every original attention head exactly once")
    for item in records:
        key = (item["build"], item["device"])
        if (item.get("sparse_calls") != expected_sparse
                or item.get("dense_calls") != expected_dense
                or item.get("visual_keep_ratio") != scenario["sparse_topk"]
                or "pipeline_groups" not in item or item["pipeline_groups"] != pipeline_groups
                or item.get("output_overlap") != output_overlap
                or item.get("qkv_overlap") != qkv_overlap
                or key not in groups or key in completed
                or any(item[name] != groups[key][name] for name in ("tp_rank", "ulysses_rank"))):
            raise RuntimeError("Completed Veda call counters do not match the requested schedule")
        completed.add(key)
        counts[item["device"]] = counts.get(item["device"], 0) + 1
    if (set(groups) != completed or len(counts) != scenario["gpus"]
            or any(count != requests for count in counts.values())):
        raise RuntimeError("Missing completed Veda kernel evidence for a GPU/request; refusing a sparse speedup claim")
    return {"backend": "Miowtion SparseStudent / patched FA4 SM8x / BF16",
            "pipeline_groups": pipeline_groups,
            "output_overlap": output_overlap,
            "qkv_overlap": qkv_overlap,
            "pipeline_transport": (pipeline_transport or "nccl") if pipeline_groups else None,
            "completed_requests_by_device": counts,
            "sparse_calls_per_request_per_device": expected_sparse,
            "dense_calls_per_request_per_device": expected_dense}
