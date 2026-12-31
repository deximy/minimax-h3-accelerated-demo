"""Validate observed rank placement and summarize target-host timing records."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import statistics


def records(log: Path, marker: str) -> list[dict]:
    values = []
    decoder = json.JSONDecoder()
    text = log.read_text(errors="replace")
    # Worker processes can concatenate complete JSON records on the same line.
    # Scan every marker instead of assuming that a line contains one record.
    for match in re.finditer(re.escape(marker) + " ", text):
        try:
            value, _ = decoder.raw_decode(text, match.end())
        except ValueError:
            continue
        values.append(value)
    return values


def _bus(value: str) -> tuple[int, ...]:
    parts = re.fullmatch(r"([0-9a-fA-F]+):([0-9a-fA-F]+):([0-9a-fA-F]+)\.([0-9a-fA-F]+)", value)
    if parts is None:
        raise ValueError(f"Invalid PCI bus identifier: {value}")
    return tuple(int(part, 16) for part in parts.groups())


def verify_rank_mapping(log: Path, scenario: dict, inventory: list[dict]) -> list[dict]:
    values = records(log, "H3_RANK_MAP")
    if sorted(item["rank"] for item in values) != list(range(scenario["gpus"])):
        raise RuntimeError("Missing or duplicate actual worker rank mapping")
    order = ",".join(item["index"] for item in inventory)
    mapped = []
    for item in sorted(values, key=lambda value: value["rank"]):
        rank, tp, sp = item["rank"], scenario["tp"], scenario["sp"]
        expected_tp = list(range(rank // tp * tp, rank // tp * tp + tp))
        expected_sp = list(range(rank % tp, tp * sp, tp))
        gpu = inventory[rank]
        if (_bus(item["cuda_bus_id"]) != _bus(gpu["bus"])
                or item["visible_devices"] != order
                or item["tp_ranks"] != expected_tp or item["sp_ranks"] != expected_sp):
            raise RuntimeError("Actual CUDA device or TP/SP group differs from the requested placement")
        mapped.append(dict(item, physical_gpu=gpu["index"], physical_uuid=gpu["uuid"]))
    return mapped


def request_metrics(log: Path, job_id: str, gpu_count: int) -> dict:
    stages = [item for item in records(log, "H3_STAGE_METRIC") if item.get("request_id") == job_id]
    required = {"text_encoder", "dit_denoise", "vae_decode_and_streaming_encode", "video_vae_decode"}
    keys = {(item["rank"], item["stage"]) for item in stages}
    if len(keys) != len(stages) or any((rank, stage) not in keys for rank in range(gpu_count) for stage in required):
        raise RuntimeError("Incomplete per-worker stage timing; refusing an unattributed measurement")
    if any(not math.isfinite(item[key]) or item[key] < 0 for item in stages for key in ("host_wall_s", "cuda_span_s")):
        raise RuntimeError("Invalid observed stage duration")
    mp4 = [item for item in records(log, "H3_MP4_METRIC") if item.get("request_id") == job_id]
    saved = [item for item in records(log, "H3_SAVE_METRIC") if item.get("request_id") == job_id]
    api = [item for item in records(log, "H3_API_METRIC") if item.get("request_id") == job_id]
    if not mp4 or not api:
        raise RuntimeError("Missing MP4 or API timing evidence")
    by_stage = {}
    for stage in sorted({item["stage"] for item in stages}):
        rows = [item for item in stages if item["stage"] == stage]
        by_stage[stage] = {
            "max_rank_host_wall_s": max(item["host_wall_s"] for item in rows),
            "max_rank_cuda_span_s": max(item["cuda_span_s"] for item in rows),
            "ranks": rows,
        }
    return {"stages": by_stage, "mp4": mp4, "save_outputs": saved, "api": api,
            "cuda_timing_semantics": "CUDA event span including stream dependencies and idle gaps, not kernel busy time",
            "decode_semantics": "Video VAE may stream frames to an overlapping encoder; encoder window and decode must not be added"}


def distribution(values) -> dict | None:
    values = list(values)
    if not values:
        return None
    return {"n": len(values), "median": statistics.median(values), "min": min(values), "max": max(values),
            "range": max(values) - min(values), "sample_stddev": statistics.stdev(values) if len(values) > 1 else None}


def gpu_summary(samples: list[dict], begin: float, end: float) -> dict:
    rows = [item for item in samples if begin <= item["t"] <= end]
    output = {}
    for gpu in sorted({item["gpu"] for item in rows}):
        selected = [item for item in rows if item["gpu"] == gpu]
        entry = {"samples": len(selected)}
        for field in ("memory_mib", "utilization", "memory_activity", "sm_clock_mhz", "memory_clock_mhz", "power_w", "temperature_c"):
            values = [item[field] for item in selected if item.get(field) is not None]
            if values:
                entry[field] = dict(distribution(values), mean=statistics.mean(values))
        utilization = [item["utilization"] for item in selected if item.get("utilization") is not None]
        entry["samples_below_10pct_gpu_activity"] = sum(value < 10 for value in utilization)
        output[gpu] = entry
    return output
