"""CPU-only helpers shared by the SYS transport micro-benchmarks."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import io
import math
from pathlib import Path
import re
import statistics


AUTHORIZED_HOSTS = frozenset(f"h3-a100-{number:02d}" for number in range(1, 5))
MANAGED_NCCL_KEYS = frozenset({"NCCL_DEBUG", "NCCL_DEBUG_SUBSYS", "NCCL_DEBUG_FILE"})


def parse_nccl_environment(items):
    """Parse explicit overrides, preserving values such as '=eth0' verbatim."""
    environment = {}
    for item in items or ():
        key, separator, value = item.partition("=")
        if (not separator or re.fullmatch(r"NCCL_[A-Za-z0-9_]+", key) is None
                or not value or value != value.strip()
                or any(character in value for character in "\x00\r\n")):
            raise ValueError(f"Invalid --nccl-env {item!r}; expected NCCL_KEY=VALUE")
        if key in MANAGED_NCCL_KEYS:
            raise ValueError(f"{key} is set by the script and cannot be overridden")
        if key in environment:
            raise ValueError(f"Duplicate --nccl-env key: {key}")
        environment[key] = value
    return dict(sorted(environment.items()))


def positive_int(value):
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("Expected a positive integer") from exc
    if result <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return result


def nonnegative_int(value):
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("Expected a nonnegative integer") from exc
    if result < 0:
        raise argparse.ArgumentTypeError("Expected a nonnegative integer")
    return result


def unique_positive_values(values, option):
    values = list(values)
    if (not values or any(not isinstance(value, int) or isinstance(value, bool)
                          or value <= 0 for value in values)
            or len(set(values)) != len(values)):
        raise ValueError(f"{option} must contain unique positive integers")
    return values


@dataclass(frozen=True)
class Chunk:
    offset: int
    length: int
    slot: int


def chunk_plan(total_bytes, chunk_bytes, slots):
    """Partition every byte exactly once; a short last chunk reuses a slot."""
    if any(not isinstance(value, int) or isinstance(value, bool) or value <= 0
           for value in (total_bytes, chunk_bytes, slots)):
        raise ValueError("Message bytes, chunk bytes and slots must be positive integers")
    return [Chunk(offset, min(chunk_bytes, total_bytes - offset), index % slots)
            for index, offset in enumerate(range(0, total_bytes, chunk_bytes))]


def pci_sysfs_path(bus_id, root=Path("/sys/bus/pci/devices")):
    """Normalize NVIDIA's eight-digit PCI domain without truncating it."""
    match = re.fullmatch(r"([0-9a-fA-F]{4}|[0-9a-fA-F]{8}):([0-9a-fA-F]{2}):"
                        r"([0-9a-fA-F]{2})\.([0-7])", bus_id)
    if match is None or int(match[3], 16) > 31:
        raise ValueError(f"Malformed PCI bus ID: {bus_id!r}")
    domain, bus, device, function = (int(part, 16) for part in match.groups())
    return Path(root) / f"{domain:04x}:{bus:02x}:{device:02x}.{function}"


def parse_cpulist(value):
    """Parse the Linux local_cpulist syntax; reject missing/ambiguous entries."""
    cpus = set()
    for part in value.strip().split(","):
        if re.fullmatch(r"[0-9]+(?:-[0-9]+)?", part) is None:
            raise ValueError(f"Invalid CPU list: {value!r}")
        bounds = [int(bound) for bound in part.split("-")]
        first, last = bounds[0], bounds[-1]
        if last < first:
            raise ValueError(f"Descending CPU range: {part}")
        selected = set(range(first, last + 1))
        if cpus & selected:
            raise ValueError(f"Overlapping CPU ranges: {value!r}")
        cpus.update(selected)
    return sorted(cpus)


def summary_stats(values):
    values = list(values)
    if not values or any(not math.isfinite(value) for value in values):
        raise ValueError("Statistics require nonempty, finite samples")
    return {"median": statistics.median(values), "min": min(values),
            "max": max(values), "mean": statistics.mean(values)}


def slowdown_stats(alone_seconds, concurrent_seconds):
    alone, concurrent = list(alone_seconds), list(concurrent_seconds)
    if any(value <= 0 for value in alone + concurrent):
        raise ValueError("Slowdown durations must be positive")
    reference = summary_stats(alone)["median"]
    return summary_stats(value / reference for value in concurrent)


def parse_gpu_sample(text):
    rows = []
    for fields in csv.reader(io.StringIO(text), skipinitialspace=True):
        if len(fields) != 3:
            raise ValueError(f"Invalid nvidia-smi clock/power row: {fields!r}")
        gpu = int(fields[0])
        clock, power = float(fields[1]), float(fields[2])
        if (gpu not in range(4) or not math.isfinite(clock) or not math.isfinite(power)
                or clock < 0 or power < 0):
            raise ValueError(f"Invalid GPU telemetry: {fields!r}")
        rows.append({"gpu": gpu, "sm_clock_mhz": clock, "power_w": power})
    if sorted(row["gpu"] for row in rows) != list(range(4)):
        raise ValueError("Expected one clock/power sample for each of GPUs 0,1,2,3")
    return sorted(rows, key=lambda row: row["gpu"])


def gpu_sample_summary(rows):
    if {row["gpu"] for row in rows} != set(range(4)):
        raise ValueError("Clock/power samples must cover all four GPUs")
    return [{"gpu": gpu, "samples": len(selected),
             "sm_clock_mhz": summary_stats(row["sm_clock_mhz"] for row in selected),
             "power_w": summary_stats(row["power_w"] for row in selected)}
            for gpu in range(4)
            for selected in [[row for row in rows if row["gpu"] == gpu]]]
