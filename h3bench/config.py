from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def load_config(path: Path | None = None) -> dict:
    config = json.loads((path or ROOT / "config/scenarios.json").read_text())
    ids = set()
    for scenario in config["scenarios"]:
        if scenario["id"] in ids or scenario["gpus"] != scenario["tp"] * scenario["sp"]:
            raise ValueError("Duplicate scenario ID or inconsistent TP/SP GPU count")
        ids.add(scenario["id"])
        backend = scenario.get("transformer_attention", scenario["attention"])
        if backend not in {"fa", "cube_sparse_attn", "veda"}:
            raise ValueError(f"Unsupported attention backend: {backend}")
        if scenario["approximate_attention"] != (backend in {"cube_sparse_attn", "veda"}):
            raise ValueError("Approximate attention must be labeled explicitly")
        if backend == "veda" and "veda" not in config.get("extensions", {}):
            raise ValueError("Veda scenarios require pinned extension metadata")
    if config["reference"] not in ids:
        raise ValueError("Reference scenario does not exist")
    by_id = {scenario["id"]: scenario for scenario in config["scenarios"]}
    for scenario in config["scenarios"]:
        if scenario["approximate_attention"]:
            control = by_id.get(scenario.get("control"))
            if control is None or control["approximate_attention"] or any(
                scenario[key] != control[key] for key in ("gpus", "tp", "sp", "dit_offload", "attention")
            ):
                raise ValueError("Sparse attention requires a matching dense topology and placement control")
            if scenario.get("layout") != control.get("layout"):
                raise ValueError("Sparse attention requires the same physical TP/SP placement as its dense control")
    return config


def load_workload() -> dict:
    return json.loads((ROOT / "config/workload.json").read_text())


def select_scenarios(config: dict, selection: str) -> list[dict]:
    requested = selection.split(",") if selection != "all" else [s["id"] for s in config["scenarios"]]
    by_id = {s["id"]: s for s in config["scenarios"]}
    if not requested or len(set(requested)) != len(requested) or any(k not in by_id for k in requested):
        raise ValueError(f"Choose unique scenarios from: {', '.join(by_id)}")
    return [by_id[k] for k in requested]


def launch_command(scenario: dict, model: Path, port: int, name: str, *, steps: int | None = None, variant: str = "fl2va") -> list[str]:
    if variant not in {"fl2va", "ref2va"}:
        raise ValueError("Model variant must be fl2va or ref2va")
    if steps is None:
        steps = load_workload()["request"]["num_inference_steps"]
    if type(steps) is not int or steps <= 0:
        raise ValueError("Inference steps must be a positive integer")
    command = [
        "sglang", "serve", "--model-path", str(model), "--model-variant", variant,
        "--served-model-name", name, "--host", "127.0.0.1", "--port", str(port),
        "--num-gpus", str(scenario["gpus"]), "--tp-size", str(scenario["tp"]),
        "--ulysses-degree", str(scenario["sp"]), "--ring-degree", "1",
        "--encoder-parallel", "fold", "--performance-mode", "speed",
        "--attention-backend", scenario["attention"], "--warmup-mode", "off",
        "--enable-torch-compile", "false", "--use-fsdp-inference", "false",
        "--dit-cpu-offload", str(scenario["dit_offload"]).lower(),
        "--text-encoder-cpu-offload", "false", "--vae-cpu-offload", "false",
    ]
    if scenario.get("transformer_attention") in {"cube_sparse_attn", "veda"}:
        dense = scenario["dense_steps"]
        ratio = scenario["sparse_topk"]
        if not isinstance(dense, int) or not 0 <= dense < steps or not 0 < ratio < 1:
            raise ValueError("Invalid sparse attention schedule")
        backend_config = {
            "local_cube_size": scenario["local_cube_size"],
            "topk_ratio_list": [1.0] * dense + [ratio] * (steps - dense),
        }
        command += ["--component-attention-backends", "transformer=cube_sparse_attn",
                    "--attention-backend-config", json.dumps(backend_config)]
    return command
