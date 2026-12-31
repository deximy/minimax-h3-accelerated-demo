"""Pure request admission and server configuration contracts."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from h3bench.config import launch_command

OPTIONS = ("tp2", "veda", "p2p", "p2o", "p2q")
DEPENDENCIES = {"tp2": [], "veda": [], "p2p": ["tp2"], "p2o": ["p2p", "veda"], "p2q": ["p2o"]}
ASPECTS = ["21:9", "16:9", "4:3", "1:1", "3:4", "9:16", "auto"]


def require_object(value, keys):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError(f'Expected exactly these fields: {", ".join(keys)}')


def transition(options, option, enabled):
    require_object(options, OPTIONS)
    if (
        option not in OPTIONS
        or type(enabled) is not bool
        or any(type(v) is not bool for v in options.values())
    ):
        raise ValueError("Options must be booleans")
    result = dict(options)
    result[option] = enabled
    if enabled:
        for parent in DEPENDENCIES[option]:
            result = transition(result, parent, True)
    else:
        for child, parents in DEPENDENCIES.items():
            if option in parents:
                result = transition(result, child, False)
    return result


def labels(conditions, metadata):
    counts = dict(image=0, video=0, audio=0)
    result = []
    for condition, media in zip(conditions, metadata, strict=True):
        kind = condition["type"]
        item = []
        if condition["role"] == "reference":
            if kind in ("video", "video_audio"):
                if kind == "video_audio" or media["has_audio"]:
                    counts["audio"] += 1
                    item.append(f"<Audio {counts['audio']}>")
                counts["video"] += 1
                item.append(f"<Video {counts['video']}>")
            else:
                counts[kind] += 1
                item.append(f"<{ {'image': 'Picture', 'audio': 'Audio'}[kind]} {counts[kind]}>")
        else:
            item.append("first_frame" if condition["frame_index"] == 0 else "last_frame")
        result.append(item)
    return result


def validate(draft):
    require_object(
        draft,
        (
            "task",
            "prompt",
            "conditions",
            "target",
            "seed",
            "quality",
            "num_inference_steps",
            "options",
            "predictor",
        ),
    )
    if draft["task"] not in ("t2va", "fl2va", "ref2va"):
        raise ValueError("Unsupported task")
    if (
        not isinstance(draft["prompt"], str)
        or not draft["prompt"].strip()
    ):
        raise ValueError("Prompt must be non-empty")
    if draft["quality"] != "lossless":
        raise ValueError("Quality must be lossless")
    for key, low, high in [("seed", 0, 2**63 - 1), ("num_inference_steps", 1, 50)]:
        if type(draft[key]) is not int or not low <= draft[key] <= high:
            raise ValueError(f"{key} must be an integer in [{low}, {high}]")
    target = draft["target"]
    require_object(target, ("short_edge", "aspect_ratio", "duration_seconds"))
    if type(target["short_edge"]) is not int or target["short_edge"] <= 0:
        raise ValueError("short_edge must be a positive integer")
    duration = target["duration_seconds"]
    if type(duration) not in (int, float) or not math.isfinite(duration) or not 4 <= duration <= 15:
        raise ValueError("Duration must be between 4 and 15 seconds")
    if target["aspect_ratio"] not in ASPECTS:
        raise ValueError("Unsupported aspect ratio")
    require_object(draft["options"], OPTIONS)
    if any(type(v) is not bool for v in draft["options"].values()):
        raise ValueError("Options must be booleans")
    if draft["predictor"] not in ("general", "r2va") or (
        draft["predictor"] == "r2va" and draft["task"] != "ref2va"
    ):
        raise ValueError("R2VA predictor requires ref2va")
    if not isinstance(draft["conditions"], list) or len(draft["conditions"]) > 32:
        raise ValueError("conditions must be a list of at most 32 entries")
    frames = []
    for condition in draft["conditions"]:
        if not isinstance(condition, dict) or "role" not in condition:
            raise ValueError("Condition must have a role")
        keys = ["type", "uri", "role"]
        if condition["role"] == "keyframe":
            keys.append("frame_index")
            if condition["type"] != "image" or type(condition["frame_index"]) is not int:
                raise ValueError("Keyframes must be images with integer frame_index")
            frames.append(condition["frame_index"])
        elif condition["role"] != "reference" or draft["task"] != "ref2va":
            raise ValueError("References require ref2va")
        require_object(condition, keys)
        if condition["type"] not in ("image", "video", "video_audio", "audio"):
            raise ValueError("Unsupported condition type")
        if not isinstance(condition["uri"], str) or not Path(condition["uri"]).is_absolute():
            raise ValueError("Condition URI must be an absolute stored path")
    if frames and frames not in ([0], [-1], [0, -1]):
        raise ValueError("Keyframes must be ordered [0], [-1], or [0, -1]")
    if draft["task"] == "t2va" and draft["conditions"]:
        raise ValueError("T2VA has no conditions")
    if draft["task"] != "t2va" and not draft["conditions"]:
        raise ValueError("This task requires conditions")


def server_key(draft):
    o = draft["options"]
    return {
        "variant": "ref2va" if draft["task"] == "ref2va" else "fl2va",
        "options": dict(o),
        "predictor": draft["predictor"] if o["veda"] else None,
        "steps": draft["num_inference_steps"] if o["veda"] else None,
    }


def payload(draft):
    value = {
        key: draft[key]
        for key in (
            "task",
            "prompt",
            "conditions",
            "target",
            "seed",
            "quality",
            "num_inference_steps",
        )
    }

    value["conditions"] = [
        {key: value for key, value in item.items() if key != "sha256"}
        for item in draft["conditions"]
    ]
    return value


def resolve(
    draft, *, geometry, text_token_limit, veda_support, row_count, whitelisted, checkpoint, current_key, references
):
    validate(draft)
    shape = geometry(payload(draft))
    if draft["task"] == "t2va":
        limit = text_token_limit()
        if shape["text_rows"] > limit:
            raise ValueError(
                f"T2VA prompt has {shape['text_rows']} tokenizer tokens; exceeds the limit "
                f"of {limit} from FL2VA/text_encoder/config.json "
                "text_config.max_position_embeddings"
            )
    local = None
    if draft["task"] == "t2va":
        local = row_count(shape["text_rows"] + shape["audio_rows"] + shape["video_rows"])
    capacity_rows = ((shape["text_rows"], shape["audio_rows"])
                     if draft["task"] == "t2va" else None)
    veda = veda_support(draft["predictor"], shape["video_grid"], capacity_rows)
    availability = {key: {"available": True, "reason": None} for key in OPTIONS}
    availability["veda"] = veda
    availability["p2q"]["evidence"] = (
        "offline" if local is not None and whitelisted(local) else "runtime"
    )
    for option in OPTIONS:
        for parent in DEPENDENCIES[option]:
            if not availability[parent]["available"]:
                availability[option] = dict(availability[parent])
    effective = dict(draft["options"])
    # Input changes disable unavailable paths. Explicit switch edits use transition().
    for option in OPTIONS:
        if not availability[option]["available"]:
            effective = transition(effective, option, False)
    for option in OPTIONS:
        if effective[option]:
            effective = transition(effective, option, True)
    normalized = dict(draft, options=effective)
    key = server_key(normalized)
    task_available = checkpoint(key["variant"])
    reference = references(normalized)
    warnings = []
    if draft["target"]["short_edge"] != 768:
        warnings.append("short_edge_unvalidated")
    if effective["p2p"] and not effective["veda"]:
        warnings.append("dense_transport_unmeasured")
    if effective["veda"] and draft["predictor"] == "r2va":
        warnings.append("r2va_preview")
    return dict(
        draft=normalized,
        geometry=shape,
        local_rows=local,
        availability=availability,
        task_availability=task_available,
        server_key=key,
        restart_needed=key != current_key,
        reference=reference,
        warnings=warnings,
    )


def scenario(draft):
    o = draft["options"]
    return dict(
        gpus=4,
        tp=2 if o["tp2"] else 4,
        sp=2 if o["tp2"] else 1,
        attention="fa",
        transformer_attention="veda" if o["veda"] else "fa",
        local_cube_size=[4, 4, 8],
        sparse_topk=0.1,
        dense_steps=0,
        dit_offload=False,
    )


def launch(draft, config, root, port, name):
    command = launch_command(
        scenario(draft),
        Path(config["model"]),
        port,
        name,
        steps=draft["num_inference_steps"],
        variant=server_key(draft)["variant"],
    )
    command = [sys.executable, "-c", "from sglang.cli.main import main; main()"] + command[1:]
    env = dict(
        CUDA_VISIBLE_DEVICES="0,1,2,3",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        HF_HUB_OFFLINE="1",
        SGLANG_CACHE_DIT_ENABLED="0",
        H3BENCH_METRICS_ENABLED="1",
        H3BENCH_DEMO_METRICS="1",
        PYTHONPATH=f"{root}/scripts/veda-startup:{root}",
    )
    o = draft["options"]
    if o["veda"]:
        predictor = config["predictors"][draft["predictor"]]
        env.update(
            H3BENCH_VEDA_ENABLED="1",
            H3BENCH_VEDA_PREDICTOR=predictor["path"],
            H3BENCH_VEDA_DISPATCH_SHA256=config["dispatch_sha256"],
            H3BENCH_VEDA_COLLECT_MIB="512",
            MIOWTION_TILE_SIZE="128",
        )
    for option, name, value in [
        ("p2p", "H3BENCH_ULYSSES_TRANSPORT", "host-staged"),
        ("p2o", "H3BENCH_ULYSSES_OUTPUT_OVERLAP", "query-halves"),
        ("p2q", "H3BENCH_ULYSSES_QKV_OVERLAP", "token-chunks"),
    ]:
        if o[option]:
            env[name] = value
    if o["p2q"]:
        offline_evidence = config["p2q_offline_evidence"]
        if type(offline_evidence) is not bool:
            raise ValueError("p2q_offline_evidence must be a boolean")
        env["H3BENCH_P2Q_RUNTIME_SELF_CHECK"] = "1" if offline_evidence else "all"
        if offline_evidence:
            env["H3BENCH_P2Q_VALIDATED_ROWS"] = str(root / "config/p2q-validated-rows.json")
    return command, env


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
