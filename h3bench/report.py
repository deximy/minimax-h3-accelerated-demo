from __future__ import annotations

import html
import json
import os
import statistics
import tempfile
from pathlib import Path


def atomic_text(path: Path, content: str) -> None:
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(content)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path: Path, value: object) -> None:
    atomic_text(path, json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def measured(result: dict) -> list[dict]:
    return [r for r in result.get("requests", []) if r.get("phase") == "measurement" and r.get("valid")]


def render_report(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    results = []
    diagnostic_runs = {}
    for path in sorted(directory.rglob("result.json")):
        result = json.loads(path.read_text())
        # The artifact tree also contains communication-only result records.
        # Video runs carry a run identity and scenario; a partially written
        # video schema must still fail the normal validation below.
        if isinstance(result, dict) and "run_id" not in result and "scenario" not in result:
            continue
        result["_report_folder"] = path.parent.relative_to(directory).as_posix()
        diagnostics = path.parent.parent / "quality" / "temporal-diagnostics.json"
        if diagnostics.is_file():
            if diagnostics not in diagnostic_runs:
                diagnostic_runs[diagnostics] = {
                    run["run_id"] for run in json.loads(diagnostics.read_text())["runs"]
                }
            if result["run_id"] in diagnostic_runs[diagnostics]:
                result["_diagnostics"] = diagnostics.relative_to(directory).as_posix()
        results.append(result)
    references = {}
    controls = {}
    for result in results:
        values = measured(result)
        if result["status"] == "completed" and values:
            median = statistics.median(r["request_to_download_s"] for r in values)
            controls[(result["comparison_key"], result["scenario"]["id"])] = (median, result["scenario"])
            if result["scenario"]["id"] == result["reference_id"]:
                references[result["comparison_key"]] = median
    rows, cards = [], []
    escape = lambda value: html.escape(str(value), quote=True)
    for result in results:
        scenario, requests = result["scenario"], measured(result)
        complete = result["status"] == "completed"
        median = statistics.median(r["request_to_download_s"] for r in requests) if requests and complete else None
        reference = references.get(result["comparison_key"])
        speedup = f"{reference / median:.2f}×" if reference and median else "—"
        control_id = scenario.get("control")
        control_entry = controls.get((result["comparison_key"], control_id))
        control = None
        if control_entry and all(scenario[key] == control_entry[1][key] for key in ("gpus", "tp", "sp", "dit_offload", "attention")):
            control = control_entry[0]
        control_speedup = f"{control / median:.2f}×" if control and median else "—"
        control_text = f'{control_speedup}<small>{escape(control_id)}</small>' if control_id else "—"
        latency = f"{median:.2f} s" if median is not None else "—"
        observed = [r["peak_gpu_memory_mib"] for r in requests if r.get("peak_gpu_memory_mib") is not None]
        memory = f"{max(observed) / 1024:.1f} GiB" if observed else "—"
        folder = escape(result["_report_folder"])
        host = escape(result.get("comparison", {}).get("host", "Unrecorded host"))
        label = escape(scenario["label"])
        quality = "Sparse BF16 · equivalence unproven" if scenario["approximate_attention"] else "Perceptual equivalence unproven"
        backend = scenario.get("transformer_attention", scenario["attention"])
        rows.append(
            f'<tr><td><a href="#{folder}">{label}</a><small>{host}</small></td><td>{scenario["gpus"]}</td>'
            f'<td>{escape(result["status"])}<small>{escape(result.get("phase", ""))}</small></td>'
            f'<td>{latency}<small>n={len(requests)}; {"individual observation" if len(requests) == 1 else "median"}</small></td><td>{speedup}</td>'
            f'<td>{control_text}</td>'
            f'<td>{memory}</td><td>{escape(quality)}</td></tr>'
        )
        videos = "".join(
            f'<a href="{folder}/{escape(r["file"])}">Measurement {i + 1}</a> '
            for i, r in enumerate(requests)
        )
        player = f'<video controls preload="metadata" src="{folder}/{escape(requests[-1]["file"])}"></video>' if requests else '<div class="empty">No validated generated video yet</div>'
        times = ", ".join(f'{r["request_to_download_s"]:.2f}' for r in requests)
        startup = result.get("load_to_ready_s")
        startup_text = f"{startup:.2f} s" if startup is not None else "—"
        warmups = [r for r in result.get("requests", []) if r.get("phase") == "warmup" and r.get("valid")]
        warmup_text = f'{warmups[0]["request_to_download_s"]:.2f} s' if warmups else "—"
        integrity = result.get("model_verification")
        integrity_text = "Official model checksums verified" if integrity and integrity.get("all_checksums_match") is True else "Model checksum verification not recorded"
        verification = result.get("kernel_verification")
        if isinstance(verification, dict):
            kernel_text = (
                f'Execution audit: {escape(verification["backend"])}. '
                f'{len(verification["completed_requests_by_device"])} GPU workers verified; '
                f'{escape(verification["sparse_calls_per_request_per_device"])} sparse and '
                f'{escape(verification["dense_calls_per_request_per_device"])} dense transformer '
                'attention calls per request per GPU.'
            )
        else:
            kernel_text = 'Consult the runtime log for effective attention-backend evidence.'
        diagnostic_link = (
            f' · <a href="{escape(result["_diagnostics"])}">Temporal / audio diagnostics</a>'
            if result.get("_diagnostics") else ""
        )
        error = f'<pre class="error">{escape(result["error"])}</pre>' if result.get("error") else ""
        cards.append(
            f'<article id="{folder}"><h2>{label}</h2><p class="muted">{host} · {folder}</p>{player}'
            f'<p>{videos}</p><p>Load to ready: {startup_text} · Full-shape warm-up: {warmup_text}</p>'
            f'<p>Measured requests: {escape(times or "—")} s</p>'
            f'<p>Requested: 15 s · Expected native output: 362 frames / 15.083 s · 1344×768 · 24 FPS · stereo</p>'
            f'<p class="muted">{integrity_text}</p>'
            f'<p class="muted">{escape(quality)}. Requested transformer backend: {escape(backend)}. '
            f'{kernel_text}</p>'
            f'<a href="{folder}/result.json">Run data</a> · <a href="{folder}/engine.log">Runtime log</a>'
            f'{diagnostic_link}{error}</article>'
        )
    refreshing = '<meta http-equiv="refresh" content="10">' if any(r["status"] == "running" for r in results) else ""
    content = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'''
    content += refreshing + '''<title>MiniMax H3 · Inference comparison</title><style>
    :root{color-scheme:dark;font-family:system-ui,sans-serif;background:#11151c;color:#e9eef7}body{max-width:1380px;margin:0 auto;padding:36px 24px}h1{font-size:36px;margin:10px 0}h2{font-size:20px}p{line-height:1.55}a{color:#8fbfff}small{display:block;color:#9eaec3;font-size:12px;margin-top:4px}.muted{color:#9eaec3}.tag{color:#9dcea6;letter-spacing:2px;font-size:12px}table{width:100%;border-collapse:collapse;background:#19212c}th,td{text-align:left;padding:14px 12px;border-bottom:1px solid #344154}th{color:#9eaec3;font-size:12px;text-transform:uppercase}.table{overflow-x:auto}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:24px;margin-top:30px}article{background:#19212c;padding:24px;border:1px solid #344154;border-radius:12px}video{width:100%;background:#090c11}.empty{padding:55px 12px;text-align:center;color:#9eaec3;background:#11151c}.error{white-space:pre-wrap;overflow-wrap:anywhere;color:#ffb2a9}header{margin-bottom:28px}
    </style><header><div class="tag">MINIMAX H3 / SINGLE VIDEO</div><h1>Inference scenario comparison</h1>
    <p class="muted">Official 768p output · BF16 backbone · step count recorded per scenario · one request at a time</p>
    <p>Times are measured from submission through download of the real generated output. Warm-up and media validation are excluded. Memory is the sampled maximum per selected GPU. Missing measurements remain blank.</p>
    <p class="muted">Speedup uses the configured reference with the same workload, model revision, runtime revision and host: Dense TP4 in the original suite, group A (Veda TP4) in the placement experiment, and TP4 at the same step count in the step experiment. GPU counts are shown explicitly. Startup depends on OS page cache. Format validation does not establish perceptual quality.</p></header>'''
    companion_links = [
        f'<a href="{filename}">{label}</a>'
        for filename, label in (
            ("ulysses.html", "TP-local Ulysses payload, waiting and effective bandwidth"),
            ("performance.html", "Two-request concurrency and 10 / 25 / 50-step generation times"),
            ("topology.html", "Four-host A-E placement and performance report"),
            ("topology-summary.json", "A-E experiment data"),
            ("comparison.html", "Paired videos and comparison findings"),
            ("comparison-summary.json", "Consolidated result data"),
        )
        if (directory / filename).is_file()
    ]
    if companion_links:
        content += '<p>' + ' · '.join(companion_links) + '</p>'
    content += '<div class="table"><table><thead><tr><th>Scenario</th><th>GPUs</th><th>Status</th><th>Measured latency</th><th>Vs. reference</th><th>Vs. matched dense control</th><th>Sampled GPU memory</th><th>Quality</th></tr></thead><tbody>'
    content += "".join(rows) or '<tr><td colspan="8">No runs yet. Run the benchmark on a configured A100 host to populate this report.</td></tr>'
    content += '</tbody></table></div><section class="grid">' + "".join(cards) + '</section></html>'
    path = directory / "index.html"
    atomic_text(path, content)
    return path
