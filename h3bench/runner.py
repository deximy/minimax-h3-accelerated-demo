from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path

from .client import VideoClient
from .config import ROOT, digest, launch_command
from .media import inspect_media
from .report import atomic_json, render_report


def runtime_revision(expected: str, dependency_file_sha256: str | None = None) -> str:
    spec = importlib.util.find_spec("sglang")
    if spec is None or spec.origin is None:
        raise RuntimeError("Install the pinned SGLang checkout in the current Python environment first")
    location = Path(spec.origin).resolve().parent
    revision = subprocess.check_output(["git", "-C", str(location), "rev-parse", "HEAD"], text=True).strip()
    if revision != expected:
        raise RuntimeError(f"Runtime revision mismatch: expected {expected}, got {revision}")
    if dependency_file_sha256 is None:
        subprocess.run(["git", "-C", str(location), "diff", "--quiet", "HEAD", "--"], check=True)
    else:
        checkout = Path(subprocess.check_output(
            ["git", "-C", str(location), "rev-parse", "--show-toplevel"], text=True).strip())
        dependency_file = checkout / "python/pyproject.toml"
        if hashlib.sha256(dependency_file.read_bytes()).hexdigest() != dependency_file_sha256:
            raise ValueError("Runtime dependency patch differs from the declared Veda environment")
        subprocess.run(["git", "-C", str(checkout), "diff", "--quiet", "HEAD", "--",
                        ".", ":(exclude)python/pyproject.toml"], check=True)
    return revision


def package_versions() -> dict:
    """Record versions/commit IDs without leaking credential-bearing VCS URLs."""
    versions = {}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name")
        if not name:
            continue
        value = {"version": distribution.version}
        direct = distribution.read_text("direct_url.json")
        if direct:
            commit = json.loads(direct).get("vcs_info", {}).get("commit_id")
            if commit:
                value["commit"] = commit
        versions[name.lower()] = value
    return versions


def gpu_inventory(indices: list[str]) -> list[dict]:
    result = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,driver_version,pci.bus_id", "--format=csv,noheader,nounits"], text=True,
    )
    inventory = {}
    for row in csv.reader(result.splitlines()):
        index, gpu_uuid, name, memory, driver, bus = [v.strip() for v in row]
        inventory[index] = dict(index=index, uuid=gpu_uuid, name=name, memory_mib=float(memory), driver=driver, bus=bus)
    if len(set(indices)) != len(indices) or any(i not in inventory for i in indices):
        raise ValueError("Select distinct GPU indices from nvidia-smi")
    selected = [inventory[i] for i in indices]
    if any("A100" not in g["name"] or g["memory_mib"] < 70000 for g in selected):
        raise ValueError("This evaluation targets A100 80 GB GPUs; selected hardware does not match")
    active = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"], text=True,
    )
    if any(g["uuid"] in active for g in selected):
        raise RuntimeError("A selected GPU already has a compute process; benchmark would be contaminated")
    return selected


class GPUSampler:
    def __init__(self, indices: list[str], detailed: bool = False):
        self.indices = set(indices)
        self.detailed = detailed
        self.samples: list[dict] = []
        self.errors: list[str] = []
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                fields = "index,memory.used,utilization.gpu"
                if self.detailed:
                    fields += ",utilization.memory,clocks.sm,clocks.mem,power.draw,temperature.gpu"
                output = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
                    text=True, timeout=5,
                )
                now = time.perf_counter()
                for row in csv.reader(output.splitlines()):
                    index, memory, utilization, *extra = [v.strip() for v in row]
                    if index in self.indices:
                        item = dict(t=now, gpu=index, memory_mib=float(memory), utilization=float(utilization))
                        for name, value in zip(("memory_activity", "sm_clock_mhz", "memory_clock_mhz", "power_w", "temperature_c"), extra):
                            try:
                                item[name] = float(value)
                            except ValueError:
                                item[name] = None
                        self.samples.append(item)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                self.errors.append(str(exc))
            self.stop_event.wait(2)

    def peak(self, begin: float, end: float) -> float | None:
        values = [r["memory_mib"] for r in list(self.samples) if begin <= r["t"] <= end]
        return max(values) if values else None

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=6)


def stop_owned_process(process: subprocess.Popen | None) -> None:
    if process is None:
        return
    # The process group was created by this runner, including inference children.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        pass
    # The launcher can exit before a CUDA worker. Stop remaining members too.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=10)


def wait_ready(process: subprocess.Popen, client: VideoClient, name: str, tp: int, timeout: float) -> dict:
    deadline = time.perf_counter() + timeout
    last_error = None
    while time.perf_counter() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Inference server exited with status {process.returncode}; inspect engine.log")
        try:
            info = client.json_request("/server_info", timeout=min(3, max(0.1, deadline - time.perf_counter())))
        except (OSError, ValueError) as exc:
            last_error = exc
            time.sleep(1)
            continue
        if info.get("served_model_name") != name:
            raise RuntimeError("The port belongs to another server; refusing to measure it")
        if info.get("tp_size") != tp:
            raise RuntimeError("Runtime TP size differs from the requested scenario")
        try:
            if not client.healthy(timeout=min(3, max(0.1, deadline - time.perf_counter()))):
                time.sleep(1)
                continue
        except OSError as exc:
            last_error = exc
            time.sleep(1)
            continue
        return info
    raise TimeoutError("Inference server did not become ready within the startup deadline") from last_error


def run_scenario(config: dict, workload: dict, scenario: dict, args) -> dict:
    if "H3BENCH_ULYSSES_QKV_OVERLAP" in os.environ:
        from .veda_qkv_overlap import validate_environment
        validate_environment()
        if "veda" not in config.get("extensions", {}):
            raise ValueError("Veda QKV overlap requires the enabled Veda adapter")
    if "H3BENCH_ULYSSES_OUTPUT_OVERLAP" in os.environ:
        from .veda_output_overlap import validate_environment
        validate_environment()
        if "veda" not in config.get("extensions", {}):
            raise ValueError("Veda output overlap requires the enabled Veda adapter")
    if "H3BENCH_ULYSSES_TRANSPORT" in os.environ:
        from .host_staged_a2a import validate_environment
        validate_environment()
    if "H3BENCH_ULYSSES_PIPELINE_TRANSPORT" in os.environ:
        from .veda_pipeline import validate_environment
        validate_environment()
    detailed = bool(getattr(args, "detailed_metrics", False))
    model = args.model_path.resolve()
    if model.name != config["model"]["revision"] or not (model / "FL2VA").is_dir():
        raise ValueError("Use the pinned Hugging Face snapshot directory returned by download-model (retain its revision-named directory)")
    verification = json.loads((args.output / "environment/model-integrity.json").read_text())
    manifest_path = ROOT / "config/model-files.json"
    manifest = json.loads(manifest_path.read_text())
    if (verification["snapshot"] != str(model)
            or verification["revision"] != config["model"]["revision"]
            or verification["repository"] != config["model"]["repository"]
            or verification["manifest_sha256"] != hashlib.sha256(manifest_path.read_bytes()).hexdigest()
            or verification["verified_files"] != len(manifest["files"])
            or verification["all_checksums_match"] is not True):
        raise ValueError("Model verification does not cover this snapshot and manifest; run scripts/verify-model.py")
    runtime_revision(config["runtime"]["revision"],
                     config.get("extensions", {}).get("veda", {}).get("sglang_pyproject_sha256"))
    from .veda_environment import prepare as prepare_veda
    extension_environment, extension_evidence = prepare_veda(config, getattr(args, "veda_predictor", None))
    for executable in ("nvidia-smi", "ffmpeg", "ffprobe"):
        if shutil.which(executable) is None:
            raise RuntimeError(f"Missing required executable: {executable}")
    indices = args.gpus.split(",")[:scenario["gpus"]]
    if len(indices) != scenario["gpus"]:
        raise ValueError("Not enough GPU indices for this scenario")
    inventory = gpu_inventory(indices)
    with socket.socket() as check:
        # Permit TCP TIME_WAIT from a stopped server; a live listener still fails.
        check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        check.bind(("127.0.0.1", args.port))
    run_id = time.strftime("%Y%m%dT%H%M%S", time.gmtime()) + "-" + scenario["id"] + "-" + uuid.uuid4().hex[:8]
    directory = args.output / run_id
    directory.mkdir(parents=True)
    name = "h3bench-" + uuid.uuid4().hex
    command = launch_command(scenario, model, args.port, name,
                             steps=workload["request"]["num_inference_steps"])
    # Execute SGLang from this interpreter, whose checkout was verified above.
    command[:1] = [sys.executable, "-c", "from sglang.cli.main import main; main()"]
    hardware = sorted({(g["name"], g["memory_mib"], g["driver"]) for g in inventory})
    import torch
    environment_versions = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda, "packages": package_versions()}
    topology = subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True)
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(indices), CUDA_DEVICE_ORDER="PCI_BUS_ID", HF_HUB_OFFLINE="1")
    environment["SGLANG_CACHE_DIT_ENABLED"] = "0"
    environment.update(extension_environment)
    if detailed:
        environment["H3BENCH_METRICS_ENABLED"] = "1"
    if extension_environment or "H3BENCH_ULYSSES_TRANSPORT" in environment:
        paths = [str(ROOT / "scripts/veda-startup"), str(ROOT)]
        if environment.get("PYTHONPATH"):
            paths.append(environment["PYTHONPATH"])
        environment["PYTHONPATH"] = os.pathsep.join(paths)
    performance_variables = (
        "CUDA_DEVICE_ORDER", "SGLANG_CACHE_DIT_ENABLED", "SGLANG_USE_SGL_FA3_KERNEL",
        "NCCL_ALGO", "NCCL_PROTO", "NCCL_P2P_DISABLE", "NCCL_P2P_LEVEL", "NCCL_SHM_DISABLE",
        "NCCL_IB_DISABLE", "NCCL_SOCKET_IFNAME", "NCCL_NVLS_ENABLE", "CUBLAS_WORKSPACE_CONFIG",
        "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
        "SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS", "SGLANG_DIFFUSION_IPC_A2A_MULTI",
        "H3BENCH_ULYSSES_PIPELINE_GROUPS", "H3BENCH_ULYSSES_PIPELINE_TRANSPORT", "H3BENCH_ULYSSES_TRANSPORT",
        "H3BENCH_ULYSSES_OUTPUT_OVERLAP", "H3BENCH_ULYSSES_QKV_OVERLAP",
        "SGLANG_INKLING_FA4_USE_PIP", "MIOWTION_TILE_SIZE",
        "H3BENCH_METRICS_ENABLED", "H3BENCH_PROFILE_ENABLED", "SGLANG_DIFFUSION_SYNC_STAGE_PROFILING",
    )
    source = {name: digest((ROOT / "h3bench" / name).read_text()) for name in ("config.py", "runner.py", "client.py", "media.py")}
    if detailed:
        source.update({name: digest((ROOT / "h3bench" / name).read_text()) for name in ("instrumentation.py", "metrics.py")})
    comparison = dict(workload=digest(workload), model=config["model"], runtime=config["runtime"], host=socket.gethostname(),
                      hardware=hardware, environment=environment_versions, topology=topology, benchmark_source=source,
                      configuration=digest(config), gpu_pool=sorted(args.gpus.split(",")) if detailed else args.gpus.split(","),
                      performance_environment={key: environment.get(key) for key in performance_variables})
    if extension_evidence:
        comparison["extensions"] = extension_evidence
    result = dict(
        run_id=run_id, scenario=scenario, reference_id=config["reference"], status="running", phase="loading",
        comparison_key=digest(comparison), comparison=comparison, workload=workload,
        runtime=config["runtime"], model=config["model"], model_path=str(model), gpus=inventory,
        command=command, requests=[], quality_review="pending", kernel_verification="pending log/profiler inspection",
        model_verification=verification, startup_cache_state="OS page cache is not reset between scenarios",
    )
    if extension_evidence:
        result["extension"] = extension_evidence
        result["attention_dispatch"] = (
            "Miowtion Veda via an explicit replacement of the pinned Cube dispatch"
            if scenario.get("transformer_attention") == "veda" else "native dense FA")
    if detailed:
        result["experiment"] = config["experiment"]
        result["gpu_order"] = indices
        result["metrics_mode"] = "stage CUDA events, host spans and NVML sampling; no Nsight tracing"

    def save() -> None:
        atomic_json(directory / "result.json", result)
        render_report(args.output)

    save()
    sampler = GPUSampler(indices, detailed=detailed)
    process = None
    client = VideoClient(f"http://127.0.0.1:{args.port}", args.request_timeout)
    started = time.perf_counter()
    try:
        with (directory / "engine.log").open("w") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment, cwd=directory, start_new_session=True)
            sampler.thread.start()
            info = wait_ready(process, client, name, scenario["tp"], args.startup_timeout)
            result["server_info"] = {k: info.get(k) for k in ("tp_size", "dp_size", "version", "served_model_name")}
            result["load_to_ready_s"] = time.perf_counter() - started
            if detailed:
                from .metrics import verify_rank_mapping
                result["rank_mapping"] = verify_rank_mapping(directory / "engine.log", scenario, inventory)
            for index in range(args.repetitions + 1):
                phase = "warmup" if index == 0 else "measurement"
                result["phase"] = phase if index == 0 else f"measurement {index}/{args.repetitions}"
                save()
                filename = f"{phase}-{index}.mp4"
                begin = time.perf_counter()
                item = dict(phase=phase, file=filename, valid=False)
                result["requests"].append(item)
                try:
                    item.update(client.generate(workload["request"], directory / filename))
                    end = time.perf_counter()
                    item["peak_gpu_memory_mib"] = sampler.peak(begin, end)
                    if detailed:
                        from .metrics import gpu_summary, request_metrics
                        item["performance"] = request_metrics(directory / "engine.log", item["job_id"], scenario["gpus"])
                        item["gpu_metrics"] = gpu_summary(list(sampler.samples), begin, end)
                        item["begin_monotonic_s"] = begin
                        item["end_monotonic_s"] = end
                    item["media"] = inspect_media(directory / filename, workload["expected_output"])
                    if scenario.get("transformer_attention") == "veda":
                        from .veda_environment import verify_execution
                        result["kernel_verification"] = verify_execution(
                            directory / "engine.log", scenario,
                            workload["request"]["num_inference_steps"], index + 1)
                    item["validation_s"] = time.perf_counter() - end
                    item["valid"] = True
                except Exception as exc:
                    item["error"] = f"{type(exc).__name__}: {exc}"
                    raise
                save()
            result.update(status="completed", phase="finished")
    except KeyboardInterrupt:
        result.update(status="interrupted", error="Interrupted by signal")
        raise
    except Exception as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    finally:
        if sampler.thread.ident is not None:
            sampler.stop()
        try:
            stop_owned_process(process)
        finally:
            result["gpu_sampling_errors"] = sampler.errors
            atomic_json(directory / "gpu-samples.json", sampler.samples)
            save()
    return result
