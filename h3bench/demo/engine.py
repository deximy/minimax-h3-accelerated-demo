"""One owned SGLang process, durable FIFO jobs, explicit execution evidence."""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import logging
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
import uuid

from h3bench.client import VideoClient
from h3bench.media import inspect_media
from h3bench.metrics import verify_rank_mapping
from h3bench.runner import gpu_inventory, stop_owned_process, wait_ready
from . import plan
from .preparation import numa_memfree, evict_model_cache
from .events import Tail, summarize, verify_execution, InstallationEvidence
from .storage import Uploads, contained, identifier, write_json

TERMINAL = {"completed", "failed", "cancelled"}


def process_group(pgid):
    """Observe group existence and capture members, including exiting workers."""
    members = set()
    for entry in Path("/proc").iterdir():
        if entry.name.isdecimal():
            pid = int(entry.name)
            try:
                if os.getpgid(pid) == pgid:
                    members.add(pid)
            except ProcessLookupError:
                pass  # A process can exit during the snapshot.
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False, members
    return True, members


def worker_state(pid):
    """Read Linux process state, allowing only disappearance as an expected race."""
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
    except FileNotFoundError:
        return None
    # comm can contain spaces and closing parentheses.
    return text.rsplit(")", 1)[1].split()[0]


def compute_pids(timeout):
    output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True, timeout=timeout,
    )
    return {int(line.strip()) for line in output.splitlines() if line.strip()}


class Engine:
    def __init__(
        self,
        data_dir,
        root,
        config,
        presets,
        runtime,
        *,
        port=31010,
        command_factory=plan.launch,
        inventory=gpu_inventory,
        readiness=wait_ready,
        rank_verify=verify_rank_mapping,
        inspect=inspect_media,
        client_factory=VideoClient,
        group_probe=process_group,
        compute_probe=compute_pids,
        worker_probe=worker_state,
        memory_reader=numa_memfree,
        cache_evictor=evict_model_cache,
        release_timeout=120,
        release_clock=time.monotonic,
        release_sleep=time.sleep,
    ):
        self.data, self.root = Path(data_dir).resolve(), Path(root).resolve()
        for name in ("jobs", "servers", "uploads"):
            (self.data / name).mkdir(parents=True, exist_ok=True)
        self.config, self.presets, self.runtime, self.port = config, presets, runtime, port
        self.expected_output = json.loads((self.root / "config/workload.json").read_text())[
            "expected_output"
        ]
        self.command_factory, self.inventory, self.readiness = command_factory, inventory, readiness
        self.rank_verify, self.inspect, self.client_factory = rank_verify, inspect, client_factory
        if release_timeout <= 0:
            raise ValueError("release_timeout must be positive")
        self.group_probe, self.compute_probe = group_probe, compute_probe
        self.release_timeout = release_timeout
        self.release_clock, self.release_sleep = release_clock, release_sleep
        threshold = config.get("copy_engine_min_numa_free_gib", 96)
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or threshold <= 0:
            raise ValueError("copy_engine_min_numa_free_gib must be finite and positive")
        self.numa_min_bytes = threshold * 1024**3
        self.memory_reader, self.cache_evictor = memory_reader, cache_evictor
        self.worker_probe, self.worker_pids = worker_probe, set()
        self.release_pids = set()
        self.uploads = Uploads(self.data / "uploads")
        self.lifecycle = threading.RLock()
        self.lock = threading.RLock()
        self.changed = threading.Condition(self.lock)
        self.stop_event = threading.Event()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="h3-demo-worker")
        self.jobs, self.queue = {}, []
        self.process = None
        self.server = dict(state="stopped", config=None, id=None, current_job=None)
        self.log = None
        self.log_stream = None
        self.cold = False
        self.busy = False
        for path in sorted((self.data / "jobs").glob("*/job.json")):
            job = json.loads(path.read_text())
            if job["state"] not in TERMINAL and job["state"] != "queued":
                job.update(state="failed", error="service restarted", finished_unix=time.time())
                write_json(path, job)
            self.jobs[job["id"]] = job
        self.queue = [
            j["id"]
            for j in sorted(self.jobs.values(), key=lambda j: j["sequence"])
            if j["state"] == "queued"
        ]
        with self.lock:
            self._schedule()

    def _save(self, job):
        write_json(self.data / "jobs" / job["id"] / "job.json", job)
        self.changed.notify_all()

    def _set(self, job, **fields):
        with self.lock:
            if job["state"] == "cancelled":
                return
            job.update(fields)
            self._save(job)

    def status(self):
        with self.lock:
            return copy.deepcopy(
                dict(server=self.server, queue=self.queue, queue_length=len(self.queue))
            )

    def history(self):
        with self.lock:
            return copy.deepcopy(
                sorted(self.jobs.values(), key=lambda j: j["created_unix"], reverse=True)
            )

    def get(self, uid):
        with self.lock:
            job = copy.deepcopy(self.jobs[identifier(uid)])
            job["queue_position"] = self.queue.index(uid) + 1 if uid in self.queue else None
            return job

    def reference(self, draft):
        official = self.presets["t2va"]
        if (
            any(draft[k] != official[k] for k in ("task", "prompt", "target", "seed"))
            or draft["conditions"]
        ):
            return None
        for row in self.config["report_references"]:
            if (
                row["steps"] == draft["num_inference_steps"]
                and row["options"] == draft["options"]
                and draft["predictor"] == "general"
            ):
                return row
        return None

    def materialize(self, body):
        if not isinstance(body, dict):
            raise ValueError("JSON body must be an object")
        conditions = body["conditions"]
        if not isinstance(conditions, list) or len(conditions) > 32:
            raise ValueError("conditions must be a list of at most 32 entries")
        for item in conditions:
            if not isinstance(item, dict):
                raise ValueError("Condition must be an object")
            keys = {"type", "role"}
            if item["role"] == "keyframe":
                keys.add("frame_index")
            if "upload_id" in item:
                keys.add("upload_id")
                identifier(item["upload_id"])
            else:
                keys.update(("preset_id", "index"))
                if (
                    not isinstance(item["preset_id"], str)
                    or item["preset_id"] not in self.presets
                    or type(item["index"]) is not int
                    or not 0 <= item["index"] < len(self.presets[item["preset_id"]]["conditions"])
                ):
                    raise ValueError("Invalid preset material reference")
            plan.require_object(item, keys)
        draft = copy.deepcopy(body)
        metadata = []
        materials = {}
        hashes = {}
        manifest = None
        for item in draft["conditions"]:
            if "upload_id" in item:
                uid = item.pop("upload_id")
                if uid not in materials:
                    materials[uid] = self.uploads.get(uid)
                path, record = materials[uid]
            elif "preset_id" in item:
                preset_id = item.pop("preset_id")
                index = item.pop("index")
                if manifest is None:
                    manifest = json.loads((self.data / "presets" / "manifest.json").read_text())
                record = manifest[preset_id][index]
                path = contained(self.data / "presets", record["filename"])
            else:
                raise ValueError(
                    "Conditions require upload_id or preset_id/index; raw paths are forbidden"
                )
            if path not in hashes:
                hashes[path] = plan.sha256(path)
            if hashes[path] != record["sha256"]:
                raise ValueError("Stored material checksum mismatch")
            if "uri" in item:
                raise ValueError("Client-supplied paths are forbidden")
            kind = "video" if item["type"] == "video_audio" else item["type"]
            if kind != record["kind"]:
                raise ValueError("Condition type does not match stored media")
            if item["type"] == "video_audio" and not record["media"]["has_audio"]:
                raise ValueError("video_audio requires a soundtrack")
            item["uri"] = str(path)
            metadata.append(dict(record["media"], sha256=record["sha256"]))
        return draft, metadata

    def planning(self, body):
        draft, metadata = self.materialize(body)
        with self.lock:
            key = copy.deepcopy(self.server["config"])
            queue_length = len(self.queue)
        value = plan.resolve(
            draft,
            geometry=self.runtime.geometry,
            text_token_limit=self.runtime.text_token_limit,
            veda_support=self.runtime.veda_support,
            row_count=self.runtime.row_count,
            whitelisted=self.runtime.whitelisted,
            checkpoint=self.runtime.checkpoint,
            current_key=key,
            references=self.reference,
        )
        for condition, media in zip(value["draft"]["conditions"], metadata, strict=True):
            condition["sha256"] = media["sha256"]
        value["labels"] = plan.labels(draft["conditions"], metadata)
        value["queue_length"] = queue_length
        return value

    def enqueue(self, body, *, system=False):
        resolved = self.planning(body)
        if not resolved["task_availability"]["available"]:
            raise ValueError(resolved["task_availability"]["reason"])
        # Never silently execute a configuration different from the submitted one.
        if resolved["draft"]["options"] != body["options"]:
            raise ValueError(
                "Options changed during validation; review /api/plan and submit its effective options"
            )
        uid = uuid.uuid4().hex
        directory = self.data / "jobs" / uid
        (directory / "inputs").mkdir(parents=True)
        draft = resolved["draft"]
        for index, condition in enumerate(draft["conditions"]):
            source = Path(condition["uri"])
            destination = directory / "inputs" / (str(index) + source.suffix)
            shutil.copyfile(source, destination)
            condition["uri"] = str(destination)
        request = plan.payload(draft)
        write_json(directory / "request.json", request)
        job = dict(
            id=uid,
            state="queued",
            created_unix=time.time(),
            system=system,
            plan=resolved,
            error=None,
            progress=None,
            summary=None,
            cold=None,
            phases=[],
        )
        with self.lock:
            if self.stop_event.is_set():
                raise RuntimeError("Service is shutting down")
            job["sequence"] = max((j["sequence"] for j in self.jobs.values()), default=0) + 1
            self.jobs[uid] = job
            self.queue.append(uid)
            self._save(job)
            self._schedule()
        return uid

    def preload_if_idle(self, body):
        with self.lock:
            if self.busy or self.queue:
                logging.info("Skipping default preload: restored or active work has priority")
                return False
            self.preload(body)
            return True

    def preload(self, body):
        resolved = self.planning(body)
        if not resolved["task_availability"]["available"]:
            raise ValueError(resolved["task_availability"]["reason"])
        uid = uuid.uuid4().hex
        directory = self.data / "jobs" / uid
        directory.mkdir()
        job = dict(
            id=uid,
            state="preparing_server",
            created_unix=time.time(),
            system=True,
            preload=True,
            plan=resolved,
            error=None,
            progress=None,
            summary=None,
            cold=None,
            phases=[],
        )
        with self.lock:
            if self.busy or self.queue:
                raise RuntimeError("Cannot preload ahead of restored jobs")
            job["sequence"] = max((j["sequence"] for j in self.jobs.values()), default=0) + 1
            self.jobs[uid] = job
            self._save(job)
            self.busy = True
            future = self.executor.submit(self._preload, job)
            future.add_done_callback(lambda result: self._done(uid, result))
        return uid

    def _preload(self, job):
        with self.lock:
            if job["state"] == "cancelled":
                return
            self.server["current_job"] = job["id"]
        self._ensure_server(job)
        with self.lock:
            if job["state"] != "cancelled":
                self._set(job, state="completed", finished_unix=time.time())

    def _schedule(self):
        if self.busy or not self.queue or self.stop_event.is_set():
            return
        self.busy = True
        uid = self.queue.pop(0)
        future = self.executor.submit(self._run, self.jobs[uid])
        future.add_done_callback(lambda result: self._done(uid, result))

    def _done(self, uid, future):
        error = future.exception()
        if error is not None:
            logging.error("Job %s failed", uid, exc_info=(type(error), error, error.__traceback__))
        if error is not None:
            self._set(self.jobs[uid], state="failed", error=str(error), finished_unix=time.time())
        if error is not None or self.jobs[uid]["state"] == "cancelled":
            try:
                self._stop_server()
            except Exception as cleanup_error:
                logging.exception("Server cleanup failed for job %s", uid)
                if error is None:
                    error = cleanup_error
                else:
                    with self.lock:
                        self.jobs[uid]["cleanup_error"] = str(cleanup_error)
        with self.lock:
            job = self.jobs[uid]
            if error is not None and job["state"] != "cancelled":
                job.update(state="failed", error=str(error), finished_unix=time.time())
            self._save(job)
            self.server["current_job"] = None
            self.busy = False
            self._schedule()

    def _phase(self, job, phase, **details):
        with self.lock:
            job["phases"].append(dict(phase=phase, unix=time.time(), **details))
            self.server["state"] = phase
            self._save(job)

    def _stop_server(self, *, expected=None):
        with self.lifecycle:
            with self.lock:
                if expected is not None and self.process is not expected:
                    return
                process, stream = self.process, self.log_stream
                self.server.update(state="stopping", config=None)
            if process is not None:
                _, members = self.group_probe(process.pid)
                self.release_pids.update(members | {process.pid})
                stop_owned_process(process)
                self._wait_released(process.pid)
            with self.lock:
                if stream is not None:
                    stream.close()
                self.process = None
                self.worker_pids.clear()
                self.log_stream = None
                self.server.update(state="stopped", config=None)

    def _wait_released(self, pgid):
        deadline = self.release_clock() + self.release_timeout
        active = set()
        while True:
            alive, members = self.group_probe(pgid)
            self.release_pids.update(members)
            remaining = deadline - self.release_clock()
            if remaining <= 0:
                raise RuntimeError(
                    f"GPU release timed out for process group {pgid}; "
                    f"group PIDs: {sorted(members)}; compute PIDs: {sorted(active)}"
                )
            try:
                active = self.compute_probe(min(5, remaining)) & self.release_pids
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"GPU release probe timed out for process group {pgid}; "
                    f"unreleased PIDs: {sorted(self.release_pids)}"
                ) from exc
            if not alive and not active:
                self.release_pids.clear()
                return
            if self.release_clock() >= deadline:
                raise RuntimeError(
                    f"GPU release timed out for process group {pgid}; "
                    f"group PIDs: {sorted(members)}; compute PIDs: {sorted(active)}"
                )
            remaining = deadline - self.release_clock()
            if remaining > 0:
                self.release_sleep(min(0.25, remaining))

    def _prepare_memory(self, job):
        before = self.memory_reader()
        if not before or any(type(value) is not int or value < 0 for value in before.values()):
            raise ValueError("Invalid NUMA MemFree snapshot")
        eviction = any(value < self.numa_min_bytes for value in before.values())
        details = dict(before_bytes=before, after_bytes=None, eviction_ran=eviction,
                       minimum_bytes=self.numa_min_bytes)
        self._phase(job, "cache_eviction" if eviction else "numa_preparation", **details)
        if eviction:
            result = self.cache_evictor(self.config)
            logging.info("Model page-cache eviction: %s; NUMA MemFree before: %s", result, before)
            after = self.memory_reader()
            if set(after) != set(before) or any(type(value) is not int or value < 0 for value in after.values()):
                raise ValueError("NUMA MemFree nodes changed or invalid after eviction")
            details["eviction"] = result
        else:
            after = before
        details["after_bytes"] = after
        with self.lock:
            job["phases"][-1].update(details)
            self._save(job)
        logging.info("NUMA MemFree after preparation: %s; eviction ran: %s", after, eviction)
        low = [f"{node}: {value / 1024**3:.2f} GiB" for node, value in sorted(after.items())
               if value < self.numa_min_bytes]
        if low:
            raise RuntimeError(
                f"Copy Engine transport requires at least {self.numa_min_bytes / 1024**3:g} GiB "
                f"MemFree on every NUMA node after model cache eviction; {', '.join(low)}")

    def _ensure_server(self, job):
        with self.lifecycle:
            draft = job["plan"]["draft"]
            key = plan.server_key(draft)
            if (
                self.process is not None
                and self.process.poll() is None
                and self.server["config"] == key
            ):
                return
            self._phase(job, "stopping")
            self._stop_server()
            inventory = self.inventory(["0", "1", "2", "3"])
            with socket.socket() as test:
                test.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                test.bind(("127.0.0.1", self.port))
            if draft["options"]["veda"]:
                self.runtime.verify_predictor(draft["predictor"])
            available = self.runtime.checkpoint(key["variant"])
            if not available["available"]:
                raise RuntimeError(available["reason"])
            if draft["options"]["p2p"]:
                self._prepare_memory(job)
            sid = uuid.uuid4().hex
            directory = self.data / "servers" / sid
            directory.mkdir()
            name = "h3demo-" + sid
            command, additions = self.command_factory(draft, self.config, self.root, self.port, name)
            environment = {
                k: v for k, v in os.environ.items() if not k.startswith(("H3BENCH_", "MIOWTION_"))
            }
            environment.update(additions)
            self._phase(job, "launching")
            with self.lock:
                if job["state"] == "cancelled" or self.stop_event.is_set():
                    raise RuntimeError("Cancelled before server launch")
                self.log = directory / "engine.log"
                self.log_stream = self.log.open("ab", buffering=0)
                self.process = subprocess.Popen(
                    command,
                    cwd=directory,
                    env=environment,
                    stdout=self.log_stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                self.server.update(id=sid)
                process = self.process
        self._phase(job, "loading")
        client = self.client_factory(f"http://127.0.0.1:{self.port}")
        self.readiness(process, client, name, plan.scenario(draft)["tp"], 1800)
        _, members = self.group_probe(process.pid)
        self.worker_pids = members - {process.pid}
        self.rank_verify(self.log, plan.scenario(draft), inventory)
        self.installation = InstallationEvidence(self.log, draft["options"])
        with self.lock:
            if job["state"] == "cancelled" or self.stop_event.is_set():
                raise RuntimeError("Cancelled while preparing server")
            self.server["config"] = key
            self.cold = True
        self._phase(job, "ready")

    def _run(self, job):
        begin = time.time()
        with self.lock:
            if job["state"] == "cancelled":
                return
            self.server["current_job"] = job["id"]
            self._set(
                job,
                state="preparing_server",
                preparing_unix=begin,
                queue_wait_s=begin - job["created_unix"],
            )
        self._ensure_server(job)
        if job["state"] == "cancelled":
            return
        draft = job["plan"]["draft"]
        directory = self.data / "jobs" / job["id"]
        tail = Tail(self.log, directory / "request-engine.log", self.log.stat().st_size)
        started = time.perf_counter()
        with self.lock:
            if job["state"] == "cancelled" or self.stop_event.is_set():
                raise RuntimeError("Cancelled before submission")
            self._set(
                job,
                state="running",
                cold=self.cold,
                running_unix=time.time(),
                preparation_s=time.time() - begin,
                server_id=self.server["id"],
            )
            self.cold = False
        client = self.client_factory(f"http://127.0.0.1:{self.port}")
        response = client.json_request("/v1/videos", plan.payload(draft), timeout=30)
        remote_id = response["id"]
        import re

        if (
            not isinstance(remote_id, str)
            or re.fullmatch("[A-Za-z0-9_-]{1,200}", remote_id) is None
        ):
            raise ValueError("Invalid runtime job ID")
        self._set(job, remote_id=remote_id)
        deadline = time.monotonic() + 7200
        while True:
            if job["state"] == "cancelled" or self.stop_event.is_set():
                raise RuntimeError("Job cancelled")
            if self.process is None or self.process.poll() is not None:
                raise RuntimeError("Inference server crashed during request")
            values = tail.read()
            error = tail.request_error(remote_id)
            if error is not None:
                raise RuntimeError(error)
            for pid in sorted(self.worker_pids):
                state = self.worker_probe(pid)
                if state in (None, "Z", "X", "x"):
                    raise RuntimeError(f"Inference server worker {pid} exited or became a zombie (state={state})")
            if response["status"] == "completed":
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("Generation exceeded two hours")
            if response["status"] not in (
                "queued",
                "in_progress",
                "pending",
                "running",
                "processing",
            ):
                raise RuntimeError(f"Inference failed: {response}")
            self._set(job, progress=summarize(values))
            self.stop_event.wait(0.5)
            response = client.json_request(f"/v1/videos/{remote_id}", timeout=30)
        ready = time.perf_counter()
        self._set(job, state="finalizing")
        temporary = directory / "output.part"
        with urllib.request.urlopen(
            f"http://127.0.0.1:{self.port}/v1/videos/{remote_id}/content", timeout=60
        ) as stream, temporary.open("wb") as output:
            shutil.copyfileobj(stream, output, length=1024**2)
        downloaded = time.perf_counter()
        geometry = job["plan"]["geometry"]
        expected = {key: geometry[key] for key in ("width", "height", "frames", "fps")}
        expected.update(
            {
                key: self.expected_output[key]
                for key in ("audio_sample_rate", "audio_video_drift_tolerance_s")
            }
        )
        media = self.inspect(temporary, expected)
        values = tail.read()
        if tail.partial:
            raise RuntimeError("Incomplete trailing engine log record at completion")
        self.installation.verify()
        predictor = self.config["predictors"][draft["predictor"]]
        verify_execution(
            values,
            draft,
            predictor_path=predictor["path"],
            budget_kind=predictor["budget_kind"],
            request_id=remote_id,
        )
        summary = summarize(values)
        summary.update(
            queue_wait_s=job["queue_wait_s"],
            preparation_s=job["preparation_s"],
            request_latency_s=ready - started,
            download_s=downloaded - ready,
            request_to_download_s=downloaded - started,
            server_inference_s=response["inference_time_s"],
            sha256=plan.sha256(temporary),
            media=media,
            cold=job["cold"],
        )
        with (directory / "records.jsonl").open("w") as stream:
            for kind, entries in values.items():
                for item in entries:
                    stream.write(json.dumps(dict(kind=kind, **item)) + "\n")
        write_json(directory / "summary.json", summary)
        with self.lock:
            if job["state"] == "cancelled" or self.stop_event.is_set():
                raise RuntimeError("Cancelled during finalization")
            temporary.replace(directory / "output.mp4")
            self._set(
                job, state="completed", summary=summary, progress=summary, finished_unix=time.time()
            )

    def cancel(self, uid):
        with self.lock:
            job = self.jobs[identifier(uid)]
            if job["state"] in TERMINAL:
                raise ValueError("Job is already terminal")
            running = uid == self.server["current_job"]
            process = self.process
            if uid in self.queue:
                self.queue.remove(uid)
            job.update(state="cancelled", finished_unix=time.time())
            self._save(job)
        if running and process is not None:
            self._stop_server(expected=process)
        return self.get(uid)

    def delete(self, uid):
        with self.lock:
            job = self.jobs[identifier(uid)]
            if job["state"] not in TERMINAL:
                raise ValueError(f"Cannot delete a {job['state']} job; cancel it first")
            if uid in self.queue or uid == self.server["current_job"]:
                raise ValueError(
                    "Cannot delete a queued or current job; cancel it first and wait for it to finish"
                )
            deleted = self.data / "deleted"
            deleted.mkdir(exist_ok=True)
            destination = deleted / uid
            if destination.exists() or destination.is_symlink():
                raise ValueError(f"Deleted job destination already exists: {uid}")
            (self.data / "jobs" / uid).rename(destination)
            del self.jobs[uid]
            return {"id": uid, "deleted": True}

    def close(self):
        self.stop_event.set()
        self._stop_server()
        self.executor.shutdown(wait=True, cancel_futures=False)

    def file(self, uid, kind, index=None):
        job = self.get(uid)
        directory = self.data / "jobs" / uid
        if kind == "video":
            if job["state"] != "completed":
                raise ValueError("Video is not complete")
            return contained(directory, "output.mp4")
        conditions = job["plan"]["draft"]["conditions"]
        if type(index) is not int or not 0 <= index < len(conditions):
            raise ValueError("Invalid input index")
        return contained(directory / "inputs", Path(conditions[index]["uri"]).name)
