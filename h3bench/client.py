from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path


class VideoClient:
    """The documented SGLang asynchronous video API, with bounded polling."""

    def __init__(self, base_url: str, request_timeout: float = 7200, poll_interval: float = 1):
        self.base_url = base_url.rstrip("/")
        self.request_timeout = request_timeout
        self.poll_interval = poll_interval

    def json_request(self, path: str, payload: dict | None = None, timeout: float = 30) -> dict:
        body = None if payload is None else json.dumps(payload).encode()
        request = urllib.request.Request(
            self.base_url + path, data=body,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                value = json.loads(response.read(4 * 1024 * 1024))
        except urllib.error.HTTPError as exc:
            with exc:
                detail = exc.read(16 * 1024).decode("utf-8", errors="replace")
            raise urllib.error.HTTPError(exc.url, exc.code, f"{exc.reason}: {detail}", exc.headers, None) from exc
        if not isinstance(value, dict):
            raise ValueError("Server returned a non-object JSON response")
        return value

    def healthy(self, timeout: float = 3) -> bool:
        with urllib.request.urlopen(self.base_url + "/health", timeout=timeout) as response:
            return response.status == 200

    def generate(self, payload: dict, destination: Path) -> dict:
        started = time.perf_counter()
        deadline = started + self.request_timeout

        def remaining() -> float:
            value = deadline - time.perf_counter()
            if value <= 0:
                raise TimeoutError("Video generation exceeded its request deadline")
            return value

        response = self.json_request("/v1/videos", payload, timeout=remaining())
        job_id = response.get("id", "")
        if not isinstance(job_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,200}", job_id):
            raise ValueError("Server did not return a valid video job ID")
        while response.get("status") != "completed":
            if response.get("status") in {"failed", "cancelled", "canceled"}:
                raise RuntimeError(f"Video job {job_id} failed: {response.get('error', response['status'])}")
            if response.get("status") not in {"queued", "in_progress", "pending", "running", "processing"}:
                raise ValueError(f"Unexpected video job status: {response.get('status')!r}")
            time.sleep(min(self.poll_interval, remaining()))
            response = self.json_request(f"/v1/videos/{job_id}", timeout=min(30, remaining()))
        ready_at = time.perf_counter()
        temporary = destination.with_suffix(".part")
        try:
            with urllib.request.urlopen(
                self.base_url + f"/v1/videos/{job_id}/content", timeout=min(60, remaining())
            ) as stream, temporary.open("wb") as output:
                while True:
                    remaining()
                    chunk = stream.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
            if temporary.stat().st_size == 0:
                raise ValueError("Server returned an empty video")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        return {
            "job_id": job_id, "request_to_ready_s": ready_at - started,
            "request_to_download_s": time.perf_counter() - started,
            "download_s": time.perf_counter() - ready_at,
            "server_inference_time_s": response.get("inference_time_s"),
            "server_size": response.get("size"), "server_seconds": response.get("seconds"),
        }
