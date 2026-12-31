"""Contained media storage and atomic JSON persistence."""

import json
import os
from pathlib import Path
import re
import subprocess
import uuid
from .plan import sha256

LIMITS = {"image": 20 * 1024**2, "video": 200 * 1024**2, "audio": 50 * 1024**2}
MIME = {
    "image/png": ("image", ".png"),
    "image/jpeg": ("image", ".jpg"),
    "image/webp": ("image", ".webp"),
    "video/mp4": ("video", ".mp4"),
    "video/webm": ("video", ".webm"),
    "audio/mpeg": ("audio", ".mp3"),
    "audio/wav": ("audio", ".wav"),
    "audio/x-wav": ("audio", ".wav"),
    "audio/flac": ("audio", ".flac"),
    "audio/ogg": ("audio", ".ogg"),
}


def contained(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError("Path escapes storage root")
    return path


def identifier(value):
    if not isinstance(value, str) or re.fullmatch("[a-f0-9]{32}", value) is None:
        raise ValueError("Invalid identifier")
    return value


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def probe(path, kind):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    data = json.loads(result.stdout)
    videos = [s for s in data["streams"] if s["codec_type"] == "video"]
    audios = [s for s in data["streams"] if s["codec_type"] == "audio"]
    if kind in ("image", "video") and len(videos) != 1:
        raise ValueError("Expected exactly one visual stream")
    if kind == "audio" and (not audios or videos):
        raise ValueError("Expected audio-only media")
    if kind == "image" and (audios or videos[0]["codec_name"] not in ("png", "mjpeg", "webp")):
        raise ValueError("Expected a PNG, JPEG or WebP image")
    value = dict(kind=kind, has_audio=bool(audios), streams=data["streams"])
    if videos:
        value.update(width=videos[0]["width"], height=videos[0]["height"])
    if kind != "image":
        duration = float(data["format"]["duration"])
        if not 0 < duration <= 600:
            raise ValueError("Input duration must be in (0, 600] seconds")
        value["duration_s"] = duration
    return value


class Uploads:
    def __init__(self, root, probe_fn=probe):
        self.root, self.probe = Path(root), probe_fn
        self.root.mkdir(parents=True, exist_ok=True)

    def store(self, stream, length, content_type):
        if content_type not in MIME:
            raise ValueError("Unsupported Content-Type")
        kind, suffix = MIME[content_type]
        if type(length) is not int or not 0 < length <= LIMITS[kind]:
            raise ValueError(f"{kind} upload exceeds limit or is empty")
        uid = uuid.uuid4().hex
        path = contained(self.root, uid + suffix)
        remaining = length
        with path.open("xb") as output:
            while remaining:
                chunk = stream.read(min(1024**2, remaining))
                if not chunk:
                    raise ValueError("Truncated upload body")
                output.write(chunk)
                remaining -= len(chunk)
        metadata = self.probe(path, kind)
        record = dict(
            id=uid,
            kind=kind,
            filename=path.name,
            media=metadata,
            sha256=sha256(path),
            label_preview={"image": "<Picture N>", "video": "<Video N>", "audio": "<Audio N>"}[
                kind
            ],
        )
        write_json(self.root / (uid + ".json"), record)
        return record

    def get(self, uid):
        record = json.loads(contained(self.root, identifier(uid) + ".json").read_text())
        return contained(self.root, record["filename"]), record
