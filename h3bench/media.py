from __future__ import annotations

import json
import math
import subprocess
from fractions import Fraction
from pathlib import Path


def validate_probe(probe: dict, expected: dict) -> dict:
    videos = [s for s in probe.get("streams", []) if s.get("codec_type") == "video"]
    audios = [s for s in probe.get("streams", []) if s.get("codec_type") == "audio"]
    if len(videos) != 1 or len(audios) != 1:
        raise ValueError("Expected one video stream and one audio stream")
    video, audio = videos[0], audios[0]
    if (video.get("width"), video.get("height")) != (expected["width"], expected["height"]):
        raise ValueError(f"Unexpected output dimensions: {video.get('width')}x{video.get('height')}")
    fps = float(Fraction(video.get("avg_frame_rate", "0")))
    frame_count = int(video["nb_read_frames"])
    if fps != expected["fps"] or frame_count != expected["frames"]:
        raise ValueError(f"Unexpected frame contract: {frame_count} frames at {fps} FPS")
    if int(audio.get("sample_rate", 0)) != expected["audio_sample_rate"] or audio.get("channels") != 2:
        raise ValueError("Expected 32 kHz stereo audio")
    duration = frame_count / fps
    audio_duration = float(audio.get("duration", 0))
    tolerance = expected["audio_video_drift_tolerance_s"]
    if not math.isfinite(audio_duration) or audio_duration <= 0 or abs(audio_duration - duration) > tolerance:
        raise ValueError(f"Audio/video duration drift exceeds {tolerance * 1000:g} ms")
    return {
        "width": video["width"], "height": video["height"], "fps": fps,
        "frames": frame_count, "duration_s": duration, "audio_duration_s": audio_duration,
        "video_codec": video.get("codec_name"), "audio_codec": audio.get("codec_name"),
        "audio_sample_rate": int(audio["sample_rate"]), "audio_channels": 2,
    }


def inspect_media(path: Path, expected: dict) -> dict:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(path)],
        check=True, capture_output=True, text=True, timeout=180,
    )
    metadata = validate_probe(json.loads(result.stdout), expected)
    # Decode both streams: header inspection alone can accept truncated/corrupt media.
    subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-i", str(path), "-map", "0:v:0", "-map", "0:a:0", "-f", "null", "-"],
        check=True, capture_output=True, timeout=180,
    )
    return metadata
