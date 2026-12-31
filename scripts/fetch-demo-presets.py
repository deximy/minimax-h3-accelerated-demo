#!/usr/bin/env python3
"""Fetch only the pinned preset CDN materials, probe, and record their hashes."""

import argparse
import json
from pathlib import Path
import sys
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from h3bench.demo.plan import sha256
from h3bench.demo.storage import LIMITS, probe, write_json


class CDNRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def check_url(url):
    parts = urllib.parse.urlsplit(url)
    if (
        parts.scheme != "https"
        or parts.hostname != "cdn.hailuoai.com"
        or parts.username is not None
    ):
        raise ValueError("Preset downloads must stay on https://cdn.hailuoai.com")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    directory = args.data_dir.resolve() / "presets"
    directory.mkdir(parents=True, exist_ok=True)
    presets = json.loads((ROOT / "config/demo-presets.json").read_text())
    opener = urllib.request.build_opener(CDNRedirect())
    manifest = {}
    for task, preset in presets.items():
        manifest[task] = []
        for index, condition in enumerate(preset["conditions"]):
            uri = condition["uri"]
            check_url(uri)
            kind = "video" if condition["type"] == "video_audio" else condition["type"]
            suffix = Path(urllib.parse.urlsplit(uri).path).suffix
            if suffix.lower() not in (
                ".png",
                ".jpg",
                ".jpeg",
                ".webp",
                ".mp4",
                ".webm",
                ".mp3",
                ".wav",
                ".flac",
                ".ogg",
            ):
                raise ValueError("Unsupported preset suffix")
            path = directory / f"{task}-{index}{suffix}"
            size = 0
            with opener.open(uri, timeout=60) as stream, path.open("wb") as output:
                while chunk := stream.read(1024**2):
                    size += len(chunk)
                    if size > LIMITS[kind]:
                        raise ValueError("Preset exceeds input size limit")
                    output.write(chunk)
            manifest[task].append(
                dict(
                    filename=path.name,
                    kind=kind,
                    media=probe(path, kind),
                    sha256=sha256(path),
                    source=uri,
                )
            )
    write_json(directory / "manifest.json", manifest)
    print(f'Verified preset manifest: {directory / "manifest.json"}')


if __name__ == "__main__":
    main()
