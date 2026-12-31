#!/usr/bin/env python3
"""Run the authenticated customer demo on the GPU host."""

import argparse
import copy
import json
import logging
import os
from pathlib import Path
import signal
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from h3bench.demo.engine import Engine
from h3bench.demo.http import password_file, server
from h3bench.demo.runtime import Runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--password-file", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "config/demo.json")
    parser.add_argument("--server-port", type=int, default=31010)
    parser.add_argument("--preload-default", action="store_true")
    parser.add_argument("--warmup-job", action="store_true")
    args = parser.parse_args()
    password = password_file(args.password_file)
    os.umask(0o077)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = json.loads(args.config.read_text())
    presets = json.loads((ROOT / "config/demo-presets.json").read_text())
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    runtime = Runtime(config, ROOT)
    engine = Engine(args.data_dir, ROOT, config, presets, runtime, port=args.server_port)
    catalog = dict(config, presets=presets)
    httpd = server((args.host, args.port), engine, catalog, password)

    def shutdown(signum, frame):
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    try:
        default = copy.deepcopy(presets["t2va"])
        default.update(options=config["default_options"], predictor="general")
        if args.warmup_job:
            engine.enqueue(default, system=True)
        elif args.preload_default:
            engine.preload_if_idle(default)
        logging.info("Customer demo listening on %s:%s", args.host, args.port)
        httpd.serve_forever()
    finally:
        httpd.server_close()
        engine.close()


if __name__ == "__main__":
    main()
