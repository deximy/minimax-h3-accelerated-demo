"""Activate the explicit benchmark extension in spawned inference workers."""

import os
import sys
import traceback

if os.environ.get("H3BENCH_METRICS_ENABLED") == "1":
    try:
        from h3bench.instrumentation import install as install_metrics
        install_metrics()
    except Exception:
        traceback.print_exc(file=sys.stderr)
        os._exit(78)

if (os.environ.get("H3BENCH_VEDA_ENABLED") == "1" or "H3BENCH_ULYSSES_TRANSPORT" in os.environ
        or "H3BENCH_ULYSSES_OUTPUT_OVERLAP" in os.environ or "H3BENCH_ULYSSES_QKV_OVERLAP" in os.environ):
    try:
        from h3bench.veda_hook import install
        install(enable_veda=os.environ.get("H3BENCH_VEDA_ENABLED") == "1")
    except Exception:
        traceback.print_exc(file=sys.stderr)
        # Python otherwise logs sitecustomize exceptions and continues. A
        # missing sparse extension must never silently measure Cube instead.
        os._exit(78)
