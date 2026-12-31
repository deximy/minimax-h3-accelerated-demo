"""Incremental log records, progress summaries, and execution evidence."""

from pathlib import Path
from types import SimpleNamespace
import statistics
import re
from h3bench.metrics import records

MARKERS = (
    "H3_DEMO_TRANSPORT",
    "H3_DEMO_STAGE",
    "H3_DEMO_STEP",
    "H3_DEMO_LAYOUT",
    "H3_STAGE_METRIC",
    "H3_API_METRIC",
    "H3_MP4_METRIC",
    "H3_SAVE_METRIC",
    "H3_VEDA_LAYOUT",
    "H3_VEDA_STEP",
    "H3_P2Q_SHAPE_CHECK",
)
INSTALLATIONS = {
    "veda": "H3_VEDA_EXTENSION installed",
    "p2p": "H3_HOST_STAGED_A2A installed",
    "p2o": "H3_VEDA_OUTPUT_OVERLAP installed",
    "p2q": "H3_VEDA_QKV_OVERLAP installed",
}


class Tail:
    """Buffer incomplete lines and reuse the benchmark's concatenated-record parser."""

    def __init__(self, source, spool, offset=0):
        self.source, self.spool = Path(source), Path(spool)
        self.offset = offset
        self.partial = b""
        self.errors = {}
        self.values = {marker: [] for marker in MARKERS}
        self.spool.write_bytes(b"")

    def read(self):
        with self.source.open("rb") as stream:
            stream.seek(self.offset)
            chunk = stream.read()
        self.offset += len(chunk)
        data = self.partial + chunk
        end = data.rfind(b"\n") + 1
        self.partial = data[end:]
        if end:
            with self.spool.open("ab") as stream:
                stream.write(data[:end])
            completed = data[:end].decode(errors="replace")
            for match in re.finditer(
                r"Error executing (?:grouped )?request ([A-Za-z0-9_-]{1,200}):[^\r\n]*?"
                r"(?=Error executing (?:grouped )?request |H3_[A-Z_]+ |[\r\n]|$)", completed
            ):
                self.errors.setdefault(match[1], " ".join(match[0].split()))
            source = SimpleNamespace(read_text=lambda **kwargs: completed)
            for marker in MARKERS:
                self.values[marker].extend(records(source, marker))
        return self.values

    def request_error(self, request_id):
        """Return a completed error line for this exact request, if observed."""
        return self.errors.get(request_id)


def summarize(values):
    stages = {}
    for item in values["H3_DEMO_STAGE"]:
        if item["event"] == "cuda":
            name = item["stage"]
            stages[name] = (
                max(stages[name], item["cuda_span_s"]) if name in stages else item["cuda_span_s"]
            )
    steps = {}
    for item in values["H3_DEMO_STEP"]:
        index = item["step"]
        steps[index] = (
            max(steps[index], item["cuda_span_s"]) if index in steps else item["cuda_span_s"]
        )
    series = [{"step": key, "seconds": value} for key, value in sorted(steps.items())]
    total = sum(stages.values())
    stage_rows = [
        dict(stage=name, seconds=value, share=value / total if total else 0)
        for name, value in stages.items()
    ]
    spans = list(steps.values())
    active = None
    for item in values["H3_DEMO_STAGE"]:
        if item["event"] == "begin":
            active = item["stage"]
    layout = values["H3_DEMO_LAYOUT"][0] if values["H3_DEMO_LAYOUT"] else None
    stats = dict(min=min(spans), mean=statistics.mean(spans), max=max(spans)) if spans else None
    eta = None
    if spans:
        eta = max(0, values["H3_DEMO_STEP"][-1]["steps_total"] - len(spans)) * stats["mean"]
    evidence = {item["qkv_overlap_evidence"] for item in values["H3_VEDA_STEP"]
                if item.get("qkv_overlap_evidence") is not None}
    return dict(
        stages=stage_rows, steps=series, step_stats=stats, stage=active, layout=layout, eta_s=eta,
        qkv_overlap_evidence=next(iter(evidence)) if len(evidence) == 1 else None,
    )


def verify_installed(log, options, *, ready=False):
    _verify_installation_text(Path(log).read_text(errors="replace"), options, ready=ready)


def _verify_installation_text(text, options, *, ready):
    for option, marker in INSTALLATIONS.items():
        present = marker in text
        if ready and option == "p2p" and options[option]:
            continue  # Buffers are initialized on the first actual exchange.
        if present != options[option]:
            raise RuntimeError(
                f"Adapter evidence mismatch for {option}: expected installed={options[option]}"
            )


class InstallationEvidence:
    """Verify installation once; incrementally observe the first P2' exchange."""

    def __init__(self, log, options):
        self.log, self.options = Path(log), dict(options)
        text = self.log.read_bytes()
        _verify_installation_text(text.decode(errors="replace"), options, ready=True)
        # Only the exchange-time marker needs further observation.
        marker = INSTALLATIONS["p2p"].encode()
        self.offset = len(text)
        self.suffix = text[-(len(marker) - 1):]
        self.present = marker in text

    def verify(self):
        if not self.present:
            marker = INSTALLATIONS["p2p"].encode()
            with self.log.open("rb") as stream:
                stream.seek(self.offset)
                chunk = stream.read()
            self.offset += len(chunk)
            text = self.suffix + chunk
            self.present = marker in text
            self.suffix = text[-(len(marker) - 1):]
        if self.present != self.options["p2p"]:
            raise RuntimeError(
                f"Adapter evidence mismatch for p2p: expected installed={self.options['p2p']}"
            )


def verify_execution(values, draft, *, predictor_path, budget_kind, request_id=None):
    options = draft["options"]
    steps = draft["num_inference_steps"]
    layouts = values["H3_DEMO_LAYOUT"]
    if sorted(x["rank"] for x in layouts) != list(range(4)):
        raise RuntimeError("Expected exactly one demo layout on each rank")
    ids = {x["request_id"] for x in layouts}
    if len(ids) != 1:
        raise RuntimeError("Mixed request IDs in job records")
    if request_id is not None and ids != {request_id}:
        raise RuntimeError("Execution records do not belong to the submitted runtime job")
    for rank in range(4):
        observed = [x for x in values["H3_DEMO_STEP"] if x["rank"] == rank]
        if sorted(x["step"] for x in observed) != list(range(steps)):
            raise RuntimeError(f"Missing or duplicate denoising timing on rank {rank}")
        if any(x["request_id"] not in ids or x["steps_total"] != steps for x in observed):
            raise RuntimeError(f"Incorrect denoising request identity on rank {rank}")
    stage_records = values["H3_DEMO_STAGE"]
    for rank in range(4):
        rows = [x for x in stage_records if x["rank"] == rank]
        names = {x["stage"] for x in rows}
        required = {
            "MiniMaxH3TextEncodingStage",
            "MiniMaxH3DenoisingStage",
            "MiniMaxH3DecodingStage",
        }
        if not required.issubset(names):
            raise RuntimeError(f"Missing pipeline stage evidence on rank {rank}")
        for name in names:
            entries = [x for x in rows if x["stage"] == name]
            if sorted(x["event"] for x in entries) != ["begin", "cuda", "end"]:
                raise RuntimeError(f"Incomplete stage timing for {name} on rank {rank}")
            if any(x["request_id"] not in ids for x in entries):
                raise RuntimeError("Stage request ID does not match the layout")
    transports = values["H3_DEMO_TRANSPORT"]
    if sorted(x["rank"] for x in transports) != list(range(4)):
        raise RuntimeError("Missing per-rank transport execution evidence")
    for item in transports:
        if item["request_id"] not in ids or (item["host_staged_calls"] > 0) != options["p2p"]:
            raise RuntimeError(f"Host-staged execution mismatch on rank {item['rank']}")
    if not options["veda"]:
        if values["H3_VEDA_LAYOUT"] or values["H3_VEDA_STEP"]:
            raise RuntimeError("Unrequested Veda execution")
        return
    evidence_levels = set()
    tp = 2 if options["tp2"] else 4
    for rank in range(4):

        def belongs(x):
            return x["tp_rank"] == rank % tp and x["ulysses_rank"] == rank // tp

        layout = [x for x in values["H3_VEDA_LAYOUT"] if belongs(x)]
        observed = [x for x in values["H3_VEDA_STEP"] if belongs(x)]
        if (
            len(layout) != 1
            or layout[0]["predictor_path"] != predictor_path
            or layout[0]["target_budget"]["kind"] != budget_kind
            or layout[0]["task"] != draft["task"]
        ):
            raise RuntimeError(f"Veda layout/predictor mismatch on rank {rank}")
        if sorted(x["step"] for x in observed) != list(range(steps)):
            raise RuntimeError(f"Missing Veda steps on rank {rank}")
        for option, field, mode in (("p2o", "output_overlap", "query-halves"),
                                    ("p2q", "qkv_overlap", "token-chunks")):
            if layout[0].get(field) != (mode if options[option] else None):
                raise RuntimeError(f"Veda {field} layout mismatch on rank {rank}")
        for item in observed:
            evidence = item.get("qkv_overlap_evidence")
            if options["p2q"]:
                if evidence not in ("offline", "runtime"):
                    raise RuntimeError(f"Missing QKV Chunk Overlap validation evidence on rank {rank}")
                evidence_levels.add(evidence)
            elif evidence is not None:
                raise RuntimeError(f"Unrequested QKV Chunk Overlap validation evidence on rank {rank}")
            if item["sparse_calls"] != (item["step"] + 1) * 50 or item["dense_calls"] != 0:
                raise RuntimeError(
                    f'Veda sparse call count mismatch on rank {rank}, step {item["step"]}'
                )
            for option, field, mode in [
                ("p2o", "output_overlap", "query-halves"),
                ("p2q", "qkv_overlap", "token-chunks"),
            ]:
                if options[option] and (field not in item or item[field] != mode):
                    raise RuntimeError(
                        f'{option} did not execute on rank {rank}, step {item["step"]}'
                    )
                if not options[option] and field in item and item[field] is not None:
                    raise RuntimeError(f"Unrequested {option} executed on rank {rank}")
    if len(evidence_levels) > 1:
        raise RuntimeError("QKV Chunk Overlap validation evidence differs across ranks or steps")
