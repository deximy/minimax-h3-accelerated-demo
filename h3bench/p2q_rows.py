"""Packed H3 row arithmetic and strictly validated empirical P2q evidence."""

import datetime
import json
from pathlib import Path

ALIGNMENT = 64
SP_DEGREE = 2


def _positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def local_rows(used_rows: int, *, sp: int = SP_DEGREE, alignment: int = ALIGNMENT) -> int:
    _positive(used_rows, "used_rows")
    _positive(sp, "sp")
    _positive(alignment, "alignment")
    padded = ((used_rows + alignment - 1) // alignment) * alignment
    if padded % sp:
        raise ValueError("padded row count must be divisible by sp")
    return padded // sp


def default_spec_local_rows(text_tokens: int) -> int:
    return local_rows(107856 + 1206 + _positive(text_tokens, "text_tokens"))


def default_spec_row_counts(max_text_tokens: int) -> tuple[int, ...]:
    _positive(max_text_tokens, "max_text_tokens")
    return tuple(sorted({default_spec_local_rows(n) for n in range(1, max_text_tokens + 1)}))


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def load_whitelist(path) -> frozenset[int]:
    data = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_object)
    if (type(data) is not dict or set(data) != {"schema", "description", "rows"}
            or type(data["schema"]) is not int or data["schema"] != 1
            or not isinstance(data["description"], str) or not data["description"].strip()
            or type(data["rows"]) is not list):
        raise ValueError("whitelist requires schema=1, nonempty description, and rows array")
    seen = set()
    required = {"rows", "result", "phases", "evidence", "validated_utc", "host", "source", "notes"}
    for entry in data["rows"]:
        if type(entry) is not dict or not required <= entry.keys() or entry.keys() - required - {"hardware", "runtime"}:
            raise ValueError("whitelist entry has missing or unknown fields")
        rows = _positive(entry["rows"], "rows")
        if rows in seen:
            raise ValueError(f"duplicate whitelist rows: {rows}")
        seen.add(rows)
        if entry["result"] != "byte-identical":
            raise ValueError("whitelist result must be byte-identical")
        phases = entry["phases"]
        if (type(phases) is not list or not phases or any(type(p) is not str or p not in ('a', 'b', 'c') for p in phases)
                or len(set(phases)) != len(phases)):
            raise ValueError("phases must be a nonempty unique subset of a/b/c")
        for name in ("evidence", "validated_utc", "host", "source", "notes"):
            if not isinstance(entry[name], str) or not entry[name].strip():
                raise ValueError(f"{name} must be a nonempty string")
        stamp = entry["validated_utc"]
        if 'T' not in stamp or not stamp.endswith(('Z', '+00:00')):
            raise ValueError("validated_utc must be ISO-8601 UTC")
        parsed = datetime.datetime.fromisoformat(stamp)
        if parsed.utcoffset() != datetime.timedelta(0):
            raise ValueError("validated_utc must be ISO-8601 UTC")
        if "hardware" in entry and type(entry["hardware"]) is not list:
            raise ValueError("hardware must be an array copied from the result")
        if "runtime" in entry and type(entry["runtime"]) is not list:
            raise ValueError("runtime must be an array of recorded rank metadata")
    return frozenset(seen)
