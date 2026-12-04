"""Four-state molecular contrasts from one row per construct and reaction replicate."""
import csv
import gzip
import math
from pathlib import Path

KEY = ("pair", "rep", "insert")
STATES = ("U", "S", "P", "D")
EFFECTS = ("total", "monomers", "interaction")


def state_rows(path, minimum=5, pseudocount=0.5, reference=None):
    if minimum < 0 or pseudocount < 0 or not math.isfinite(pseudocount):
        raise ValueError("Minimum count and pseudocount must be finite and nonnegative")
    opener = gzip.open if Path(path).suffix.lower() == ".gz" else open
    result, seen = [], set()
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(KEY + STATES) <= set(reader.fieldnames or []):
            raise ValueError("Required CSV columns: pair,rep,insert,U,S,P,D")
        for lineno, row in enumerate(reader, 2):
            key = tuple(row[k].strip() for k in KEY)
            if not all(key) or key in seen:
                raise ValueError(f"Empty or duplicate pair/rep/insert at line {lineno}")
            seen.add(key)
            try:
                counts = [int(row[k]) for k in STATES]
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Expected integer counts at line {lineno}") from exc
            if min(counts) < 0:
                raise ValueError(f"Negative count at line {lineno}")
            eligible = min(counts) >= minimum and min(counts) + pseudocount > 0
            values = dict.fromkeys(EFFECTS)
            if eligible:
                u, s, p, d = [math.log(x + pseudocount) for x in counts]
                values = dict(total=d-u, monomers=s+p-2*u, interaction=d+u-s-p)
            result.append(dict(zip(KEY, key)) | dict(zip(STATES, counts)) | dict(
                min_state_count=min(counts), eligible=eligible) | values)
    if not result:
        raise ValueError("The count table has no observations")
    if reference:
        refs = {(r["pair"], r["rep"]): r for r in result if r["insert"] == reference}
        for r in result:
            key = r["pair"], r["rep"]
            if key not in refs:
                raise ValueError(f"Missing reference insert {reference!r} in pair/rep {key!r}")
            ref = refs[key]
            r["reference_insert"] = reference
            r["reference_eligible"] = ref["eligible"]
            for field in EFFECTS:
                r["delta_" + field] = r[field] - ref[field] if r["eligible"] and ref["eligible"] else None
    return result
