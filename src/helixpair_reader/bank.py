"""Compare enrichment with a bank of single-factor references for a high-diversity library."""
import csv
import gzip
import math
from pathlib import Path

import numpy as np


def records(path, columns):
    opener = gzip.open if Path(path).suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = set(columns) - set(reader.fieldnames or [])
        if missing:
            raise ValueError("Missing bank/opportunity columns: " + ", ".join(sorted(missing)))
        yield from reader


def finite(row, name):
    value = float(row[name])
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def model_contrasts(path):
    totals = {}
    columns = ("pair", "reference", "group", "opportunity", "left_log_weight", "right_log_weight")
    for r in records(path, columns):
        group = r["group"]
        if group not in ("target", "background"):
            raise ValueError("Opportunity group must be target or background")
        w = finite(r, "opportunity")
        if w <= 0:
            raise ValueError("Supply only positive pre-selection opportunity weights")
        key = (r["pair"], r["reference"])
        buckets = totals.setdefault(key, {})
        mass, weighted = buckets.get(group, (-math.inf, -math.inf))
        logw = math.log(w)
        score = finite(r, "left_log_weight") + finite(r, "right_log_weight")
        if not math.isfinite(score):
            raise ValueError("Joint log weight must be finite")
        buckets[group] = (float(np.logaddexp(mass, logw)), float(np.logaddexp(weighted, logw + score)))
    out = {}
    for key, groups in totals.items():
        if len(groups) != 2:
            raise ValueError(f"Both opportunity groups are required for {key}")
        tm, tw = groups["target"]
        bm, bw = groups["background"]
        out[key] = (tw-tm) - (bw-bm)
    return out


def audit(path, tau=0.02, zeta=0.01, opportunities=None):
    if not all(math.isfinite(x) and x >= 0 for x in (tau, zeta)):
        raise ValueError("Both loss budgets must be finite and nonnegative")
    contrasts = model_contrasts(opportunities) if opportunities else None
    gates = ("kl_left", "kl_right", "bce_left", "bce_right")
    columns = ["pair", "reference", "count_threshold", *gates]
    if contrasts is None:
        columns.append("contrast")
    pairs, seen = {}, set()
    for r in records(path, columns):
        key = (r["pair"], r["reference"])
        if key in seen or not all(s and s.strip() for s in key):
            raise ValueError(f"Empty or duplicate pair/reference key: {key}")
        seen.add(key)
        if contrasts is not None and key not in contrasts:
            raise ValueError(f"Missing opportunity rows for {key}")
        value = contrasts[key] if contrasts is not None else finite(r, "contrast")
        if contrasts is not None and r.get("contrast") and not math.isclose(value, finite(r, "contrast"), rel_tol=1e-8, abs_tol=1e-10):
            raise ValueError(f"Opportunity and supplied contrasts disagree for {key}")
        c = finite(r, "count_threshold")
        group = pairs.setdefault(key[0], dict(threshold=c, refs=[]))
        if group["threshold"] != c:
            raise ValueError(f"References for {key[0]} require one common count threshold")
        rises = [finite(r, k) for k in gates]
        ok = all(x <= b for x, b in zip(rises, (tau, tau, zeta, zeta)))
        group["refs"].append((key[1], value, ok))
    if not pairs:
        raise ValueError("No reference observations")
    if contrasts is not None and contrasts.keys() != seen:
        raise ValueError("Opportunity and reference table keys must match exactly")
    out = []
    for pair, g in pairs.items():
        c, refs = g["threshold"], g["refs"]
        feasible = [(name, value) for name, value, ok in refs if ok]
        best, maximum = max(feasible, key=lambda x: x[1]) if feasible else (None, None)
        if c <= 0:
            status = "below_count_support"
        elif not feasible:
            status = "no_feasible_reference"
        elif maximum >= c:
            status = "estimated_witness"
        else:
            status = "unresolved"
        out.append(dict(pair=pair, status=status, count_threshold=c, references=len(refs),
                        feasible_references=len(feasible), best_feasible_reference=best, max_feasible=maximum,
                        largest_examined=max(v for _, v, _ in refs), full_class_upper=None))
    return out
