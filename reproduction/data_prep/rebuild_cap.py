"""Rebuild the optional 123 MB CAP model input from the frozen sequences and site calls."""
import argparse
import csv
import gzip
import hashlib
import json
import tempfile
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INPUT = ROOT / "data/binding" / "prediction_inputs"
sys.path.insert(0, str(ROOT / "analysis"))
from helixpair.sequence import build_interface_tensor, build_offset_anchor_tensor, geometry_features, reverse_complement


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def check(tensors, spec):
    if tensors.keys() != spec.keys():
        raise ValueError("Tensor keys differ from the frozen model input")
    for key, expected in spec.items():
        arr = tensors[key].numpy()
        canonical = arr.astype(arr.dtype.newbyteorder("<"), copy=False)
        if (list(arr.shape) != expected["shape"] or arr.dtype.name != expected["dtype"]
                or hashlib.sha256(canonical.tobytes()).hexdigest() != expected["sha256"]):
            raise ValueError("Tensor differs from the published input: " + key)


def rebuild(output):
    spec = json.loads((HERE / "cap_tensor_sha256.json").read_text())
    if output.is_file():
        check(torch.load(output, map_location="cpu", weights_only=True), spec)
        print("Verified existing input:", output)
        return
    cohort = rows(INPUT / "cohort.csv.gz")
    layout = rows(HERE / "cap_layout.csv.gz")
    taxonomy = {r["tf"]: r for r in rows(HERE / "cap_taxonomy.csv")}
    arrays = {k: np.empty(v["shape"], dtype=v["dtype"]) for k, v in spec.items()}
    if len(cohort) != len(arrays["labels"]):
        raise ValueError("Unexpected number of cohort rows")
    for i, (row, loc) in enumerate(zip(cohort, layout, strict=True)):
        raw = loc["raw40"]
        if (row["row_id"] != loc["row_id"] or len(raw) != 40 or set(raw) - set("ACGTN")
                or min(raw, reverse_complement(raw)) != row["canonical40"]):
            raise ValueError(f"Sequence, orientation or row ID differs at row {i+1}")
        sequence = "N" * 28 + raw + "N" * 28
        coords = []
        for side in ("left", "right"):
            start, end = (int(loc[f"physical_{side}_{k}"]) for k in ("start", "end"))
            if not 28 <= start < end <= 68:
                raise ValueError(f"Site outside insert at row {i+1}")
            coords.extend((start, end))
            arrays[side + "_anchor_offsets"][i] = build_offset_anchor_tensor(sequence, start, end)
            gene = taxonomy[loc[f"physical_{side}_tf"]]
            for key in ("family_id", "subfamily_id", "paralog_id", "tf_id"):
                arrays[side + "_" + key][i] = int(gene[key])
        arrays["labels"][i] = int(row["label"])
        arrays["interface_tensor"][i] = build_interface_tensor(sequence, *coords, mask_exclusive_anchor_core=False)
        arrays["geometry_features"][i] = geometry_features(
            float(loc["center_distance"]), float(loc["edge_gap"]), float(loc["overlap_len"]), loc["orientation"])
    tensors = {k: torch.from_numpy(v) for k, v in arrays.items()}
    check(tensors, spec)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with tmp_path.open("wb") as dest:
            torch.save(tensors, dest)
        check(torch.load(tmp_path, map_location="cpu", weights_only=True), spec)
        tmp_path.replace(output)
    finally:
        tmp_path.unlink(missing_ok=True)
    print(f"Rebuilt {len(cohort):,} rows and verified all {len(spec)} tensor hashes:", output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=INPUT / "paired.pt")
    rebuild(cli.parse_args().output)
