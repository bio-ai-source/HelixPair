"""Compare atlas-only rankings at every matched budget in the external CAP-SELEX subset."""
import csv
from itertools import accumulate
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"


def read_pairs(path):
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    pairs = {row["pair"]: row for row in rows}
    if len(rows) != len(pairs):
        raise ValueError(f"Duplicate ordered pair in {path}")
    return pairs


def main():
    external = read_pairs(DATA / "binding/cross_study_pairs.csv")
    atlas = read_pairs(DATA / "binding/atlas_decisions.csv")
    fits = read_pairs(DATA / "atlas_inputs/fits.csv")
    scores = {}
    for pair, earlier in external.items():
        row = atlas[pair]
        if row["supported_exact"] != "True" or float(earlier["total_jolma"]) < 20:
            raise ValueError(f"Unexpected external validation stratum for {pair}")
        contrast = float(earlier["C_jolma_at_xie"])
        error = float(earlier["se_jolma_at_xie"])
        if (contrast > 1.96 * error) != (earlier["replicated"] == "True"):
            raise ValueError(f"External endpoint does not match original definition for {pair}")
        threshold = float(row["threshold_exact"])
        scores[pair] = {
            "raw_contrast": float(row["C_overall"]),
            "count_support_threshold": threshold,
            "fixed_reference_margin": threshold - float(fits[pair]["x_Delta_centre"]),
            "training_gated_margin": threshold - float(row["training_feasible_max_estimate"]),
            "primary_bank_margin": float(row["examined_margin"]),
        }

    output = DATA / "binding/external_rank_check.csv"
    columns = ["ranking", "slots", "pair_added", "atlas_score", "external_supported",
               "external_same_preference", "cumulative_supported", "cumulative_same_preference"]
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for method in next(iter(scores.values())):
            order = sorted(scores, key=lambda p: (-scores[p][method], p))
            support = [int(external[p]["replicated"] == "True") for p in order]
            same = [int(external[p]["same_preferred"] == "True") for p in order]
            for k, (pair, n_support, n_same) in enumerate(
                    zip(order, accumulate(support), accumulate(same)), start=1):
                writer.writerow(dict(ranking=method, slots=k, pair_added=pair,
                                     atlas_score=scores[pair][method], external_supported=support[k-1],
                                     external_same_preference=same[k-1], cumulative_supported=n_support,
                                     cumulative_same_preference=n_same))


if __name__ == "__main__":
    main()
