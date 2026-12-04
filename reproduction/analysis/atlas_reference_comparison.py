"""Compare a fixed atlas reference with its two training-compatible perturbations."""
from pathlib import Path

import numpy as np
import pandas as pd

from atlas_audit import DUAL, weight_interval


PACKAGE = Path(__file__).resolve().parents[1]
OUT = PACKAGE / "data/binding"


def main():
    fits = pd.read_csv(PACKAGE / "data/atlas_inputs/fits.csv").set_index(
        "pair", verify_integrity=True
    )
    atlas = pd.read_csv(OUT / "atlas_decisions.csv").set_index(
        "pair", verify_integrity=True
    )
    threshold = fits.C_overall - 3.29 * fits.se_overall
    supported = fits.index[threshold > 0]
    calls = atlas.loc[supported]
    if set(supported) != set(atlas.index[atlas.supported_exact.eq(True)]):
        raise ValueError("Count-support decisions disagree between the two atlas tables")

    pairs = fits.loc[supported, ["tf1", "tf2"]].copy()
    pairs["support_threshold"] = threshold.loc[supported]
    estimates = fits.loc[supported, list(DUAL.values())].rename(
        columns={column: tag for tag, column in DUAL.items()}
    )
    if estimates.isna().any().any():
        raise ValueError("A supported pair lacks an estimated reference contrast")
    reaches = estimates.ge(pairs.support_threshold, axis="index")
    for tag in DUAL:
        pairs[f"{tag}_contrast"] = estimates[tag]
    pairs["centre_witness"] = reaches.centre
    pairs["expanded_witness"] = reaches.any(axis=1)
    pairs["added_by_moves"] = pairs.expanded_witness & ~pairs.centre_witness
    pairs["mc_targets_met"] = calls.mc_targets_met.eq(True)
    pairs["both_ends_have_reads"] = calls.both_ends_have_reads.eq(True)

    available = pairs.both_ends_have_reads
    passes_held = calls[["v1_held_both", "v2_held_both"]].rename(
        columns={"v1_held_both": "v1", "v2_held_both": "v2"}
    )
    if passes_held.loc[available].isna().any().any():
        raise ValueError("Missing dual-gate status for an assessable move")
    for tag in ["v1", "v2"]:
        pairs[f"{tag}_held_both_gates"] = passes_held[tag].astype("boolean").where(available)
    # The reference centre is the origin for both relative loss budgets.
    retain = reaches.centre | (reaches[["v1", "v2"]] & passes_held.eq(True)).any(axis=1)
    pairs["held_witness"] = retain.astype("boolean").where(available)
    original = calls.witness_also_passes_held_gates.astype("boolean")
    if not pairs.held_witness.equals(original):
        raise ValueError("Reconstructed held-out witnesses disagree with the atlas audit")

    summary = []

    def record(stratum, measure, count, denominator, **intervals):
        summary.append(dict(stratum=stratum, measure=measure, count=int(count),
                            denominator=int(denominator), fraction=count / denominator,
                            **intervals))

    record("covered", "exact_evaluation", len(fits), len(atlas))
    record("exact_evaluation", "count_supported", len(pairs), len(fits))
    quality = pairs.mc_targets_met
    strata = {"all_supported": pairs, "all_MC_targets": pairs[quality],
              "both_ends_have_reads": pairs[available],
              "all_MC_targets_and_both_ends_have_reads": pairs[quality & available]}
    for stratum, subset in strata.items():
        for measure in ["centre_witness", "expanded_witness", "added_by_moves"]:
            intervals = {}
            if (stratum, measure) == ("all_supported", "added_by_moves"):
                factors = np.unique(subset[["tf1", "tf2"]].to_numpy())
                leave_one = [
                    subset.loc[subset.tf1.ne(tf) & subset.tf2.ne(tf), measure].mean()
                    for tf in factors
                ]
                low, high = weight_interval(subset, ["tf1", "tf2"], measure)
                intervals = dict(n_unique_TFs=len(factors), TF_weighted_low=low,
                                 TF_weighted_high=high, leave_one_TF_low=min(leave_one),
                                 leave_one_TF_high=max(leave_one))
            record(stratum, measure, subset[measure].sum(), len(subset), **intervals)

    for group in ["centre_witness", "expanded_witness", "added_by_moves"]:
        witnesses = pairs[pairs[group]]
        checked = witnesses[witnesses.both_ends_have_reads]
        record(group, "both_ends_have_reads", len(checked), len(witnesses))
        record(group, "missing_one_or_both_ends", len(witnesses) - len(checked), len(witnesses))
        record(group, "held_witness_among_assessable", checked.held_witness.sum(), len(checked))
        record(group, "no_held_witness_among_assessable", (~checked.held_witness).sum(), len(checked))

    pairs.to_csv(OUT / "atlas_reference_comparison_pairs.csv", index_label="pair")
    pd.DataFrame(summary).to_csv(OUT / "atlas_reference_comparison.csv", index=False)


if __name__ == "__main__":
    main()
