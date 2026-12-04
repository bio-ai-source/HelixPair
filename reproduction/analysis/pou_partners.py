"""Reproduce Supplementary Note 24 from archived donor forecasts and four-state counts."""
from pathlib import Path

import numpy as np
import pandas as pd

from sox_tests import BOOT, SEED


ROOT = Path(__file__).resolve().parents[1]
OCCUPANCY = ROOT / "data/occupancy"
PARTNERS = ("Sox2Oct6", "Sox2Brn2", "Sox2Brn4")
LAST_REPEAT = {**dict.fromkeys(PARTNERS, 5), "Sox2Oct4": 5, "Sox17Oct4": 2, "Sox17E57KOct4": 2}
EDGE = ["bg", "source", "target"]


def frozen_edges():
    columns = ["lineage", "pair", *EDGE, "donor_total", "donor_residual"]
    original = pd.read_csv(OCCUPANCY / "transfer_edges.csv.gz", usecols=columns)
    saved = original.loc[original.lineage.eq("Sox2")]
    folds = pd.read_csv(OCCUPANCY / "transfer_folds.csv").query("lineage == 'Sox2'")
    assert len(folds) == folds.bg.nunique() == 20
    assert set(folds.donors) == {"Sox15Oct4|Sox18Oct4|Sox5Oct4"}
    assert (folds[["shared_inserts", "shared_calibration_test_inserts", "shared_lineages"]] == 0).all().all()
    assert saved.pair.nunique() == 3 and not saved.duplicated(["pair", *EDGE]).any()
    edges = saved.drop(columns=["lineage", "pair"]).drop_duplicates().sort_values(EDGE).reset_index(drop=True)
    assert len(saved) == 3 * len(edges) and len(edges) == 943 and not edges.duplicated(EDGE).any()
    assert set(folds.bg) == set(edges.bg)
    return edges


def change(values, edges):
    return values.loc[edges.target].to_numpy() - values.loc[edges.source].to_numpy()


def passes_floor(states, edges):
    qualifies = states.min(axis=1).ge(50)
    return qualifies.loc[edges.source].to_numpy() & qualifies.loc[edges.target].to_numpy()


def interaction(states, edges):
    logs = np.log(states + 0.5)
    return change(logs.D + logs.U - logs.S - logs.P, edges)


def observations():
    counts = pd.read_csv(OCCUPANCY / "inputs/gse85122_additional_counts.csv.gz")
    design = pd.read_csv(OCCUPANCY / "inputs/sox_design.csv")["insert"]
    expected = {(pair, rep) for pair, last in LAST_REPEAT.items() for rep in range(1, last + 1)}
    assert set(zip(counts.pair, counts.rep)) == expected and not counts.duplicated(["pair", "rep", "insert"]).any()
    assert (counts.groupby(["pair", "rep"]).size() == len(design)).all() and set(counts["insert"]) == set(design)
    states = ["U", "S", "P", "D"]
    assert all(pd.api.types.is_integer_dtype(counts[s]) for s in states) and counts[states].ge(0).all().all()
    counts = counts.set_index(["pair", "rep", "insert"]).sort_index()
    edges = frozen_edges()
    oct4 = counts.loc[("Sox2Oct4", 1), states]
    oct4_forecast, oct4_ok = interaction(oct4, edges), passes_floor(oct4, edges)
    blocks = []
    for pair, last in LAST_REPEAT.items():
        anchor = counts.loc[(pair, 1), ["U", "S", "P"]]
        logs = np.log(anchor + 0.5)
        anchor_only = -change(logs.S + logs.P - 2 * logs.U, edges)
        forecasts = edges.assign(pair=pair, target_monomers=anchor_only,
                                 anchored=edges.donor_total + anchor_only,
                                 measured_oct4=oct4_forecast, oct4_eligible=oct4_ok)
        input_ok = passes_floor(anchor, edges)
        for rep in range(2, last + 1):
            outcome = counts.loc[(pair, rep), states]
            block = forecasts.assign(rep=rep, observed=interaction(outcome, edges))
            blocks.append(block.loc[input_ok & passes_floor(outcome, edges)])
    return pd.concat(blocks, ignore_index=True)


def summarize(rows, conditions, repeats, metric, comparator):
    selected = rows.loc[rows.pair.isin(conditions) & rows.rep.isin(repeats)].copy()
    if comparator == "measured_oct4":
        selected = selected.loc[selected.oct4_eligible].copy()
    assert set(zip(selected.pair, selected.rep)) == {(pair, rep) for pair in conditions for rep in repeats}
    for name in ["anchored", comparator]:
        pred, obs = selected[name], selected.observed
        if metric == "direction":
            near_zero = (pred.abs() < 1e-12) | (obs.abs() < 1e-12)
            selected[name] = np.where(near_zero, 0.5, (pred * obs > 0).astype(float))
        else:
            selected[name] = (pred - obs).abs()
    # Positive benefit means a higher direction score or a lower absolute error.
    sign = 1 if metric == "direction" else -1
    selected["benefit"] = sign * (selected.anchored - selected[comparator])
    cells = selected.groupby(["pair", "rep", "bg"])[["anchored", comparator, "benefit"]].mean()
    point = cells.groupby(level=["pair", "rep"]).mean().groupby(level="pair").mean().mean()
    backgrounds = pd.Index(sorted(selected.bg.unique()))
    size = len(backgrounds)
    weights = np.random.default_rng(SEED).multinomial(size, np.full(size, 1 / size), size=BOOT)
    partner_draws = []
    for pair in conditions:
        rep_draws = []
        for rep in repeats:
            by_bg = cells.loc[(pair, rep), "benefit"]
            w = weights[:, backgrounds.get_indexer(by_bg.index)]
            den = w.sum(axis=1)
            rep_draws.append(np.divide(w @ by_bg.to_numpy(), den, where=den > 0, out=np.full(BOOT, np.nan)))
        partner_draws.append(np.mean(rep_draws, axis=0))
    draws = np.mean(partner_draws, axis=0)
    valid = draws[np.isfinite(draws)]
    low, high = np.quantile(valid, [0.025, 0.975])
    return dict(conditions="|".join(conditions), repetitions="|".join(map(str, repeats)), metric=metric,
                comparator=comparator, observations=len(selected), distinct_edits=len(selected[EDGE].drop_duplicates()),
                geometries=size, scored_reactions=len(conditions) * len(repeats), anchored=point.anchored,
                baseline=point[comparator], benefit=point.benefit, lower=low, upper=high, bootstrap_draws=len(valid))


def main():
    rows = observations()
    summaries = []
    for cohort in [(p,) for p in PARTNERS] + [PARTNERS, tuple(LAST_REPEAT)]:
        summaries.append(summarize(rows, cohort, (2,), "mae", "target_monomers"))
    for metric in ("direction", "mae"):
        summaries.append(summarize(rows, PARTNERS, (2, 3, 4, 5), metric, "donor_residual"))
    summaries.append(summarize(rows, PARTNERS, (2, 3, 4, 5), "direction", "measured_oct4"))
    summaries.append(summarize(rows, PARTNERS, (2, 3, 4, 5), "mae", "target_monomers"))
    output = ROOT / "Source_Data_Supplementary_Table_52.csv"
    pd.DataFrame(summaries).to_csv(output, index=False)
    print(f"Reproduced {len(summaries)} comparisons for Supplementary Note 24 and Table 52.")


if __name__ == "__main__":
    main()
