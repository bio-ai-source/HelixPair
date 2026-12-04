"""Reproduce analytical and attribution summary statistics from Supplementary Data 1.

Usage: python analysis/reproduce_theory_summaries.py [path/to/workbook.xlsx]
Requires Python 3.8+ and openpyxl. All inputs are tabulated observations at the
precision supplied in the workbook. The 23 pair-specific variance ratios use
the original within-pair interaction variance as denominator. The regression
of reference displacement includes an intercept and both initial site logits.
Top lists within a pair have equal size, and each TF pair has equal weight.
Held-out single-factor label loss and divergence refer to the same checkpoints.
The two Coop-seq MSE columns use the same edits and geometry-background weights
within each panel. These calculations do not require model fitting or raw reads.
"""

import argparse
from math import sqrt
from pathlib import Path
from statistics import mean, median

from openpyxl import load_workbook


def records(workbook, name):
    rows = iter(workbook[name].values)
    headers = next(rows)
    return [dict(zip(headers, row)) for row in rows if row and row[0] is not None]


def projection_summary(workbook):
    rows = [r for r in records(workbook, "Per-pair reference shifts")
            if r["Record type"] == "TF pair"]
    pairs = {r["TF pair or summary"]: r for r in rows}
    if len(pairs) != len(rows) or len(pairs) != 23:
        raise ValueError("Expected 23 distinct held-out TF pairs.")
    total, remaining = {}, {}
    for pair, row in pairs.items():
        total[pair] = row["Variance ratio"]
        remaining[pair] = total[pair] * (1 - row["Regression R²"])
    print("Within-pair reference displacement (median, minimum, maximum)")
    for name, values in [("Total variance ratio V", list(total.values())),
                         ("Remaining ratio V(1-R²)", list(remaining.values())),
                         ("Remaining RMS / original interaction SD",
                          [sqrt(value) for value in remaining.values()])]:
        print(f"  {name}: {median(values):.4f}, {min(values):.4f}, {max(values):.4f}")
    for pair in ["CLOCK–RUNX2", "ERG–TEAD4"]:
        print(f"  {pair}: V = {total[pair]:.2f}, remaining ratio = {remaining[pair]:.4f}")

    retention = mean(r["Top 5% retention"] for r in rows)
    print(f"Mean top-list retention across 23 held-out pairs: {retention:.5f}")
    print(f"Consensus-list omission lower bound (1 − retention)/2: {(1-retention)/2:.5f}")
    label = "Reference network versus tolerance-trained component (tolerance 0.01)"
    for row in records(workbook, "Reference exchanges"):
        if row["References compared"] == label:
            retention = row["Top 5% retention mean"]
            n = row["DNAs per TF and class"]
            print(f"  At {n:,} DNAs per TF and class, tabulated mean = {retention:.2f},"
                  f" lower bound = {(1-retention)/2:.2f}")


def gate_summary(workbook):
    print("Held-out single-factor label loss D, divergence C, alignment L = C − D (nats)")
    for row in records(workbook, "Scaling and tolerance"):
        if row["DNAs per TF and class"] == 2048 and row["Tolerance (nats)"] in (0, 0.01):
            delta = row["Single-factor ΔBCE"]
            curvature = row["Divergence"]
            alignment = curvature - delta
            print(f"  Tolerance {row['Tolerance (nats)']}: D = {delta:.4f}, "
                  f"C = {curvature:.4f}, L = {alignment:.4f}, L/C = {alignment/curvature:.1%}")


def coop_summary(workbook):
    rows = records(workbook, "Edit error")
    panels = {}
    for row in rows:
        panels.setdefault(row["Panel"], {})[row["Reference"]] = row
    print("Coop-seq, sequence-predicted minus measured reference (squared log units)")
    for panel, references in panels.items():
        predicted = references["Sequence-predicted"]
        measured = references["Measured matched"]
        if predicted["All edits"] != measured["All edits"]:
            raise ValueError(f"Edit counts differ for the two references in {panel}.")
        delta_q = predicted["Reference-edit MSE"] - measured["Reference-edit MSE"]
        delta_r = predicted["Interaction MSE"] - measured["Interaction MSE"]
        twice_cross = delta_q - delta_r
        print(f"  {panel}: reference MSE change = {delta_q:.3f}, "
              f"interaction MSE change = {delta_r:.3f}, "
              f"twice the error cross-moment change = {twice_cross:.3f}, "
              f"error cross-moment change = {twice_cross/2:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    default = Path(__file__).resolve().parents[1] / "Supplementary_Data_1.xlsx"
    parser.add_argument("workbook", nargs="?", type=Path, default=default)
    args = parser.parse_args()
    book = load_workbook(args.workbook, read_only=True, data_only=True)
    try:
        projection_summary(book)
        gate_summary(book)
        coop_summary(book)
    finally:
        book.close()
