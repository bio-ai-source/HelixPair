"""Reference-bank and Coop-seq panels for manuscript Figures 4 and 7."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "data/figure_panels"
FIG = SRC = ROOT / "replotted_figures"
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "mathtext.fontset": "dejavusans", "font.size": 7.6,
                     "axes.labelsize": 7.6, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.4, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7, "xtick.major.width": .7, "ytick.major.width": .7})
BLUE, ORANGE, GREY, PURPLE, DARK = "#176787", "#c76b2a", "#8794a4", "#7655a0", "#333333"
REC = []


def rec(panel, item, quantity, value):
    REC.append(dict(panel=panel, item=item, quantity=quantity, value=float(value)))


def title(ax, letter, text):
    ax.text(-.02, 1.06, letter, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="right")
    ax.text(.01, 1.06, text, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")


def fig_admissible():
    s = json.loads((RUN / "bank_admissible/summary.json").read_text())
    pp = pd.read_csv(RUN / "bank_admissible/per_pair.csv")
    cur = pd.read_csv(RUN / "ensemble_scaling/curve.csv")
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.35), gridspec_kw=dict(wspace=.5, left=.075, right=.99, bottom=.2, top=.86))
    a = ax[0]
    title(a, "a", "Tolerance set, biophysical class")
    z = sorted(float(k) for k in s["admissible"])
    v = [s["admissible"][str(k)]["rms_centred_mean"] for k in z]
    a.plot(z, v, "-o", color=ORANGE, ms=3.6, lw=1.2, label="Feasible references")
    a.axhline(s["seed_rms_centred_mean"], color=GREY, lw=1, ls="--", label="Two fits (seeds)")
    a.axvline(.031, color=DARK, lw=.7, ls=":")
    a.text(.0275, .05, "other\nconstruct", fontsize=5.8, ha="right", va="bottom")
    for k, x in zip(z, v):
        rec("4a", f"zeta {k}", "exhibited change of the pair reference, centred RMS, mean of 23 pairs (logits)", x)
    rec("4a", "two fits", "centred RMS between seeds (logits)", s["seed_rms_centred_mean"])
    a.set_xscale("log"); a.set_xlim(.0008, .04); a.set_ylim(0, .9)
    a.set_xlabel(r"Single-factor log-loss tolerance $\zeta$ (nats)"); a.set_ylabel("Change of pair reference\n(centred RMS, logits)")
    a.legend(frameon=False, loc="upper left")
    b = ax[1]
    title(b, "b", "Each held-out TF pair")
    seed = pp[["seed17_rms_centred", "seed23_rms_centred"]].max(1)
    b.scatter(seed, pp["admissible_rms_centred_z0.01"], s=14, color=ORANGE, zorder=3)
    b.plot([0, 1.15], [0, 1.15], color=GREY, lw=.8)
    for r, sd in zip(pp.itertuples(), seed):
        rec("4b", r.pair, "larger centred RMS between two fits (logits)", sd)
        rec("4b", r.pair, "exhibited change at zeta 0.01 (logits)", getattr(r, "_" + str(list(pp.columns).index("admissible_rms_centred_z0.01") + 1)))
    b.set_xlim(0, 1.15); b.set_ylim(0, 1.15)
    b.set_xlabel("Between two fits (logits)"); b.set_ylabel(r"Feasible shift, $\zeta=0.01$ (logits)")
    c = ax[2]
    title(c, "c", "Ensembles versus reference")
    for tag, ls, lab in (("2048", "-", "2,048"), ("16384", "--", "16,384")):
        g = cur[cur.pair_data.astype(str).eq(tag)].groupby("k")[["halves", "reference"]].mean()
        c.plot(g.index, g.halves, ls, marker="o", color=GREY, ms=3.2, lw=1.2, label=f"Two ensembles, {lab}")
        c.plot(g.index, g.reference, ls, marker="s", color=BLUE, ms=3.2, lw=1.2, label=f"Exchange of reference, {lab}")
        for k, r in g.iterrows():
            rec("4c", f"k={k}, {lab} pair DNAs", "top-5% retained, two disjoint ensembles", r.halves)
            rec("4c", f"k={k}, {lab} pair DNAs", "top-5% retained, exchange of reference", r.reference)
    c.set_xticks([1, 2, 3, 6, 9]); c.set_ylim(.1, .85)
    c.set_xlabel("Models per ensemble"); c.set_ylabel("Top-5% retention")
    c.legend(frameon=False, loc="lower right", fontsize=5.6)
    fig.savefig(FIG / "fig4_admissible.pdf"); fig.savefig(SRC / "fig4_admissible.png", dpi=160); plt.close(fig)


def fig_coop():
    r = pd.read_csv(RUN / "coop/results.csv")
    r = r[r.direction_accuracy.notna()]
    order = [("core", "Core-only", "Core-only"), ("bio_import", "Imported, biophysical", "Imported, biophysical"),
             ("probound_import", "Imported, ProBound", "Imported, ProBound"),
             ("predicted", "Construct, predicted", "Construct-matched, pred."),
             ("measured", "Construct, measured", "Construct-matched, meas.")]
    fig, ax = plt.subplots(figsize=(3.7, 1.9), gridspec_kw=dict(left=.38, right=.97, bottom=.22, top=.86))
    title(ax, "h", "Imported references stay at chance")
    for k, (panel, colour) in enumerate((("five_condition", BLUE), ("Sox2_mutant_Oct4", ORANGE))):
        g = r[r.panel.eq(panel)].set_index("reference")
        vals = [g.loc[key, "direction_accuracy"] for key, _, _ in order]
        ax.barh(np.arange(len(order)) + (k - .5) * .38, vals, .36, color=colour, label="Five conditions" if k == 0 else "Sox2 E46L/K57E")
        for (key, rec_lab, _), v in zip(order, vals):
            rec("7h", f"{panel} {rec_lab}", "direction accuracy", v)
    ax.axvline(.5, color=DARK, lw=.7, ls=":")
    ax.set_yticks(range(len(order)), [plab for _, _, plab in order]); ax.invert_yaxis(); ax.set_xlim(.3, .85); ax.set_xlabel("Direction accuracy of interaction edits")
    ax.legend(frameon=False, loc="upper right", fontsize=5.8)
    fig.savefig(FIG / "fig7h_coop_imported.pdf"); fig.savefig(SRC / "fig7h_coop_imported.png", dpi=160); plt.close(fig)
