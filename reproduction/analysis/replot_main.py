"""Replot main Figs. 2, 3, 4 and 7 from the frozen numeric input tables."""
from pathlib import Path
import logging
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/figure_panels"
FIG = ROOT / "replotted_figures"
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)


plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "mathtext.fontset": "dejavusans",
                     "axes.unicode_minus": True, "font.size": 7.6, "axes.labelsize": 7.6, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 6.6, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.facecolor": "white", "axes.linewidth": .7, "xtick.major.width": .7, "ytick.major.width": .7})
BLUE, ORANGE, GREY, GREEN, PURPLE, RED, DARK = "#176787", "#c76b2a", "#8794a4", "#3a7d44", "#7655a0", "#a33b3b", "#333333"
REC = []
TOL, FRO, UNC = "HelixPair_tolerance_0.01", "HelixPair_frozen", "HelixPair_unconstrained"
CAPG, SAMEG, REF = "generic_capacity_matched", "generic_same_information", "reference_M0"
NOLAT, MASK = "ablation_no_site_latents", "ablation_core_masked"




NET, BIO, PB = "#176787", "#c76b2a", "#7655a0"
LIGHT = {"#176787": "#9cc3d2", "#c76b2a": "#e6bd9c", "#7655a0": "#c4b5d8"}




def rec(panel, item, group, quantity, value):
    REC.append(dict(panel=panel, item=item, group=group, quantity=quantity, value=float(value)))


def save(fig, name):
    fig.savefig(FIG / (name + ".pdf"), bbox_inches="tight", pad_inches=0.04, metadata={"CreationDate": None})
    plt.close(fig)


def title(ax, letter, text, x=0.0, dx=None):
    ax.text(x - (.02 if dx is None else dx), 1.06, letter, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="right")
    ax.text(x + .01, 1.06, text, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")

def _sizes(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks([2048, 4096, 8192, 16384, 32768], ["2", "4", "8", "16", "33"])
    ax.minorticks_off()
    ax.set_xlim(1700, 39500)
    ax.set_xlabel("Single-factor training DNAs\nper TF and class (thousands)")

def figure2():
    ph = pd.read_csv(DATA / "reference_ambiguity_per_model.csv")
    en = pd.read_csv(DATA / "reference_ambiguity_ensemble.csv").set_index("model")
    cu = pd.read_csv(DATA / "reference_ambiguity_by_curvature.csv")
    per = pd.read_csv(DATA / "ambiguity_consequences_per_pair.csv")
    sweep = pd.read_csv(DATA / "tolerance_sweep_summary.csv", dtype={"zeta": str}) if (DATA / "tolerance_sweep_summary.csv").exists() else None
    fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.9))
    fig.subplots_adjust(left=.075, right=.955, bottom=.095, top=.93, wspace=.54, hspace=.62)
    arms = ((TOL, r"$\zeta=0.01$", BLUE, "o"), (UNC, "unconstrained", ORANGE, "s"))

    a = ax[0, 0]
    title(a, "a", "Small likelihood cost, large shift")
    for arm, lab, col, mk in arms:
        g = ph[ph.model == arm]
        a.plot(g.single_factor_divergence_nats, g.rms_change_pair_DNA, mk, color=col, markersize=3.3, alpha=.85, label=f"{lab}, single models")
        a.plot([g.single_factor_divergence_nats.mean()], [en.loc[arm, "rms_change_pair_DNA"]], mk, markersize=7, markerfacecolor="white",
               markeredgecolor=col, markeredgewidth=1.4, label=f"{lab}, 18-model mean")
        for _, r in g.iterrows():
            rec("2a", arm, f"seed {r.seed} fold {r.fold}", "single-factor divergence (nats)", r.single_factor_divergence_nats)
            rec("2a", arm, f"seed {r.seed} fold {r.fold}", "RMS change of the reference on held-out pair DNAs (logits)", r.rms_change_pair_DNA)
        rec("2a", arm, "18-model mean", "mean single-factor divergence (nats)", g.single_factor_divergence_nats.mean())
        rec("2a", arm, "18-model mean", "RMS change of the reference on held-out pair DNAs (logits)", en.loc[arm, "rms_change_pair_DNA"])
    rf = pd.read_csv(DATA / "reference_refits_summary.csv")
    rf = rf[rf.seeds.str.contains("-")]
    kl = rf[(rf.cohort == "held_out_single_factor_DNAs") & (rf.quantity == "divergence_nats")].set_index("seeds").value
    dr = rf[(rf.cohort == "held_out_pair_DNAs") & (rf.quantity == "rms_difference")].set_index("seeds").value
    a.plot(kl, dr[kl.index], "D", color=GREY, markersize=3.6, label="reference refits, pairs of seeds")
    for sp in kl.index:
        rec("2a", "refits of the reference network", f"seeds {sp}", "single-factor divergence between two refits (nats)", kl[sp])
        rec("2a", "refits of the reference network", f"seeds {sp}", "RMS difference between two refits on held-out pair DNAs (logits)", dr[sp])
    sd = en.loc[TOL, "sd_S_star"]
    a.axhline(sd, color="black", lw=.7, ls="--")
    a.text(0.134, sd + .06, r"s.d. of $S^{*}$", fontsize=6.4, ha="right")
    rec("2a", TOL, "18-model mean", "s.d. of S* (logits)", sd)
    a.set_xlim(0, .135)
    a.set_ylim(0, 2.5)
    a.set_xlabel("Single-factor divergence from $M_0$ (nats)")
    a.set_ylabel("RMS change of the reference\non held-out pair DNAs (logits)")
    a.legend(frameon=False, fontsize=5.3, loc="lower right", handletextpad=.1, borderaxespad=.1, labelspacing=.22, markerscale=.8)

    b = ax[0, 1]
    title(b, "b", "Largest at high confidence")
    for arm, lab, col, mk in arms:
        g = cu[cu.model == arm].sort_values("curvature_decile")
        b.plot(g.mean_reference_curvature, g.rms_change_single_factor_DNA, "-" + mk, color=col, markersize=3.2, lw=1.1, label=lab)
        for _, r in g.iterrows():
            rec("2b", arm, f"decile {int(r.curvature_decile)}", "mean curvature p(1-p)", r.mean_reference_curvature)
            rec("2b", arm, f"decile {int(r.curvature_decile)}", "RMS change of the reference (logits)", r.rms_change_single_factor_DNA)
    g = cu[cu.model == TOL].sort_values("curvature_decile")
    x = np.geomspace(g.mean_reference_curvature.min(), g.mean_reference_curvature.max(), 60)
    anchor = g.iloc[-1]
    b.plot(x, anchor.rms_change_single_factor_DNA * np.sqrt(anchor.mean_reference_curvature / x), "--", color=GREY, lw=1, label="fixed-divergence scaling")
    b.set_xscale("log")
    b.set_xlabel(r"Reference curvature $p(1-p)$")
    b.set_ylabel("RMS change on held-out\nsingle-factor DNAs (logits)")
    b.legend(frameon=False, fontsize=6.2, loc="upper right")

    c = ax[0, 2]
    title(c, "c", "Similar accuracy, different references")
    if sweep is not None:
        fin = sweep[sweep.zeta != "inf"].copy()
        fin["z"] = fin.zeta.astype(float)
        xs = np.arange(len(fin))
        xi = len(fin) + .3
        inf = sweep[sweep.zeta == "inf"].iloc[0]
        h1, = c.plot(xs, fin.rms_change_pair_DNA_ensemble, "-o", color=BLUE, markersize=3.6, lw=1.1, label="reference change, pair DNAs")
        h2, = c.plot(xs, fin.rms_change_single_factor_DNA, "-s", color=GREEN, markersize=3.2, lw=1.1, label="reference change, single-factor DNAs")
        c.plot([xi], [inf.rms_change_pair_DNA_ensemble], "o", color=BLUE, markersize=3.6)
        c.plot([xi], [inf.rms_change_single_factor_DNA], "s", color=GREEN, markersize=3.2)
        c2 = c.twinx()
        h3, = c2.plot(xs, fin.heldout_calibrated_BCE, ":^", color=DARK, markersize=3.0, lw=1.0, label="calibrated held-out BCE (right axis)")
        c2.plot([xi], [inf.heldout_calibrated_BCE], "^", color=DARK, markersize=3.0)
        c2.set_ylim(.30, .59)
        c2.set_yticks([.54, .56, .58])
        c2.spines["top"].set_visible(False)
        c2.tick_params(labelsize=6.6)
        c.set_xticks(list(xs) + [xi], [f"{z:g}" for z in fin.z] + ["$\\infty$"], rotation=45)
        for _, r in sweep.iterrows():
            rec("2c", f"zeta={r.zeta}", "18-model mean", "RMS change of the reference on held-out pair DNAs (logits)", r.rms_change_pair_DNA_ensemble)
            rec("2c", f"zeta={r.zeta}", "mean over models", "RMS change of the reference on held-out single-factor DNAs (logits)", r.rms_change_single_factor_DNA)
            rec("2c", f"zeta={r.zeta}", "18-model ensemble", "source-calibrated BCE on the 23 held-out pairs", r.heldout_calibrated_BCE)
        c.set_ylim(0, 2.30)
        c.set_yticks([0, .5, 1, 1.5])
        c.legend(handles=[h3, h1, h2], frameon=False, fontsize=5.3, loc="upper left", bbox_to_anchor=(0, .82), handletextpad=.3, labelspacing=.25, borderaxespad=.1)
    c.set_xlabel("Single-factor tolerance $\\zeta$ (nats)")
    c.set_ylabel("RMS change of the reference (logits)")

    d = ax[1, 0]
    title(d, "d", "Top interaction rankings reshuffle")
    nf = pd.read_csv(DATA / "ambiguity_noise_floor_per_pair.csv")
    half = nf[nf.comparison == "checkpoints"].set_index("pair").top5_overlap
    o = per.sort_values("top5_overlap").reset_index(drop=True)
    d.plot(o.var_share_within, o.pair.map(half), "o", color=GREY, markerfacecolor="white", markersize=3.8, markeredgewidth=.9,
           label="same reference, two halves of the models")
    d.plot(o.var_share_within, o.top5_overlap, "o", color=BLUE, markersize=4, alpha=.85, label="same predictions, two references")
    for _, r in per.iterrows():
        rec("2d", r.pair, "per TF pair", "within-pair variance share of the reference change", r.var_share_within)
        rec("2d", r.pair, "per TF pair", "fraction of top-5% DNAs retained under a change of reference", r.top5_overlap)
        rec("2d", r.pair, "per TF pair", "fraction of top-5% DNAs shared by two halves of the checkpoints at a fixed reference", half[r.pair])
    d.set_xlim(.2, .85)
    d.set_ylim(0, 1.02)
    d.set_xlabel("Reference-shift variance /\ninteraction variance")
    d.set_ylabel("Top 5% of DNAs retained")
    d.legend(frameon=False, fontsize=6.0, loc="lower left", handletextpad=.1)

    e = ax[1, 1]
    title(e, "e", "Apparent antagonism can vanish")
    e.plot(per.enrichment_S_star, per.enrichment_S_internal, "o", color=BLUE, markersize=4, alpha=.85)
    for _, r in per.iterrows():
        rec("2e", r.pair, "per TF pair", "interaction enrichment under M0 (logits)", r.enrichment_S_star)
        rec("2e", r.pair, "per TF pair", "interaction enrichment under the model's own reference (logits)", r.enrichment_S_internal)
    for name, tx, ty, ha in (("CLOCK::RUNX2", -1.42, -.62, "left"), ("ERG::HOXC11", -1.42, .5, "left"), ("ERG::TEAD4", 1.62, 1.0, "right"), ("GATA4::TEAD4", .35, -.45, "left")):
        r = per[per.pair == name].iloc[0]
        e.annotate(name.replace("::", "–"), (r.enrichment_S_star, r.enrichment_S_internal), xytext=(tx, ty), fontsize=5.8, ha=ha, va="center",
                   arrowprops=dict(arrowstyle="-", color=GREY, lw=.5, shrinkA=1, shrinkB=2))
    lim = (-1.5, 1.7)
    e.plot(lim, lim, color=GREY, lw=.9)
    e.axhline(0, color=GREY, lw=.6, ls=":")
    e.axvline(0, color=GREY, lw=.6, ls=":")
    e.set_xlim(*lim)
    e.set_ylim(*lim)
    e.set_xlabel("Interaction enrichment, reference $M_0$\n(selected $-$ input, logits)")
    e.set_ylabel("Interaction enrichment, reference $m$\n(selected $-$ input, logits)")

    f = ax[1, 2]
    title(f, "f", "Geometry profiles hold for most pairs")
    f.plot(per.var_share_within, per.geometry_profile_pearson, "o", color=PURPLE, markersize=4, alpha=.85)
    for _, r in per.iterrows():
        rec("2f", r.pair, "per TF pair", "correlation of spacing/orientation profiles under the two references", r.geometry_profile_pearson)
    f.set_xlim(.2, .85)
    f.set_ylim(0, 1.02)
    f.set_xlabel("Reference-shift variance /\ninteraction variance")
    f.set_ylabel("Correlation of spacing-orientation\nprofiles (two references)")
    save(fig, "Fig2")

def figure3():
    summ = pd.read_csv(DATA / "scale_reference_summary.csv")
    cls = pd.read_csv(DATA / "scale_model_class_differences.csv")
    sec = pd.read_csv(DATA / "scale_second_experiment_per_tf.csv")
    cons = pd.read_csv(DATA / "scale_consequences_at_size.csv")
    tol0 = pd.read_csv(DATA / "tolerance_sweep_summary.csv", dtype={"zeta": str})
    tol4 = pd.read_csv(DATA / "scale_tolerance_summary.csv", dtype={"zeta": str}).assign(zeta=lambda d: d.zeta.replace({"0.0": "0"}))
    panel = pd.read_csv(DATA / "panel_per_pair.csv")
    fig = plt.figure(figsize=(7.2, 4.95))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.72, left=0.085, right=0.985, bottom=0.115, top=0.93)
    gs_top = gs[0].subgridspec(1, 3, wspace=0.52)
    gs_bot = gs[1].subgridspec(1, 2, wspace=0.34, width_ratios=[1.0, 1.08])
    b = fig.add_subplot(gs_top[0, 0])
    title(b, "a", "Reference shifts persist with depth")
    for c, colour, label in (("network", NET, "Two fits, network"), ("biophysical", BIO, "Two fits, biophysical")):
        s = summ[summ.model_class.eq(c)].sort_values("tier")
        b.plot(s.training_DNAs_per_TF_and_class, s.seed_rms_pair_DNA, "-o", color=colour, markersize=3.6, lw=1.2, label=label)
        for r in s.itertuples():
            rec("3a", label, f"{r.training_DNAs_per_TF_and_class} DNAs", "RMS difference between two seeds on held-out pair DNAs (logits)", r.seed_rms_pair_DNA)
    for (ca, cb_), colour, marker, label in ((("network", "biophysical"), "#444444", "s", "Network vs biophysical"), (("network", "probound"), PB, "^", "Network vs ProBound")):
        s = cls[cls.class_a.eq(ca) & cls.class_b.eq(cb_)].sort_values("tier")
        b.plot(s.training_DNAs_per_TF_and_class, s.rms_pair_DNA, "--" if marker == "^" else "-", marker=marker, color=colour, markersize=3.4, lw=1.1, label=label)
        for r in s.itertuples():
            rec("3a", label, f"{r.training_DNAs_per_TF_and_class} DNAs", "RMS difference between model classes on held-out pair DNAs (logits)", r.rms_pair_DNA)
    sd0 = float(tol0[tol0.zeta.eq("0.01")].sd_S_star.iloc[0])
    b.axhline(sd0, color="black", lw=.7, ls=":")
    b.text(36000, sd0 + .04, "s.d. of $S^*$", ha="right", va="bottom", fontsize=6.2)
    rec("3a", "s.d. of the interaction", "2048 DNAs", "s.d. of S* (logits)", sd0)
    _sizes(b)
    b.set_ylim(0, 3.75)
    b.set_ylabel("RMS difference of the\nreference (logits)")
    b.legend(frameon=False, loc="upper right", fontsize=5.9, handlelength=1.7, borderaxespad=0.0, labelspacing=.25, ncol=1)

    # ------------------------------------------------------------------ c: second experiment
    c = fig.add_subplot(gs_top[0, 1])
    title(c, "b", "References of two experiments")
    drawn = False
    for cname, tier, colour, face, label in (("biophysical", 4, BIO, BIO, "Biophysical, 33k"), ("network", 0, NET, "white", "Network, 2k")):
        g = sec[sec.model_class.eq(cname) & sec.tier.eq(tier) & sec.evaluation_DNAs.eq("first") & sec.second_experiment_available]
        if g.empty:
            continue
        loss = g.BCE_reference_second - g.BCE_reference_first
        c.scatter(loss, g.rms_between_experiments, s=17, facecolor=face, edgecolor=colour, lw=.9, label=label, zorder=3)
        c.scatter(np.full(len(g), .33 if not drawn else .47), g.seed_rms_first, s=9, marker="_", color=colour, lw=.9, zorder=2)
        drawn = True
        for r, l in zip(g.itertuples(), loss):
            rec("3b", r.TF, label, "loss of held-out likelihood with the reference of the other experiment (nats)", l)
            rec("3b", r.TF, label, "RMS difference between the references of the two experiments (logits)", r.rms_between_experiments)
            rec("3b", r.TF, label, "RMS difference between two seeds (logits)", r.seed_rms_first)
    c.axvline(.01, color="black", lw=.7, ls=":")
    c.text(.0108, .04, r"$\zeta=0.01$", fontsize=6.2, ha="left", va="bottom")
    c.text(.39, 1.42, "two\nseeds", fontsize=5.8, ha="center", va="bottom", color="#555555")
    c.set_xscale("log")
    c.set_xlim(.0012, .6)
    c.set_ylim(0, None)
    c.set_xlabel("Loss of single-factor likelihood with the\nother experiment's reference (nats)")
    c.set_ylabel("RMS difference between\nexperiments (logits)")
    c.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=1, loc="upper left", bbox_to_anchor=(.03, 1.0), fontsize=6.1, handletextpad=.2, borderaxespad=0.0, borderpad=.15)

    # ------------------------------------------------------------------ d: tolerance training at two sizes
    d = fig.add_subplot(gs_top[0, 2])
    title(d, "c", "Tolerance-trained shift persists")
    zs = ["0", "0.0025", "0.01", "inf"]
    xs = np.arange(len(zs))
    for k, (frame, colour, label) in enumerate(((tol0, LIGHT[NET], "2,048 DNAs"), (tol4, NET, "32,768 DNAs"))):
        vals = [float(frame[frame.zeta.eq(z)].rms_change_pair_DNA_ensemble.iloc[0]) for z in zs]
        d.bar(xs + (k - .5) * .38, vals, width=.36, color=colour, label=label)
        for z, v in zip(zs, vals):
            rec("3c", f"tolerance {z}", label, "RMS change of the reference, mean of 18 models (logits)", v)
            d.text(xs[zs.index(z)] + (k - .5) * .46, v + .02, f"{v:.2f}", ha="center", va="bottom", fontsize=5.2)
    d.set_xticks(xs, ["0", "0.0025", "0.01", r"$\infty$"])
    d.set_xlabel(r"Tolerance $\zeta$ (nats)")
    d.set_ylabel("Change of reference under\ntolerance training (logits)")
    d.set_ylim(0, max(float(tol0.rms_change_pair_DNA_ensemble.max()), float(tol4.rms_change_pair_DNA_ensemble.max())) * 1.22)
    d.legend(frameon=False, loc="upper left", fontsize=6.2, handlelength=1.1, borderaxespad=0.0)

    # ------------------------------------------------------------------ e: consequences for the strongest interactions
    e = fig.add_subplot(gs_bot[0, 0])
    title(e, "d", "Top-5% interaction retention", x=-.22, dx=.025)
    rows = [("refit", "reference network, two seeds", "Refit"), ("tolerance", "reference network versus tolerance-trained component (tolerance 0.01)", r"Tolerance, $\zeta=0.01$"),
            ("experiment", "biophysical model, first versus second experiment", "Second experiment"),
            ("model class", "reference network versus biophysical model", "Biophysical model"), ("model class", "reference network versus published ProBound", "Published ProBound")]
    for i, (source, comp, label) in enumerate(rows):
        for k, (n, colour) in enumerate(((2048, LIGHT[NET]), (32768, NET))):
            g = cons[cons.source.eq(source) & cons.comparison.eq(comp) & cons.training_DNAs_per_TF_and_class.eq(n)]
            if g.empty:
                continue
            r = g.iloc[0]
            y = i + (k - .5) * .38
            e.barh(y, r.top5_overlap_mean, height=.36, color=colour)
            e.plot([r.top5_overlap_min, r.top5_overlap_max], [y, y], color="black", lw=.7)
            rec("3d", label, f"{n} DNAs", "share of the top 5% of DNAs retained (mean over TF pairs)", r.top5_overlap_mean)
            rec("3d", label, f"{n} DNAs", "share retained, lowest pair", r.top5_overlap_min)
            rec("3d", label, f"{n} DNAs", "share retained, highest pair", r.top5_overlap_max)
    e.set_yticks(range(len(rows)), [r[2] for r in rows])
    e.set_ylim(len(rows) - .45, -.55)
    e.set_xlim(0, 1)
    e.set_xlabel("Share of the top 5% of DNAs retained\nwhen the reference is exchanged")
    e.tick_params(axis="y", length=0)
    pos = e.get_position()
    e.set_position([pos.x0 + .065, pos.y0, pos.width - .065, pos.height])
    e.bar([0], [0], color=LIGHT[NET], label="2,048")
    e.bar([0], [0], color=NET, label="32,768")
    e.legend(frameon=False, loc="lower right", fontsize=6.0, handlelength=1.0, borderaxespad=0.0, handletextpad=.4)

    # ------------------------------------------------------------------ f: wide panel
    f = fig.add_subplot(gs_bot[0, 1])
    title(f, "e", f"Extended panel ({len(panel)} pairs, {len(set(panel.tf_a) | set(panel.tf_b))} TFs)")
    for col, colour, ls, label in (("seeds_rms_centred", "#8794a4", "-", "Two fits"), ("experiments_rms_centred", BIO, "-", "Experiments"), ("model_rms_centred", PB, "--", "Model classes")):
        if col not in panel:
            continue
        v = np.sort(panel[col].dropna().to_numpy())
        f.plot(v, (np.arange(len(v)) + 1) / len(v), color=colour, lw=1.3, ls=ls, label=label)
        for q in (.1, .25, .5, .75, .9):
            rec("3e", label, f"quantile {q}", "RMS difference of the pair reference, centred within pair (logits)", float(np.quantile(v, q)))
    f.set_xlim(0, float(np.nanquantile(panel[[c for c in ("experiments_rms_centred", "model_rms_centred") if c in panel]].to_numpy(), .99)) * 1.02)
    f.set_ylim(0, 1)
    f.set_xlabel("RMS difference of the pair reference,\ncentred within pair (logits)")
    f.set_ylabel("Cumulative share of TF pairs")
    f.legend(frameon=False, loc="lower right", fontsize=6.1, handlelength=1.4, borderaxespad=0.0, handletextpad=.4)
    save(fig, "Fig3")

def coop_schematic(a):
    """Fig. 6a: Coop-seq constructs, the four occupancy states and the two references (schematic, no data)."""
    from matplotlib.patches import Rectangle, Ellipse, FancyBboxPatch
    a.set_xlim(0, 72)
    a.set_ylim(0, 12.4)
    a.axis("off")
    a.text(-.6, 12.4, "a", fontsize=9.5, fontweight="bold", va="top", ha="right")
    a.text(.2, 12.3, "Coop-seq measures a single-factor reference for every construct", fontsize=8, fontweight="bold", va="top")
    # construct
    y = 6.6
    for x0, w, col, lab in ((1.0, 3.2, "#d9dde3", ""), (4.2, 5.2, BLUE, "Sox core"), (9.4, 3.6, "white", "spacer"), (13.0, 5.8, ORANGE, "Oct core"),
                             (18.8, 3.2, "#d9dde3", "")):
        a.add_patch(Rectangle((x0, y), w, 1.6, fc=col, ec=DARK, lw=.6))
        if lab:
            a.text(x0 + w / 2, y + .8, lab, ha="center", va="center", fontsize=6.2, color="white" if col != "white" else DARK)
    a.text(11.5, 5.5, "324 constructs: spacer of $-1$ to 6 bp,\nfour orientations; single-base edits\ninside a core or in the spacer", ha="center", va="top", fontsize=6.1,
           linespacing=1.25)
    # four occupancy states
    labels = (("unbound", "$p_U$", ()), ("Sox bound", "$p_S$", ("S",)), ("POU bound", "$p_P$", ("P",)), ("both bound", "$p_D$", ("S", "P")))
    for i, (name, sym, bound) in enumerate(labels):
        x0 = 25.6 + i * 6.3
        a.plot([x0, x0 + 4.6], [y + .2, y + .2], color=DARK, lw=1.6, solid_capstyle="round")
        if "S" in bound:
            a.add_patch(Ellipse((x0 + 1.4, y + 1.15), 1.9, 1.9, fc=BLUE, ec="white", lw=.5))
        if "P" in bound:
            a.add_patch(Ellipse((x0 + 3.2, y + 1.15), 1.9, 1.9, fc=ORANGE, ec="white", lw=.5))
        a.text(x0 + 2.3, y - .9, name, ha="center", va="top", fontsize=6.0)
        a.text(x0 + 2.3, y - 2.9, sym, ha="center", va="top", fontsize=7.2)
    a.text(37.4, 9.9, "four fractions measured for each construct", ha="center", va="center", fontsize=6.1, color="#444444")
    # definitions
    a.add_patch(FancyBboxPatch((51.4, .3), 20.3, 10.4, boxstyle="round,pad=0,rounding_size=.4", fc="#f2f4f7", ec=GREY, lw=.6))
    rows = (("total", "$z=\\log(p_D/p_U)$", DARK), ("matched reference", "$M_4=\\log(p_S/p_U)+\\log(p_P/p_U)$", BLUE),
            ("core-only reference", "per-core averages of the two terms of $M_4$", GREY), ("interaction", "$S=z-M$", ORANGE))
    for i, (name, formula, col) in enumerate(rows):
        yy = 9.8 - i * 2.6
        a.text(52.0, yy, name, fontsize=6.1, fontweight="bold", color=col, va="center")
        a.text(52.0, yy - 1.2, formula, fontsize=6.0, va="center")

def figure7():
    coop = pd.read_csv(DATA / "coop_reference_results.csv")
    sw = pd.read_csv(DATA / "coop_direction_switch.csv").set_index("panel")
    thr = pd.read_csv(DATA / "coop_direction_by_threshold.csv")
    st = pd.read_csv(DATA / "coop_direction_by_stratum.csv")
    co = pd.read_csv(DATA / "coop_correlations.csv")
    ed = pd.read_csv(DATA / "coop_edits.csv")
    lv = coop[coop.kind == "level"].set_index(["panel", "reference"])
    ct = coop[(coop.kind == "contrast") & (coop.metric == "MAE")].set_index(["panel", "reference"])
    panels = (("five_condition", "five_condition", "Five conditions\n(3,435 edits)"), ("Sox2_mutant_Oct4", "Sox2_E46L_K57E_Oct4", "Sox2 mutant + Oct4\n(895 edits)"))
    refs = (("core", "Core-only", GREY), ("predicted", "Predicted from sequence", GREEN), ("measured", "Measured, construct-matched", BLUE))
    fig = plt.figure(figsize=(7.2, 6.7))
    outer = fig.add_gridspec(2, 1, left=.075, right=.99, bottom=.073, top=.985, hspace=.13, height_ratios=[.245, 1])
    coop_schematic(fig.add_subplot(outer[0]))
    inner = outer[1].subgridspec(2, 3, wspace=.5, hspace=.62)
    ax = np.array([[fig.add_subplot(inner[i, j]) for j in range(3)] for i in range(2)])

    five = ed[ed.panel == "five_condition"]
    for axx, key, letter, lab, col in ((ax[0, 0], "core", "b", "Core-only reference", GREY), (ax[0, 1], "measured", "c", "Construct-matched reference", BLUE)):
        title(axx, letter, lab)
        axx.plot(five.measured_interaction_edit, five[f"dS_{key}"], ".", color=col, markersize=1.6, alpha=.35, rasterized=True)
        r = co[(co.panel == "five_condition") & (co.quantity == "interaction edit") & (co.reference == key)].iloc[0]
        axx.text(.04, .95, f"$r={r.pearson:.2f}$", transform=axx.transAxes, va="top", fontsize=7.2)
        rec(f"7{letter}", "five-condition panel", key, "Pearson r, attributed versus measured interaction edit", r.pearson)
        rec(f"7{letter}", "five-condition panel", key, "edits plotted", len(five))
        axx.plot([-4, 4], [-4, 4], color=DARK, lw=.6, ls=":")
        axx.axhline(0, color=GREY, lw=.5)
        axx.axvline(0, color=GREY, lw=.5)
        axx.set_xlim(-3.2, 3.2)
        axx.set_ylim(-4.2, 4.2)
        axx.set_xlabel("Measured interaction edit $\\Delta S$")
        axx.set_ylabel("Attributed interaction edit $\\Delta\\widehat{S}$")

    c = ax[0, 2]
    title(c, "d", "Interaction-edit error")
    w = .25
    for j, (key, lab, col) in enumerate(refs):
        vals = [lv.loc[(p, key), "interaction_edit_MAE"] for p, _, _ in panels]
        c.bar(np.arange(2) + (j - 1) * w, vals, w * .92, color=col, label=lab)
        for (p, _, pl), v in zip(panels, vals):
            rec("7d", pl.replace("\n", " "), lab, "background-balanced interaction-edit MAE", v)
    for i, (p, _, _) in enumerate(panels):
        r = ct.loc[(p, "measured_minus_core")]
        rec("7d", p, "measured - core", "MAE difference", r.difference)
        rec("7d", p, "measured - core", "97.5% low", r.ci97_5_low)
        rec("7d", p, "measured - core", "97.5% high", r.ci97_5_high)
    c.set_xticks(range(2), [pl for _, _, pl in panels], fontsize=6.4)
    c.set_ylabel("Interaction-edit MAE")
    c.set_ylim(0, 1.12)
    c.legend(frameon=False, fontsize=5.9, loc="upper right", handlelength=1.1, labelspacing=.25)

    d = ax[1, 0]
    title(d, "e", "Direction accuracy by effect size")
    for p, ls, pl in (("five_condition", "-", "five conditions"), ("Sox2_mutant_Oct4", "--", "Sox2 mutant")):
        g = thr[(thr.panel == p) & (thr.threshold <= .5)]
        for key, lab, col in refs:
            d.plot(g.threshold, g[f"direction_accuracy_{key}"], ls, color=col, marker="o", markersize=2.8, lw=1.1)
            for _, r in g.iterrows():
                rec("7e", pl, lab, f"direction accuracy, |dS|>={r.threshold:g}", r[f"direction_accuracy_{key}"])
    d.axhline(.5, color="black", lw=.6, ls=":")
    d.plot([], [], "-", color=DARK, lw=1.1, label="five conditions")
    d.plot([], [], "--", color=DARK, lw=1.1, label="Sox2 mutant + Oct4")
    d.set_ylim(.3, 1)
    d.set_xlabel("Minimum measured $|\\Delta S|$ of scored edits")
    d.set_ylabel("Direction accuracy")
    d.legend(frameon=False, fontsize=6.0, loc="upper left")

    e = ax[1, 1]
    title(e, "f", "Spacer versus core-motif edits")
    groups = (("bridge", "in the\nspacer"), ("exclusive_core", "inside\na core"))
    x = 0
    ticks, ticklabs = [], []
    for p, pl in (("five_condition", "five cond."), ("Sox2_mutant_Oct4", "Sox2 mut.")):
        for gname, glab in groups:
            r = st[(st.panel == p) & (st.stratum == "edit_class") & (st.group == gname)].iloc[0]
            for j, (key, lab, col) in enumerate(refs):
                e.bar(x + (j - 1) * .27, r[f"direction_accuracy_{key}"], .25, color=col)
                rec("7f", f"{pl} / {gname}", lab, "direction accuracy, edits with |dS|>=0.1", r[f"direction_accuracy_{key}"])
            rec("7f", f"{pl} / {gname}", "all", "signal edits", r.signal_edits)
            ticks.append(x)
            ticklabs.append(f"{glab}\n{pl}")
            x += 1.15
    e.axhline(.5, color="black", lw=.6, ls=":")
    e.set_xticks(ticks, ticklabs, fontsize=5.8)
    e.set_ylim(0, 1)
    e.set_ylabel("Direction accuracy ($|\\Delta S|\\geq0.1$)")

    f = ax[1, 2]
    title(f, "g", "Edits whose direction switches")
    for i, (_, sp, pl) in enumerate(panels):
        r = sw.loc[sp]
        frac = r.sign_switched_edges / r.signal_edges
        acc = r.switched_direction_accuracy_matched
        lo, hi = (1 + r.switched_direction_ci95_low) / 2, (1 + r.switched_direction_ci95_high) / 2
        f.bar(i - .17, frac, .3, color=GREY, label="switched between references" if i == 0 else None)
        f.bar(i + .17, acc, .3, color=BLUE, label="matched reference correct\n(switched edits)" if i == 0 else None)
        f.errorbar(i + .17, acc, yerr=[[acc - lo], [hi - acc]], color="black", capsize=2.3, lw=.9)
        f.hlines(.5, i + .01, i + .33, color="black", lw=.7, ls=":")
        f.text(i - .17, frac / 2, f"{int(r.sign_switched_edges):,}\nof\n{int(r.signal_edges):,}", ha="center", va="center", fontsize=5.8, color="white")
        rec("7g", pl.replace("\n", " "), "switched", "fraction of signal edits whose inferred direction switches", frac)
        rec("7g", pl.replace("\n", " "), "switched", "switched edits", r.sign_switched_edges)
        rec("7g", pl.replace("\n", " "), "switched", "signal edits", r.signal_edges)
        rec("7g", pl.replace("\n", " "), "matched", "direction accuracy among switched edits", acc)
        rec("7g", pl.replace("\n", " "), "matched", "95% low (from the paired difference)", lo)
        rec("7g", pl.replace("\n", " "), "matched", "95% high (from the paired difference)", hi)
    f.set_xticks(range(2), [pl for _, _, pl in panels], fontsize=6.4)
    f.set_ylim(0, 1.18)
    f.set_ylabel("Fraction")
    f.legend(frameon=False, fontsize=5.8, loc="upper left", handlelength=1.1, labelspacing=.3)
    save(fig, "Fig7a-g")

def main():
    FIG.mkdir(exist_ok=True)
    figure2()
    figure3()
    figure7()
    import reference_panels as panels
    panels.RUN = DATA
    panels.FIG = panels.SRC = FIG
    panels.title = lambda ax, letter, text: title(ax, letter, "Edit direction by reference" if letter == "h" else text)
    panels.fig_admissible()
    panels.fig_coop()
    for r in panels.REC:
        rec(r["panel"], r["item"], "", r["quantity"], r["value"])
    (FIG / "fig4_admissible.pdf").replace(FIG / "Fig4.pdf")
    (FIG / "fig7h_coop_imported.pdf").replace(FIG / "Fig7h.pdf")
    table = pd.DataFrame(REC).sort_values(["panel", "item", "group", "quantity"], kind="stable")
    table.to_csv(DATA / "panel_values.csv", index=False)
    print(f"Regenerated {len(table)} panel values and five PDF files in {FIG}")


if __name__ == "__main__":
    main()
