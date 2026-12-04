"""Publication figures from the deposited tables."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy.stats import norm
from matplotlib.colors import ListedColormap

ROOT=Path(__file__).resolve().parents[1];S=ROOT/"data/binding";FIG=ROOT/"latex/figures"
TEAL="#176e72";BLUE="#306498";ORANGE="#b15a30";GRAY="#626a74";PURPLE="#85598c"
plt.rcParams.update({"font.size":8.5,"axes.titlesize":9.5,"axes.titleweight":"bold","axes.labelsize":8,
                     "font.family":"DejaVu Sans","pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
def title(ax,letter,s):ax.set_title(letter+"   "+s,loc="left",pad=8)
def save(fig,name):fig.savefig(FIG/name,bbox_inches="tight",metadata={"CreationDate":None});plt.close(fig)


def theory():
    import matplotlib.gridspec as gs
    fig=plt.figure(figsize=(8.3,5.9),layout="constrained");g=gs.GridSpec(2,2,figure=fig)
    panels=g[0,0].subgridspec(1,2)
    for i,(lab,mat) in enumerate([("Preferred",[[.5,0],[0,.5]]),("Background",[[0,.5],[.5,0]])]):
        ax=fig.add_subplot(panels[0,i]);ax.imshow(mat,cmap=ListedColormap(["#edf2f4",TEAL]),vmin=0,vmax=.5)
        ax.set_title(("a   " if i==0 else "")+lab,loc="left");ax.set_xticks([0,1],["Low","High"]);ax.set_yticks([0,1],["Low","High"] if i==0 else [])
        ax.set_xlabel("Factor B input")
        if i==0:ax.set_ylabel("Factor A input")
        for r in range(2):
            for c in range(2):ax.text(c,r,"½" if mat[r][c] else "0",ha="center",va="center",fontsize=13,color="white" if mat[r][c] else GRAY)
    a=fig.add_subplot(g[0,1]); cp=pd.read_csv(S/"finite_controls.csv").query("tau==.02")
    for j,row in enumerate(cp.itertuples()):
        a.plot([row.L,row.U],[j,j],color=GRAY,lw=2)
        a.scatter(row.U,j,facecolor="white",edgecolor=BLUE,marker="s",s=77,label="Box upper bound" if j==0 else None)
        a.scatter(row.exact_supremum,j,color=BLUE,marker="x",s=29,label="Exact supremum" if j==0 else None)
        a.scatter(row.L,j,color=ORANGE,s=18,label="Feasible search" if j==0 else None)
    title(a,"b","Finite count-compatible classes");a.set_yticks(range(3),["Joint balance","Marginal balance","Shared rare input"]);a.set_ylim(2.45,-.45)
    a.set_xlabel("Log count contrast");a.legend(fontsize=7,loc="upper right",frameon=False)
    p=pd.read_csv(S/"finite_operating_points.csv").query("inputs=='all' and scenario=='null and planted'")
    ax=fig.add_subplot(g[1,0]);title(ax,"c","Error and coverage on held-out families")
    names={"raw":"Raw counts","centre":"Single reference","searched":"Feasible search","upper":"Class upper bound"}
    for m,c,mk in zip(names,[GRAY,PURPLE,ORANGE,TEAL],["s","^","D","o"]):
        z=p[p.method==m].sort_values("coverage");ax.plot(z.coverage,z.error_among_calls,color=c,marker=mk,markersize=3.2,label=names[m])
        v=z[z.budget==.05].iloc[0];ax.scatter(v.coverage,v.error_among_calls,s=60,facecolor="none",edgecolor=c)
    ax.set_xlabel("Positive-call coverage (2,304 trials)");ax.set_ylabel("Error rate among positive calls")
    ax.xaxis.set_major_formatter(PercentFormatter(1,0));ax.yaxis.set_major_formatter(PercentFormatter(1,0));ax.legend(frameon=False,fontsize=6.8)
    ax=fig.add_subplot(g[1,1]);title(ax,"d","Correctly localized planted configurations")
    for j,(m,c) in enumerate(zip(names,[GRAY,PURPLE,ORANGE,TEAL])):
        v=p[(p.method==m)&(p.budget==.05)].iloc[0];ax.barh(j,v.located/v.planted,color=c,height=.56)
        ax.text(.015,j,f"{v.located:,} / {v.planted:,}",color="white",va="center",fontsize=8)
    ax.set_yticks(range(4),list(names.values()));ax.invert_yaxis();ax.set_xlim(0,1);ax.set_xlabel("Planted configurations localized");ax.xaxis.set_major_formatter(PercentFormatter(1,0))
    save(fig,"fig5_bounds.pdf")


def atlas():
    """Draw Fig. 6 and export its plotted numerical values from deposited inputs."""
    inputs = ROOT / "data/atlas_inputs"
    decisions = pd.read_csv(S / "atlas_decisions.csv").set_index("pair", verify_integrity=True)
    fits = pd.read_csv(inputs / "fits.csv").set_index("pair", verify_integrity=True)
    pairs = decisions.loc[decisions["supported_exact"].eq(True)].copy()
    pairs["fixed"] = fits.loc[pairs.index, "x_Delta_centre"] >= pairs["threshold_exact"]
    pairs["training"] = pairs["training_feasible_max_estimate"] >= pairs["threshold_exact"]
    pairs["historical_only"] = ~pairs["training"] & pairs["historical_max"].ge(pairs["threshold_exact"])
    pairs = pairs.sort_values("examined_margin", kind="stable")
    if (pairs["fixed"] & ~pairs["training"]).any():
        raise ValueError("The fitted centre must belong to the training-gated reference bank")

    n = len(pairs)
    fixed = int(pairs["fixed"].sum())
    training = int(pairs["training"].sum())
    historical = int(pairs["historical_only"].sum())
    exceed = int(pairs["examined_margin"].gt(0).sum())
    if training + historical + exceed != n:
        raise ValueError("Atlas decisions must partition the supported cohort")

    source = []
    fig, axes = plt.subplots(3, 2, figsize=(7.8, 6.8), layout="constrained",
                             gridspec_kw={"height_ratios": [0.95, 1.15, 1]})
    fig.get_layout_engine().set(w_pad=0.045, h_pad=0.06, wspace=0.03, hspace=0.13)

    def count_row(panel, series, k, denominator):
        source.append(dict(panel=panel, series=series, unit="TF pairs", value=k/denominator,
                           numerator=k, denominator=denominator))

    def label_bar(axis, row, count, denominator):
        axis.annotate(f"{count}/{denominator}", xy=(count, row), xytext=(4, 0),
                      textcoords="offset points", va="center", fontsize=8)

    a = axes[0, 0]
    title(a, "a", "Independent explanations")
    categories = ["Fixed reference", "Training-gated bank"]
    # Show that the larger bank retains each threshold-reaching fixed reference.
    a.barh([0, 1], [fixed, fixed], color=GRAY, height=0.48)
    a.barh(1, training-fixed, left=fixed, color=TEAL, height=0.48)
    for row, (name, k) in enumerate(zip(categories, [fixed, training])):
        count_row("a", name, k, n)
        label_bar(a, row, k, n)
    a.text((fixed + training)/2, 1, f"+{training-fixed}", ha="center", va="center",
           fontsize=8.5, fontweight="bold", color="white")
    a.set_yticks([0, 1], categories)
    a.set(xlabel="Pairs with a reference reaching the threshold",
          xlim=(0, n), ylim=(1.65, -0.65))
    a.set_xticks([0, 50, 100, 150, n])

    b = axes[0, 1]
    title(b, "b", "Recheck on held-out reads")
    witnessed = pairs.loc[pairs["training"], "witness_also_passes_held_gates"]
    available = pairs.loc[pairs["training"], "both_ends_have_reads"].eq(True)
    if not witnessed.notna().equals(available):
        raise ValueError("Held-out labels and two-partner coverage disagree")
    statuses = [("Retained", int(witnessed.eq(True).sum()), TEAL),
                ("None retained", int(witnessed.eq(False).sum()), ORANGE),
                ("Two-end data missing", int(witnessed.isna().sum()), GRAY)]
    for row, (name, k, colour) in enumerate(statuses):
        count_row("b", name, k, training)
        b.barh(row, k, height=0.48, color=colour)
        label_bar(b, row, k, training)
    b.set_yticks(range(len(statuses)), [s[0] for s in statuses])
    b.set(xlabel="Pairs with a training-gated explanation",
          xlim=(0, training), ylim=(len(statuses)-0.45, -0.55))
    b.set_xticks([0, 40, 80, 120])

    c = axes[1, 0]
    title(c, "c", "Simulated decisions")
    outcomes = pd.read_csv(S / "simulation_denominators.csv").set_index("endpoint")
    labels = {"null, count supported": "Independent, supported",
              "coupled, supported and correctly selected": "Attraction, localized\nand supported",
              "all planted pairs, correct location": "All planted attractions",
              "exclusion, count supported": "Exclusion, supported"}
    for row, (name, label) in enumerate(labels.items()):
        v = outcomes.loc[name]
        source.append(dict(panel="c", series=name, unit="simulated TF pairs", value=v.rate,
                           numerator=int(v.k), denominator=int(v.n), lower95=v.lower, upper95=v.upper))
        c.errorbar(v.rate, row, xerr=[[v.rate-v.lower], [v.upper-v.rate]], fmt="o",
                   color=BLUE, capsize=2.2, markersize=4)
        c.annotate(f"{int(v.k)}/{int(v.n)}", (v.upper, row), xytext=(4, 0),
                   textcoords="offset points", va="center", fontsize=7.5)
    c.set_yticks(range(len(labels)), list(labels.values()))
    c.set(xlim=(-0.035, 0.90), ylim=(3.6, -0.6), xlabel="Fraction meeting the indicated criterion")
    c.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    c.xaxis.set_major_formatter(PercentFormatter(1, 0))

    d = axes[1, 1]
    title(d, "d", "Threshold margins by pair")
    rank = np.arange(1, n+1)
    margin = pairs["examined_margin"]
    train_margin = pairs["threshold_exact"] - pairs["training_feasible_max_estimate"]
    hist_mask = pairs["historical_only"]
    for i, pair in enumerate(pairs.index):
        for name, values in [("Training-gated bank", train_margin), ("Primary bank", margin)]:
            source.append(dict(panel="d", series=name, unit=pair, x=int(rank[i]), value=values.iloc[i],
                               historical_only=bool(hist_mask.iloc[i])))
    d.axhline(0, color=GRAY, ls="--", lw=0.8, zorder=0)
    d.scatter(rank, train_margin, s=8, color=ORANGE, label="Training-gated bank")
    d.plot(rank, margin, color=BLUE, lw=1.25, label="Primary bank")
    d.scatter(rank[hist_mask], margin[hist_mask], s=28, marker="D", facecolor="white",
              edgecolor=BLUE, linewidth=1.15, zorder=3, label=f"External discrete only ({historical})")
    d.annotate(f"{exceed}/{n} above zero", xy=(0.97, 0.10), xycoords="axes fraction",
               ha="right", va="bottom", color=BLUE, fontsize=7.6)
    d.set(xlabel="Pairs ordered by primary-bank margin", ylabel="Margin (log units)",
          xlim=(0, n+2), ylim=(min(margin.min(), train_margin.min())-0.35,
                               max(margin.max(), train_margin.max())+0.45))
    d.set_xticks([1, 50, 100, 150, n])
    d.legend(fontsize=7, frameon=False, loc="upper left", handlelength=1.3,
             labelspacing=0.20, borderaxespad=0.15, handletextpad=0.4)

    profiles = pd.read_csv(inputs / "example_profiles.csv")
    for axis, (letter, pair) in zip(axes[2], [("e", "ERG_TBX6"), ("f", "MAFA_POU3F2")]):
        q = profiles.loc[profiles.pair.eq(pair)].sort_values("gap")
        title(axis, letter, pair.replace("_", "–"))
        preferred = q.preferred_gap.unique()
        if len(preferred) != 1:
            raise ValueError(f"Expected one preferred gap for {pair}")
        source.append(dict(panel=letter, series="Preferred gap (bp)", unit=pair, value=preferred[0]))
        axis.axvline(preferred[0], ls=":", color=GRAY, lw=1.2, label="Preferred gap")
        for name, column, colour, style in [
            ("Observed", "log_count_per_placement_centred", GRAY, "-"),
            ("After fixed reference", "after_fitted_reference_centred", TEAL, "--"),
        ]:
            axis.plot(q.gap, q[column], color=colour, linestyle=style, lw=1.35, label=name)
            source.extend(dict(panel=letter, series=name, unit=pair, x=g, value=v)
                          for g, v in zip(q.gap, q[column]))
        axis.set_xlabel("Gap (bp)")
        axis.set_ylabel("Centred log count")
        axis.legend(frameon=False, fontsize=7, labelspacing=0.18, handlelength=1.6, loc="best")
    for axis in axes.flat:
        axis.tick_params(axis="both", labelsize=8)
    columns = ["panel", "series", "unit", "x", "value", "numerator", "denominator",
               "lower95", "upper95", "historical_only"]
    pd.DataFrame(source, columns=columns).to_csv(ROOT / "Source_Data_Figure_6.csv", index=False)
    save(fig, "fig6_audit.pdf")


def sensitivity():
    fig,(a,b)=plt.subplots(1,2,figsize=(8.1,3.0),layout="constrained")
    x=pd.read_csv(S/"heldout_tolerance_grid.csv")
    for ax,letter,title_,num,den in [(a,"a","Single ends","passed_ends","n_end"),(b,"b","Both ends of the same move","passed_two_end","n_two_end")]:
        v=x.assign(rate=x[num]/x[den]).pivot(index="tau",columns="zeta",values="rate")
        ax.imshow(v.values,vmin=0,vmax=1,origin="lower",cmap="Blues",aspect="auto")
        ax.set_xticks(range(5),[f"{i:g}" for i in v.columns]);ax.set_yticks(range(5),[f"{i:g}" for i in v.index])
        ax.set(xlabel="BCE budget (nats / labelled DNA)",ylabel="Count budget (nats / selected DNA)")
        title(ax,letter,title_)
        for i,j in np.ndindex(5,5):ax.text(j,i,f"{v.iloc[i,j]:.0%}",ha="center",va="center",color="white" if v.iloc[i,j]>.55 else "#253544",fontsize=8)
    save(fig,"figS8_tolerance_grid.pdf")


if __name__=="__main__":theory();atlas();sensitivity()
