"""Replay atlas decisions, nested banks, independent-read checks and uncertainty."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, norm

PACKAGE=Path(__file__).resolve().parents[1]
OUT=PACKAGE/"data/binding"
ATLAS_INPUTS=PACKAGE/"data/atlas_inputs"
TAGS=("centre","v1","v2")
DUAL={"centre":"x_Delta_centre","v1":"x_Delta_dual_v1_z0.01","v2":"x_Delta_dual_v2_z0.01"}


def wilson(k,n):
    z=norm.ppf(.975);p=k/n;den=1+z*z/n
    mid=(p+z*z/(2*n))/den
    width=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return max(0.,mid-width),min(1.,mid+width)


def difference(k,n,j,m):
    a,b=k/n,j/m;al,ah=wilson(k,n);bl,bh=wilson(j,m);delta=a-b
    return dict(k=k,n=n,j=j,m=m,difference=delta,lower=delta-np.hypot(a-al,bh-b),
                upper=delta+np.hypot(ah-a,b-bl),fisher_p=float(fisher_exact([[k,n-k],[j,m-j]]).pvalue))


def weight_interval(data,cols,y):
    # Common random weights link records sharing either TF, including opposite roles.
    names=np.unique(data[cols].values.ravel())
    indices=[pd.Index(names).get_indexer(data[col]) for col in cols]
    rng=np.random.default_rng(20261201); stats=[]
    for _ in range(40):
        w=rng.exponential(size=(100,len(names))); rows=w[:,indices[0]]
        for index in indices[1:]: rows=rows*w[:,index]
        stats.extend((rows@data[y].to_numpy(float))/rows.sum(axis=1))
    return list(np.quantile(stats,[.025,.975]))


def main():
    atlas=pd.read_csv(PACKAGE/"data/atlas_inputs/screen.csv").set_index("pair",verify_integrity=True)
    a=pd.read_csv(ATLAS_INPUTS/"fits.csv").set_index("pair",verify_integrity=True)
    r=pd.read_csv(ATLAS_INPUTS/"reference_gates.csv")
    r=r[r.kind.isin(["dual_v1","dual_v2"])].copy();r["pass_count"]=r["drop"]<=.02
    r["pass_markov"]=r["drop_markov"]<=.02
    r["pass_both"]=r.pass_count & (r.held_bce_rise<=.01)
    joint=r.groupby(["pair","kind"]).agg(n=("TF","size"),count=("pass_count","all"),markov=("pass_markov","all"),both=("pass_both","all")).reset_index()
    joint=joint[joint.n.eq(2)].copy()
    partners=a[["tf1","tf2"]];joint=joint.merge(partners,on="pair",validate="many_to_one")
    joint.to_csv(OUT/"heldout_two_ends.csv",index=False)
    held=joint.set_index(["pair","kind"])
    count_grid=[]
    for z in [.0025,.005,.01,.02,.04]:
        for tau in [.005,.01,.02,.04,.08]:
            ok=(r.held_bce_rise<=z)&(r["drop"]<=tau)
            units=r.assign(ok=ok).groupby(["pair","kind"]).ok.agg(["size","all"])
            units=units[units["size"]==2]
            count_grid.append(dict(zeta=z,tau=tau,n_end=len(r),passed_ends=int(ok.sum()),n_two_end=len(units),passed_two_end=int(units["all"].sum())))
    pd.DataFrame(count_grid).to_csv(OUT/"heldout_tolerance_grid.csv",index=False)
    # Across gate settings the candidate bank stays fixed. This grid measures compatibility, not a refitted audit.
    cal=pd.read_csv(ATLAS_INPUTS/"reference_gates.csv")
    cal=cal[cal.kind.isin(["refit_first_seed17","refit_second_seed11"])].copy()
    cal.groupby("kind")[["drop","held_bce_rise"]].quantile([.5,.8,.9,.95]).rename_axis(["source","quantile"]).to_csv(OUT/"refit_scale.csv")
    result=atlas[["tf1","tf2","family_1","family_2","batch","barcode","d_star","r_star","kmers","total","C_overall","se_overall"]].copy()
    result["analysis"]=np.where(result.index.isin(a.index),"exact functional, Monte Carlo estimate","first-order screen only")
    result["screen_supported"]=atlas.raw_supported
    result["screen_passed"]=atlas.certified
    result["threshold_exact"]=a.C_overall-3.29*a.se_overall
    c=result.loc[a.index,"threshold_exact"];supported=c>0
    result["supported_exact"]=supported
    # All fitted moves pass each original constraint on the fitting data.
    for v in ["v1","v2"]:
        for side in "AB":
            assert a[f"x_{v}_dloss_{side}_z0.01"].le(.01+1e-7).all()
            assert a[f"x_{v}_cdrop_{side}_z0.01"].le(.02+1e-7).all()
    estimates=a[list(DUAL.values())].rename(columns={col:v for v,col in DUAL.items()})
    result["training_feasible_max_estimate"]=estimates.max(axis=1)
    winning=estimates.idxmax(axis=1)
    result["feasible_ref_A"]=winning;result["feasible_ref_B"]=winning
    candidates = pd.read_csv(ATLAS_INPUTS / "discrete_references.csv.gz")
    maxima = candidates.loc[candidates.groupby("pair", sort=False).delta.idxmax()].set_index("pair").loc[a.index]
    assert np.allclose(maxima.delta, a.x_panel_max)
    result.loc[a.index, "historical_max"] = maxima.delta
    result.loc[a.index, "historical_A"] = maxima.model_A
    result.loc[a.index, "historical_B"] = maxima.model_B
    result["examined_max"]=a.dmax_dual;result["examined_margin"]=c-a.dmax_dual
    result["passed_examined"]=supported&(a.dmax_dual<c)
    nested=a[["dmax_class","dmax_class_z0025","dmax_dual"]].max(axis=1)
    result["classification_nested_max"]=nested
    result["passed_classification_nested"]=supported&(nested<c)
    result["passed_classification_original"]=supported&(a.dmax_class<c)
    result["mc_targets_met"]=a.ok_dual
    result["ess_preferred_centre"]=a.x_ess_star_centre
    result["ess_preferred_min_discrete"]=a.x_ess_star_min
    result["ess_preferred_move1"]=a["x_ess_dual_v1_z0.01"]
    result["ess_preferred_move2"]=a["x_ess_dual_v2_z0.01"]
    result["both_ends_have_reads"]=pd.Series(a.index.isin(joint.pair),index=a.index)
    result["full_class_upper"]=np.nan
    result["upper_status"]="coverage of full 40-nt input space unavailable"
    result["decision"]="first-order screen only"
    result.loc[a.index,"decision"]="below count-support threshold"
    has_witness=estimates.max(axis=1)>=c
    result.loc[a.index[supported],"decision"]="unresolved"
    result.loc[a.index[supported&has_witness],"decision"]="training-gated reference reaches threshold"
    has_held=[]
    for pair in a.index:
        for v in ["v1","v2"]:
            k=(pair,"dual_"+v)
            if k in held.index:
                for col in ["count","both","markov"]:
                    result.at[pair,v+"_held_"+col]=bool(held.loc[k,col])
        if not result.at[pair,"both_ends_have_reads"]: has_held.append(None); continue
        has_held.append(bool(estimates.at[pair,"centre"]>=c[pair] or any(estimates.at[pair,v]>=c[pair] and held.loc[(pair,"dual_"+v),"both"] for v in ["v1","v2"])))
    result.loc[a.index,"witness_also_passes_held_gates"]=has_held
    result.to_csv(OUT/"atlas_decisions.csv",index_label="pair")
    changed=supported&(a.dmax_class<c)&(nested>=c)
    replication=pd.read_csv(PACKAGE/"data/atlas_inputs/replication.csv")
    replication=replication[replication.version.eq("full")&(replication.total_jolma>=20)].set_index("pair",verify_integrity=True)
    cross=replication.join(result[["tf1","tf2","supported_exact","passed_examined","passed_classification_original","passed_classification_nested"]],how="inner")
    cross=cross[cross.supported_exact.eq(True)].copy()
    cross.reset_index().to_csv(OUT/"cross_study_pairs.csv",index=False)
    cross_summary=[]
    for col in ["passed_examined","passed_classification_original","passed_classification_nested"]:
        pos=cross[col].eq(True);outcome=cross.replicated
        s=difference(int(outcome[pos].sum()),int(pos.sum()),int(outcome[~pos].sum()),int((~pos).sum()))
        vals=[]
        for tf in np.unique(cross[["tf1","tf2"]]):
            sub=cross[(cross.tf1!=tf)&(cross.tf2!=tf)]
            groups=sub.groupby(col).replicated.mean()
            if len(groups)==2: vals.append(groups[True]-groups[False])
        cross_summary.append(dict(classification=col,**s,leave_one_TF_min=min(vals),leave_one_TF_max=max(vals)))
    pd.DataFrame(cross_summary).to_csv(OUT/"cross_study_inference.csv",index=False)
    sim=pd.read_csv(ATLAS_INPUTS/"simulation_units.csv",keep_default_na=False,na_values=[""])
    cl=sim.C_overall-3.29*sim.se_overall;call=(cl>0)&(sim.dmax_dual<cl)
    rates=[]
    for name,pop,hits in [("null, count supported",sim.condition.eq("null")&(cl>0),call),
            ("coupled, supported and correctly selected",sim.condition.eq("coop")&(cl>0)&sim.match_strict,call),
            ("all planted pairs, correct location",sim.condition.eq("coop"),call&sim.match_strict),
            ("exclusion, count supported",sim.condition.eq("steric")&(cl>0),call)]:
        k=int((hits&pop).sum());n=int(pop.sum())
        rates.append(dict(endpoint=name,k=k,n=n,rate=k/n,lower=wilson(k,n)[0],upper=wilson(k,n)[1]))
    pd.DataFrame(rates).to_csv(OUT/"simulation_denominators.csv",index=False)
    exceeds_examined_bank=supported&(a.dmax_dual<c); quality=supported&a.ok_dual
    read_quality=quality&a.index.isin(joint.pair)
    stranded=a.index[supported&~has_witness]
    data=dict(covered=len(atlas),exact=len(a),supported=int(supported.sum()),passed=int(exceeds_examined_bank.sum()),witness=int((supported&has_witness).sum()),
              unresolved=int(len(stranded)),class_wide_positives=0,nested=int((supported&(nested<c)).sum()),flips=a.index[changed].tolist(),
              quality=[int((exceeds_examined_bank&quality).sum()),int(quality.sum())],quality_and_reads=[int((exceeds_examined_bank&read_quality).sum()),int(read_quality.sum())],
              screen_only=[int(result[result.analysis.str.startswith("first")].screen_passed.sum()),int(result[result.analysis.str.startswith("first")].screen_supported.sum())],
              held_end=[int(r.pass_count.sum()),len(r)],held_end_markov=int(r.pass_markov.sum()),count_TF_interval=weight_interval(r,["TF"],"pass_count"),
              held_pair=[int(joint["count"].sum()),len(joint)],held_pair_both=int(joint.both.sum()),held_pair_markov=int(joint.markov.sum()),
              pair_TF_interval=weight_interval(joint,["tf1","tf2"],"count"),cross=cross_summary,sim=rates)
    (OUT/"atlas_summary.json").write_text(json.dumps(data,indent=2),encoding="utf-8")
    print(json.dumps(data,indent=1))


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    main()
