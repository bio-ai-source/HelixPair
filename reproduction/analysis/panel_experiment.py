"""Independent discovery and confirmation in fully enumerated two-input panels."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from finite_bounds import binary_ends, control_results, kl_box, log_ratio, log_upper

OUT=Path(__file__).resolve().parents[1]/"data/binding"
METHODS=("raw","centre","searched","upper")
CENTRE=np.ones(2)
TAU, ZETA=.02,.01
BASE_SEED=6122026


def loss(f,p,q):
    # Equal selected/input prior, m=log f, no free intercept in this finite design.
    return (p@np.log1p(1/f)+q@np.log1p(f))/2


def feasible_line(q,p):
    """Find empirically feasible candidates on the normalized two-bin KL segment.
    Check each candidate against its original BCE budget before using it.
    The outer bound relaxes BCE."""
    feasible=[]
    for far in binary_ends(q,p,TAU):
        for s in np.linspace(.98,0,50):
            f=CENTRE+s*(far-CENTRE)
            if loss(f,p,q)-loss(CENTRE,p,q)<=ZETA and np.all(f>0):
                feasible.append(f)
                break
    return feasible


def make_panel(family, batch, setting):
    rng=np.random.default_rng([BASE_SEED, family,batch])
    q=np.array([.5,.5]) if setting=="balanced input" else np.array([.92,.08])
    p=np.array([np.clip(q[0]+rng.uniform(-.075,.045),.03,.98),0.]);p[1]=1-p[0]
    # Four separate, equally abundant configurations. Complete ligand states are (i,j).
    # Geometry-specific marginals generate confounding even under independent binding.
    tables=rng.dirichlet((np.outer(q,q)*18+.15).ravel(),size=4).reshape(4,2,2)
    # The empirical class is centred on neutral weights. The single-factor MLE
    # reproduces p under the known q and also minimizes balanced classification BCE.
    candidates=feasible_line(q,p)
    single=p/q
    def dual_endpoint(far):
        # Both constraints are unimodal in the first selected mass, minimized at p.
        # KL is already feasible along this segment. Return a BCE-feasible endpoint.
        lo,hi=0.,1.
        for _ in range(48):
            step=(lo+hi)/2; f=single+step*(far-single)
            if loss(f,p,q)-loss(CENTRE,p,q)<=ZETA: lo=step
            else: hi=step
        return single+lo*(far-single)
    endpoints=[dual_endpoint(far) for far in binary_ends(q,p,TAU)]
    box=kl_box(q,p,CENTRE,TAU)
    estimates=[]
    for j in range(4):
        g=tables[j];b=np.delete(tables,j,axis=0).mean(0)
        # In a normalized two-bin model both positive one-dimensional Fisher metrics
        # point in the same ascent direction. Search these joint directions from the
        # centre and fitted reference, verifying feasibility of the two endpoint moves.
        observed=[]
        for start in (CENTRE,single):
            dg=(g@start)/(start@g@start)-(b@start)/(start@b@start)
            dh=(start@g)/(start@g@start)-(start@b)/(start@b@start)
            f=endpoints[int(dg[0]/q[0]>dg[1]/q[1])]; h=endpoints[int(dh[0]/q[0]>dh[1]/q[1])]
            observed.extend([log_ratio(g,b,start,start),log_ratio(g,b,f,h)])
        sample=max(observed)
        dual_exact=max(log_ratio(g,b,f,h) for f,h in product(endpoints,repeat=2))
        u=log_upper(g,b,box,box)
        exact=max(log_ratio(g,b,f,h) for f,h in product(binary_ends(q,p,TAU),repeat=2))
        assert sample<=dual_exact+1e-10 and dual_exact<=exact+1e-10 and exact<=u+1e-10
        estimates.append((0.,log_ratio(g,b,single,single),sample,u,exact,dual_exact))
    return q,p,tables,candidates,np.array(estimates)


def simulate():
    records=[]
    for family in range(12):
        for batch in range(3):
            for setting in ("balanced input","shifted input"):
                q,p,tables,ends,est=make_panel(family,batch,setting)
                rng=np.random.default_rng([BASE_SEED,family,batch,int(setting=="shifted input"),17])
                for k in range(24):
                    f,h=[CENTRE+rng.uniform(0,1)*(ends[rng.integers(2)]-CENTRE) for _ in "AB"]
                    # Endpoints are always checked; if an interior point leaves the budget
                    # the centre is used. Null truth thus belongs to both empirical constraints.
                    f,h=[v if loss(v,p,q)-loss(CENTRE,p,q)<=ZETA else CENTRE for v in (f,h)]
                    target=int(rng.integers(4))
                    for condition in ("independent","planted","exclusion","two sites"):
                        weights=np.outer(f,h)
                        rates=np.einsum("gij,ij->g",tables,weights)
                        if condition=="planted": rates[target]*=np.exp(rng.uniform(.1,.9))
                        if condition=="exclusion": rates[(target+1)%4]*=.45
                        if condition=="two sites":
                            # Independent second placement at both ends, equal opportunity.
                            extra=np.outer(f[::-1],h[::-1]);rates+=np.einsum("gij,ij->g",tables,extra)
                        pr=rates/rates.sum()
                        discovery=rng.multinomial(600,pr)
                        chosen=int(np.argmax(discovery))
                        confirmed=int(rng.binomial(900,pr[chosen]))
                        low=beta.ppf(.025,confirmed,901-confirmed) if confirmed else 0.
                        lower=float(np.log(3*low/(1-low))) if low else -np.inf
                        rec=dict(family=family,batch=batch,trial=k,split="development" if family<4 else "test",
                                 inputs=setting,condition=condition,chosen=chosen,planted=target if condition=="planted" else -1,
                                 confirmed=confirmed,n_confirm=900,lower=lower,L=est[chosen,2],U=est[chosen,3],
                                 count_class_supremum=est[chosen,4],both_gate_supremum=est[chosen,5],correct_location=(condition=="planted" and target==chosen))
                        rec.update({m:lower-x for m,x in zip(METHODS,est[chosen])})
                        records.append(rec)
    return pd.DataFrame(records)


def operating_points(d):
    dev=d[(d.split=="development") & d.condition.eq("independent")]
    test=d[d.split=="test"]
    rows=[]
    for m in METHODS:
        # Empirical null tail in the development families, never use test outcomes
        # to choose a threshold. The global bound also requires its mathematical cut at zero.
        for budget in [.01,.025,.05,.10,.20]:
            cut=max(0.,float(dev[m].quantile(1-budget,interpolation="higher")))
            for group,part in [("all",test),*test.groupby("inputs")]:
                for scenario,g in [("null and planted",part[part.condition.isin(["independent","planted"])]),
                                     ("exclusion",part[part.condition=="exclusion"]),("two sites",part[part.condition=="two sites"])]:
                    hit=g[m]>cut
                    correct=g.correct_location
                    pos=g.condition=="planted"
                    calls=int(hit.sum());located=int((hit&correct).sum())
                    null=g.condition=="independent"
                    rows.append(dict(method=m,budget=budget,cut=cut,inputs=group,scenario=scenario,n=len(g),calls=calls,
                                     located=located,planted=int(pos.sum()),wrong=calls-located,coverage=calls/len(g),
                                     error_among_calls=(calls-located)/calls if calls else np.nan,
                                     null_calls=int((hit&null).sum()),n_null=int(null.sum()),
                                     unresolved=int(((g.L<g.lower)&(g.lower<=g.U)).sum()),mean_bound_width=(g.U-g.L).mean()))
    return pd.DataFrame(rows)


def cluster_intervals(d,points):
    out=[]
    for row in points[(points.budget==.05)&(points.inputs=="all")&(points.scenario=="null and planted")].itertuples():
        g=d[(d.split=="test") & d.condition.isin(["independent","planted"])].copy()
        g["call"]=g[row.method]>row.cut;g["right"]=g.call & g.correct_location
        cells=g.groupby(["family","batch"]).agg(n=("call","size"),calls=("call","sum"),located=("right","sum")).to_numpy().reshape(8,3,3)
        rng=np.random.default_rng(60311); fam=rng.integers(0,8,(4000,8,1)); batch=rng.integers(0,3,(4000,8,3))
        counts=cells[fam,batch].sum(axis=(1,2));calls=counts[:,1]
        for metric,samples in [("coverage",calls/counts[:,0]),("error_among_calls",1-np.divide(counts[:,2],calls,out=np.full(len(calls),np.nan),where=calls>0))]:
            lo,hi=np.nanquantile(samples,[.025,.975]);out.append(dict(method=row.method,metric=metric,lower=lo,upper=hi))
    return pd.DataFrame(out)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    control_results().to_csv(OUT/"finite_controls.csv",index=False)
    d=simulate();points=operating_points(d)
    d.to_csv(OUT/"finite_trials.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    points.to_csv(OUT/"finite_operating_points.csv",index=False)
    cluster_intervals(d,points).to_csv(OUT/"finite_intervals.csv",index=False)
    print(points[(points.inputs=="all")&(points.scenario=="null and planted")&(points.budget==.05)].to_string(index=False))
