"""Partner/site contrasts for human ETS1–RUNX1 and prediction on withheld probe families."""
import json
from collections import defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

P=Path(__file__).resolve().parents[1];D=P/"data/transfer";I=D/"inputs"
CHAMBERS=["ETS1_only","ETS1_RUNX1","RUNX1_only","RUNX1_ETS1"]
TF=["ETS1","RUNX1"];SEED=12783;B=5000
def rc(s):return s.translate(str.maketrans("ACGT","TGCA"))[::-1]
def canon(s):return min(s,rc(s))

class Sites:
    """Sequence-only Kompas calls, following the deposited alignment and repository implementation."""
    def __init__(self,tf):
        self.start,self.end,self.center=(11,15,12) if tf=="ETS1" else (12,17,14)
        data=pd.read_csv(I/(tf.title()+"_kmer_alignment.txt"),sep="\t")
        sel=data.Escore.gt(.38)&data.kposition.isin(range(self.end-9,self.start+2))
        self.kpos=dict(zip(data.loc[sel,"kmer"],data.loc[sel,"kposition"]))
    @lru_cache(maxsize=None)
    def call(self,dna):
        out=set();width=self.end-self.start
        for strand,s in [("+",dna),("-",rc(dna))]:
            positions=[self.kpos.get(s[i:i+8],0) for i in range(len(s)-7)]
            begin=0
            for stop in range(1,len(positions)+1):
                if stop<len(positions) and positions[stop]==positions[stop-1]+1:continue
                if stop-begin>=2:
                    mid=self.center-positions[begin]+begin
                    if strand=="-":mid=len(s)-mid-1
                    start=mid-(1 if width==4 and strand=="+" else 2)
                    out.add((start,width,strand,mid))
                begin=stop
        return tuple(sorted(out))

def pair_roles(probes,callers):
    wild=[m.call(probes["wt"]) for m in callers]
    if any(len(s)!=1 for s in wild):return None,"WT site count"
    roles={}
    for kind in ["m1","m2"]:
        a=[m.call(probes[kind]) for m in callers]
        if not a[0] and a[1]==wild[1]:roles["ETS1_KO"]=kind
        elif not a[1] and a[0]==wild[0]:roles["RUNX1_KO"]=kind
    if len(roles)!=2:return None,"single-mutant site specificity"
    if any(m.call(probes["m3"]) for m in callers):return None,"residual site in double mutant"
    union=[]
    for a,b,c in zip(probes["wt"],probes["m1"],probes["m2"]):
        changes={v for v in [b,c] if v!=a}
        if len(changes)>1:return None,"incompatible component edits"
        union.append(next(iter(changes),a))
    if "".join(union)!=probes["m3"]:return None,"double mutant differs from edit union"
    return (roles,[a[0] for a in wild]),None

def cohort(t):
    calls=[Sites(q) for q in TF];audit=[];accepted=[]
    for name,g in t.groupby("Name"):
        reason="eligible";dna=g[["type","ori","Sequence"]].drop_duplicates()
        assert not dna.duplicated(["type","ori"]).any()
        piv=dna.pivot(index="type",columns="ori",values="Sequence").reindex(index=["wt","m1","m2","m3"],columns=["o1","o2"])
        if piv.isna().any().any():reason="incomplete mutation/orientation design"
        elif not piv.o1.map(rc).eq(piv.o2).all():reason="orientations are not reverse complements"
        else:
            res,msg=pair_roles(piv.o1.to_dict(),calls)
            if res is None:reason=msg
            else:
                res2,_=pair_roles(piv.o2.to_dict(),calls)
                if res2 is None or res2[0]!=res[0]:reason="reverse orientation site identity"
                elif len(g)!=30 or not g.groupby(["type","ori"]).rep.apply(
                        lambda spots: set(spots)==({"r1","r2","r3"} if spots.name[0]=="m3" else {"r1","r2","r3","r4"})).all():reason="missing printed spot"
                elif not np.isfinite(g[CHAMBERS].to_numpy()).all() or (g[CHAMBERS]<=0).any().any():reason="nonpositive or unavailable intensity"
                else:
                    roles,wt=res
                    v=dict(Name=name,**{k:piv.at[k,"o1"] for k in ["wt","m1","m2","m3"]},**roles)
                    for key,site in zip(["ets","runx"],wt):v[key+"_start"],v[key+"_width"],v[key+"_strand"],_=site
                    accepted.append(v)
        audit.append(dict(Name=name,eligible=reason=="eligible",reason=reason))
    pd.DataFrame(audit).to_csv(D/"gc_cohort_audit.csv",index=False)
    return pd.DataFrame(accepted).set_index("Name")

def families(a):
    names=sorted(a.index);parent={n:n for n in names}
    def find(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]];x=parent[x]
        return x
    def join(a,b):
        aa,bb=sorted([find(a),find(b)])
        if aa!=bb:parent[bb]=aa
    seen={};candidates=defaultdict(list)
    for n,row in a.iterrows():
        for s in set(row[["wt","m1","m2","m3"]]):
            for i in range(len(s)-23):
                k=canon(s[i:i+24])
                if k in seen:join(n,seen[k])
                else:seen[k]=n
        # At most two mismatches leave at least one identical 12-mer partition.
        pairs=set()
        for s in [row.wt,rc(row.wt)]:
            for i in (0,12,24):pairs.update(candidates[i,s[i:i+12]])
        for q in pairs:
            other=a.at[q,"wt"]
            if any(sum(x!=y for x,y in zip(s,other))<=2 for s in [row.wt,rc(row.wt)]):join(n,q)
        for i in (0,12,24):candidates[i,row.wt[i:i+12]].append(n)
    comp={n:find(n) for n in names}
    sizes=pd.Series(comp).value_counts();loads=np.zeros(5,dtype=int);fold={}
    tie_order = json.loads((I / "component_order.json").read_text())
    rank = {group: i for i, group in enumerate(tie_order)}
    order = sorted(sizes.index, key=lambda group: (-sizes[group], rank[group]))
    for group in order:
        k=int(np.argmin(loads));fold[group]=k;loads[k]+=sizes[group]
    a["component"]=a.index.map(comp);a["fold"]=a.component.map(fold)
    return a

def collect(t,design):
    rows=[]
    for batch,reps in [("common_three",["r1","r2","r3"]),("all_printed",["r1","r2","r3","r4"]),("A",["r1","r2"]),("B",["r3","r4"])]:
        d=t[t.Name.isin(design.index)&t.rep.isin(reps)]
        vals=np.log(d.groupby(["Name","ori","type"])[CHAMBERS].median())
        for n,r in design.iterrows():
            measures=vals.loc[n]
            for i,tf in enumerate(TF):
                partner=TF[1-i];single=tf+"_only";mix=tf+"_"+partner
                for orient in ["o1","o2"]:
                    z=measures.loc[orient]
                    g=z[mix]-z[single]
                    target_ko=r[tf+"_KO"];partner_ko=r[partner+"_KO"]
                    h=z.at["wt",mix]-z.at[partner_ko,mix]
                    m=z.at["wt",single]-z.at[partner_ko,single]
                    effect=g["wt"]-g[partner_ko]
                    residual=g[target_ko]-g["m3"] if batch in ("common_three","all_printed") else np.nan
                    assert np.isclose(h-m,effect,atol=1e-12)
                    rows.append(dict(Name=n,component=r.component,fold=r.fold,tf=tf,spots=batch,ori=orient,
                                     mixed=h,alone=m,partner_effect=effect,target_absent=residual,
                                     both_sites=effect-residual,own_mutation_alone=z.at["wt",single]-z.at[target_ko,single]))
    return pd.DataFrame(rows)

K3=sorted({canon("".join(x)) for x in product("ACGT",repeat=3)})
@lru_cache(maxsize=None)
def k3(s):
    v=defaultdict(int)
    for i in range(len(s)-2):v[canon(s[i:i+3])]+=1
    return np.array([v[k] for k in K3],dtype=float)

def features(design,tf):
    rows=[]
    for _,r in design.iterrows():
        other="RUNX1" if tf=="ETS1" else "ETS1"
        mut=r[r[other+"_KO"]];w=k3(r.wt);delta=w-k3(mut)
        if r.ets_start<=r.runx_start:gap=r.runx_start-r.ets_start-r.ets_width
        else:gap=r.ets_start-r.runx_start-r.runx_width
        order=(r.ets_start<=r.runx_start)==(r.ets_strand=="+")
        rows.append(np.r_[w,delta,sum(a!=b for a,b in zip(r.wt,mut)),gap,r.ets_strand==r.runx_strand,order])
    return np.stack(rows)

def ridge_predict(x,y,design,train,test):
    groups=design.component[train]
    w=1/groups.map(groups.value_counts()).to_numpy()
    w/=w.mean()
    mu=np.average(x[train],axis=0,weights=w)
    std=np.sqrt(np.average((x[train]-mu)**2,axis=0,weights=w))
    std[std<1e-12]=1
    xx=(x[train]-mu)/std;my=np.average(y[train],axis=0,weights=w)
    beta=solve(xx.T@(w[:,None]*xx)+np.eye(xx.shape[1]),xx.T@(w[:,None]*(y[train]-my)),assume_a="pos")
    return (x[test]-mu)/std@beta+my,my

def predictions(contrasts,design):
    av=contrasts.groupby(["tf","spots","Name"])[["mixed","alone","partner_effect"]].mean()
    rows=[]
    for tf in TF:
        x=features(design,tf)
        for trainrep,testrep in [("A","B"),("B","A")]:
            a=av.loc[tf,trainrep].loc[design.index];b=av.loc[tf,testrep].loc[design.index]
            y=a[["mixed","partner_effect"]].to_numpy()
            for k in range(5):
                test=design.fold.eq(k).to_numpy();train=~test
                assert not set(design.component[train])&set(design.component[test])
                pred,my=ridge_predict(x,y,design,train,test)
                for (n,group),(h,eff) in zip(design[test].component.items(),pred):
                    anchor=a.at[n,"alone"];obs=b.at[n,"partner_effect"]
                    rows.append(dict(tf=tf,split=trainrep+"_to_"+testrep,Name=n,component=group,fold=k,observed=obs,
                                     direct_response=eff,mixed_model=h,target_alone=-anchor,anchored=h-anchor,
                                     train_mean_response=my[1]))
    return pd.DataFrame(rows)

def intervals(arr):
    arr=np.asarray(arr);rng=np.random.default_rng(SEED)
    w=rng.multinomial(len(arr),np.ones(len(arr))/len(arr),size=B)
    draws=w@arr/len(arr)
    return np.quantile(draws,[.025,.975],axis=0)

def summaries(c,p):
    rows=[];measures=["partner_effect","target_absent","both_sites","own_mutation_alone"]
    for layout in ["all_printed","common_three"]:
        grouped=c[c.spots.eq(layout)].groupby(["tf","component"])[measures].mean()
        for tf in TF:
            g=grouped.loc[tf];lo,hi=intervals(g.to_numpy())
            for i,k in enumerate(measures):
                rows.append(dict(tf=tf,technical_set=layout,metric=k,estimate=g[k].mean(),lower=lo[i],upper=hi[i],components=len(g),
                                 fraction_positive=(g[k]>0).mean()))
    pd.DataFrame(rows).to_csv(D/"gc_factorial.csv",index=False)
    corr=[]
    def rho(a,b):
        ra=rankdata(a);rb=rankdata(b);return np.corrcoef(ra,rb)[0,1]
    for v in ["partner_effect","both_sites"]:
        wide=c[c.spots.eq("common_three")].groupby(["ori","tf","component"])[v].mean()
        for label,ori_a,ori_b in [("mean","all","all"),("o1_to_o2","o1","o2"),("o2_to_o1","o2","o1")]:
            if ori_a=="all":a=grouped.loc["ETS1",v];b=grouped.loc["RUNX1",v]
            else:a=wide.loc[ori_a,"ETS1"];b=wide.loc[ori_b,"RUNX1"]
            b=b.loc[a.index].to_numpy();a=a.to_numpy();rng=np.random.default_rng(SEED);samples=[]
            for _ in range(B):
                idx=rng.integers(len(a),size=len(a));samples.append(rho(a[idx],b[idx]))
            lo,hi=np.nanquantile(samples,[.025,.975])
            corr.append(dict(endpoint=v,orientations=label,spearman=rho(a,b),lower=lo,upper=hi,components=len(a)))
    pd.DataFrame(corr).to_csv(D/"gc_reciprocal.csv",index=False)
    methods=["direct_response","mixed_model","target_alone","anchored","train_mean_response"]
    out=[]
    for (tf,split),f in p.groupby(["tf","split"]):
        for metric in ["direction","mae"]:
            z=pd.DataFrame(index=f.index)
            for m in methods:
                if metric=="direction":z[m]=np.where((f[m].abs()<1e-12)|(f.observed.abs()<1e-12),.5,f[m]*f.observed>0)
                else:z[m]=(f[m]-f.observed).abs()
            for m in ["direct_response","target_alone","mixed_model"]:z["anchored_minus_"+m]=z.anchored-z[m]
            g=z.groupby(f.component).mean();lo,hi=intervals(g.to_numpy())
            for i,m in enumerate(g.columns):
                out.append(dict(tf=tf,split=split,metric=metric,method=m,estimate=g[m].mean(),lower=lo[i],upper=hi[i],
                                parents=len(f),components=len(g)))
    pd.DataFrame(out).to_csv(D/"gc_prediction_metrics.csv",index=False)

def main():
    t=pd.read_csv(I/"gcpbm_spots.csv.gz")
    d=families(cohort(t)).sort_index();d.to_csv(D/"gc_design.csv")
    c=collect(t,d);c.to_csv(D/"gc_parent_contrasts.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pred=predictions(c,d);pred.to_csv(D/"gc_predictions.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    summaries(c,pred)
if __name__=="__main__":
    with threadpool_limits(limits=2):main()
