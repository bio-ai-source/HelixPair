"""Nested, training-spot-only calibration of the weight given to target-alone measurements."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from gcpbm import D,I,TF,features,intervals,ridge_predict

WEIGHTS=np.arange(21)/20

def individual_spots(raw,design,tf,rep):
    single=tf+"_only";other=TF[1-TF.index(tf)];mixed=tf+"_"+other
    raw=raw[(raw.rep==rep)&raw.Name.isin(design.index)].copy()
    raw["target_variant"]=raw.Name.map(design[other+"_KO"])
    sel=raw[raw.type.eq("wt")|raw.type.eq(raw.target_variant)].copy()
    sel["status"]=np.where(sel.type.eq("wt"),"wt","ko")
    delta=np.log(sel.set_index(["Name","ori","status"])[[single,mixed]]).unstack("status")
    h=delta[mixed,"wt"]-delta[mixed,"ko"];m=delta[single,"wt"]-delta[single,"ko"]
    return pd.DataFrame(dict(m=m,h=h,s=h-m)).groupby("Name").mean().loc[design.index]

def fit_weight(x,design,outer,spota,spotb):
    records=[]
    outer_training=design.fold.ne(outer).to_numpy()
    for inner in sorted(set(design.fold)-{outer}):
        val=design.fold.eq(inner).to_numpy()
        tr=outer_training&~val
        assert set(design.component[tr]).isdisjoint(design.component[val])
        for one,two in [(spota,spotb),(spotb,spota)]:
            pred,_=ridge_predict(x,one[["h","s"]].to_numpy(),design,tr,val)
            anchor=pred[:,0]-one.m.to_numpy()[val]
            blended=pred[:,1,None]+(anchor-pred[:,1])[:,None]*WEIGHTS
            loss=np.abs(blended-two.s.to_numpy()[val,None])
            frame=pd.DataFrame(loss,columns=WEIGHTS);frame["component"]=design.component[val].to_numpy()
            records.append(frame)
    costs=pd.concat(records).groupby("component").mean().mean()
    return float(costs.idxmin()),costs

def balanced_metrics(f,cols):
    group=f.component
    weight=1/group.map(group.value_counts()).to_numpy()
    obs=f.observed.to_numpy();neg=obs< -1e-12;pos=obs>1e-12
    rows=[]
    groups=sorted(group.unique());iid=pd.Categorical(group,categories=groups).codes
    rng=np.random.default_rng(12783);draw=rng.multinomial(len(groups),np.ones(len(groups))/len(groups),size=5000)
    def ratio(src,den):
        num=np.bincount(iid,weights=src,minlength=len(groups));counts=np.bincount(iid,weights=den,minlength=len(groups))
        return num.sum()/counts.sum(),(draw@num)/(draw@counts)
    for m in cols:
        v=f[m].to_numpy();half=np.abs(v)<=1e-12
        ps,pv=ratio(weight*pos*np.where(half,.5,v>0),weight*pos)
        ns,nv=ratio(weight*neg*np.where(half,.5,v<0),weight*neg)
        lo,hi=np.quantile((pv+nv)/2,[.025,.975])
        rows.append(dict(method=m,balanced_accuracy=(ps+ns)/2,positive_recall=ps,negative_recall=ns,
                         lower=lo,upper=hi,positive_fraction=np.average(pos,weights=weight)))
    return rows

def main():
    design=pd.read_csv(D/"gc_design.csv").set_index("Name")
    reference=pd.read_csv(D/"gc_predictions.csv.gz")
    raw=pd.read_csv(I/"gcpbm_spots.csv.gz")
    scores=[];cal=[];metrics=[];balanced=[];preds=[]
    techniques=["direct_response","anchored","adaptive","train_mean_response"]
    for tf in TF:
        x=features(design,tf)
        for split,reps in [("A_to_B",["r1","r2"]),("B_to_A",["r3","r4"])]:
            a,b=[individual_spots(raw,design,tf,r) for r in reps]
            f=reference[(reference.tf==tf)&(reference.split==split)].set_index("Name").loc[design.index].copy()
            for outer in range(5):
                weight,costs=fit_weight(x,design,outer,a,b)
                m=f.fold.eq(outer)
                f.loc[m,"adaptive"]=f.loc[m,"direct_response"]+weight*(f.loc[m,"anchored"]-f.loc[m,"direct_response"])
                f.loc[m,"weight"]=weight
                cal.append(dict(tf=tf,split=split,fold=outer,weight=weight,inner_MAE=costs.min(),
                                outer_test_components=design.component[m].nunique(),training_components=design.component[~m].nunique()))
                scores.extend(dict(tf=tf,split=split,fold=outer,weight=w,inner_MAE=v) for w,v in costs.items())
            preds.append(f.reset_index())
            met=pd.DataFrame({m:(f[m]-f.observed).abs() for m in techniques})
            for m in ["anchored","direct_response","train_mean_response"]:met["adaptive_minus_"+m]=met.adaptive-met[m]
            g=met.groupby(f.component).mean();lo,hi=intervals(g.to_numpy())
            for i,m in enumerate(g.columns):
                metrics.append(dict(tf=tf,split=split,method=m,mae_or_difference=g[m].mean(),lower=lo[i],upper=hi[i]))
            balanced.extend(dict(tf=tf,split=split,**q) for q in balanced_metrics(f,techniques))
    pd.DataFrame(scores).to_csv(D/"gc_calibration_inner.csv",index=False)
    pd.DataFrame(cal).to_csv(D/"gc_calibration_weights.csv",index=False)
    pd.DataFrame(metrics).to_csv(D/"gc_calibration_results.csv",index=False)
    pd.DataFrame(balanced).to_csv(D/"gc_balanced_direction.csv",index=False)
    pd.concat(preds,ignore_index=True).to_csv(D/"gc_calibrated_predictions.csv.gz",index=False,compression={"method":"gzip","mtime":0})
if __name__=="__main__":
    with threadpool_limits(limits=2):main()
