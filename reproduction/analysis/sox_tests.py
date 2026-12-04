"""Repeat-specific molecular contrasts and crossed held-out protein/geometry transfer."""
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

PKG=Path(__file__).resolve().parents[1]
OUT=PKG/"data/occupancy"
CAL="CATTGTTGGCGGCATGCTAAT"
SINGLE="Sox2K57EOct4"
DOUBLE="Sox2E46LK57EOct4"
SEED=12017
BOOT=5000

def lineage(pair):
    return "Sox2" if pair.startswith("Sox2") else pair.removesuffix("Oct4")

def read_inputs(offset=.5):
    x=pd.read_csv(OUT/"inputs/sox_counts.csv.gz")
    design=pd.read_csv(OUT/"inputs/sox_design.csv")
    x=x.merge(design,on="insert",validate="many_to_one")
    x["lineage"]=x.pair.map(lineage)
    log=np.log(x[["U","S","P","D"]]+offset)
    x["total"]=log.D-log.U
    x["monomers"]=log.S+log.P-2*log.U
    x["interaction"]=log.D+log.U-log.S-log.P
    np.testing.assert_allclose(x.total-x.monomers,x.interaction,atol=1e-12)
    x["min4"]=x[["U","S","P","D"]].min(axis=1)
    x["min3"]=x[["U","S","P"]].min(axis=1)
    return x,design

def mechanism(x,threshold,offset):
    sub=x[x.pair.isin([DOUBLE,SINGLE]) & x.rep.isin([1,2]) &
          x.geometry_group.isin(["FF-1","FF0"]) & x.min4.ge(threshold)]
    changes=[]
    for cores,d in sub.groupby(["left_core","right_core"]):
        if len(d)!=8:continue
        assert not d.duplicated(["rep","pair","geometry_group"]).any()
        a=d.set_index(["rep","pair","geometry_group"])
        for rep in [1,2]:
            row=dict(minimum=threshold,offset=offset,rep=rep,left_core=cores[0],right_core=cores[1])
            for m in ["total","monomers","interaction"]:
                v=a[m]
                changes_by_construct={p:v[rep,p,"FF-1"]-v[rep,p,"FF0"] for p in (SINGLE,DOUBLE)}
                row[m]=changes_by_construct[DOUBLE]-changes_by_construct[SINGLE]
                if m=="interaction":
                    row["single_C_minus_K"]=changes_by_construct[SINGLE]
                    row["double_C_minus_K"]=changes_by_construct[DOUBLE]
            changes.append(row)
    return changes

def kernel(design):
    # The model features include all positional 1-base and 2-base indicators. Their
    # dot product counts matching positions plus matching position pairs.
    a=np.array([list(s) for s in design["insert"]])
    same=(a[:,None,:]==a[None,:,:]).sum(axis=2)
    g=np.column_stack([(design.spacer+1)/7,design.orientation.str[0].eq("R"),
                      design.orientation.str[1].eq("R"),design.left_start/57,design.right_start/57])
    return same+same*(same-1)/2+g@g.T

def one_base_edges(design):
    rows=[]
    for bg,g in design.groupby("geometry_group"):
        for i,j in combinations(sorted(g.index),2):
            a,b=design.at[i,"insert"],design.at[j,"insert"]
            if sum(x!=y for x,y in zip(a,b))==1:rows.append((bg,i,j))
    return pd.DataFrame(rows,columns=["bg","i","j"])

def predict(x,design):
    k=kernel(design)
    edge=one_base_edges(design)
    r1=x[x.rep.eq(1)].copy()
    measures=["total","monomers"]
    predictions=[];folds=[]
    for lin in sorted(r1.lineage.unique()):
        donors=r1[r1.lineage.ne(lin)&r1.min4.ge(50)]
        targets=r1[r1.lineage.eq(lin)].pair.unique()
        for bg,e in edge.groupby("bg"):
            te=design.index[design.geometry_group.eq(bg)].to_numpy()
            blocked=set(design.loc[te,"insert"])
            training=donors[donors.geometry_group.ne(bg)&~donors["insert"].isin(blocked)].copy()
            assert not set(training.pair)&set(targets) and not set(training["insert"])&blocked
            n_donors=training.pair.nunique()
            common=training.groupby("insert").pair.nunique()
            anchors=[CAL] if common.get(CAL,0)==n_donors else common.index[common.eq(n_donors)].tolist()
            assert anchors and not set(anchors)&blocked
            shifts=training[training["insert"].isin(anchors)].groupby("pair")[measures].mean()
            for m in measures:training[m]=training[m]-training.pair.map(shifts[m])
            avg=training.groupby("insert")[measures].mean()
            tr=design.index[design["insert"].isin(avg.index)].to_numpy()
            y=avg.loc[design.loc[tr,"insert"]].to_numpy()
            kk=k[np.ix_(tr,tr)];kt=k[np.ix_(te,tr)]
            ck=kk-kk.mean(0)-kk.mean(1)[:,None]+kk.mean()
            ct=kt-kk.mean(0)-kt.mean(1)[:,None]+kk.mean()
            pred=ct@solve(ck+np.eye(len(tr)),y-y.mean(0),assume_a="pos")+y.mean(0)
            v=pd.DataFrame(pred,index=te,columns=measures)
            folds.append(dict(lineage=lin,bg=bg,train_rows=len(training),training_inserts=len(tr),test_inserts=len(te),
                              donors="|".join(sorted(training.pair.unique())),targets="|".join(sorted(targets)),
                              calibration_inserts=len(anchors),shared_calibration_test_inserts=0,shared_inserts=0,shared_lineages=0))
            for p in targets:
                r2=x[x.pair.eq(p)&x.rep.eq(2)].set_index("insert").loc[design["insert"]].reset_index()
                a=r1[r1.pair.eq(p)].set_index("insert").loc[design["insert"]].reset_index()
                for j in e.itertuples(index=False):
                    i,t=j.i,j.j
                    ok_target=min(r2.at[i,"min4"],r2.at[t,"min4"])>=50
                    ok_anchor=min(a.at[i,"min3"],a.at[t,"min3"])>=50
                    dh=v.at[t,"total"]-v.at[i,"total"]
                    dm=v.at[t,"monomers"]-v.at[i,"monomers"]
                    target_m=a.at[t,"monomers"]-a.at[i,"monomers"]
                    obs=r2.at[t,"interaction"]-r2.at[i,"interaction"]
                    predictions.append(dict(pair=p,lineage=lin,bg=bg,source=design.at[i,"insert"],target=design.at[t,"insert"],
                                            target_r2_eligible=ok_target,anchor_r1_eligible=ok_anchor,obs=obs,
                                            donor_residual=dh-dm,donor_total=dh,target_anchored=dh-target_m,
                                            anchor_only=-target_m))
    pd.DataFrame(folds).to_csv(OUT/"transfer_folds.csv",index=False)
    frame=pd.DataFrame(predictions)
    frame.to_csv(OUT/"transfer_edges.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    return frame

def transfer_metrics(frame):
    cols=["donor_residual","donor_total","target_anchored","anchor_only"]
    quantities=cols+["anchored_minus_residual","anchored_minus_total","anchored_minus_anchor_only"]
    outputs=[]
    for name,threshold in [("all",0),("abs_ge_0.1",.1)]:
        g=frame[frame.target_r2_eligible&frame.anchor_r1_eligible&frame.obs.abs().ge(threshold)].copy()
        for metric in ["direction","mae"]:
            for col in cols:
                v=g[col];o=g.obs
                g[col+"_score"]= (np.where((abs(v)<1e-12)|(abs(o)<1e-12),.5,(v*o>0).astype(float))
                                     if metric=="direction" else (v-o).abs())
            for comp,base in [("anchored_minus_residual","donor_residual"),("anchored_minus_total","donor_total"),
                              ("anchored_minus_anchor_only","anchor_only")]:
                g[comp+"_score"]=g.target_anchored_score-g[base+"_score"]
            scorecols=[m+"_score" for m in quantities]
            cells=g.groupby(["lineage","pair","bg"])[scorecols].mean()
            # Draw shared geometry weights once in each bootstrap replicate.
            bgs=sorted(g.bg.unique());weights=np.random.default_rng(SEED).multinomial(len(bgs),np.ones(len(bgs))/len(bgs),size=BOOT)
            lin_boot={};lin_mean={}
            for lin,lc in cells.groupby(level="lineage"):
                vec=[];ests=[]
                for _,pc in lc.groupby(level="pair"):
                    a=pc.droplevel(["pair","lineage"]).reindex(bgs).to_numpy()
                    valid=np.isfinite(a[:,0]); weightsum=weights[:,valid].sum(1)
                    vec.append(np.divide(weights[:,valid]@a[valid],weightsum[:,None],
                                         out=np.full((BOOT,len(quantities)),np.nan),where=weightsum[:,None]>0))
                    ests.append(a[valid].mean(0))
                lin_boot[lin]=np.mean(vec,axis=0);lin_mean[lin]=np.mean(ests,axis=0)
            for level in [*lin_mean,"all"]:
                z=g if level=="all" else g[g.lineage.eq(level)]
                b=np.mean(list(lin_boot.values()),axis=0) if level=="all" else lin_boot[level]
                estimate=np.mean(list(lin_mean.values()),axis=0) if level=="all" else lin_mean[level]
                for i,col in enumerate(quantities):
                    lo,hi=np.nanquantile(b[:,i],[.025,.975])
                    leave=[np.mean([v[i] for k,v in lin_mean.items() if k!=missing]) for missing in lin_mean] if level=="all" else [np.nan]
                    outputs.append(dict(subset=name,metric=metric,predictor=col,lineage=level,estimate=estimate[i],lower=lo,upper=hi,
                                        min_leave_lineage=min(leave),max_leave_lineage=max(leave),edges=len(z),geometries=z.bg.nunique(),conditions=z.pair.nunique()))
    pd.DataFrame(outputs).to_csv(OUT/"transfer_metrics.csv",index=False)

def emsa(x):
    bench=pd.read_csv(OUT/"inputs/ng_emsa.csv")
    rows=[]
    for (panel,pair),g in bench.groupby(["panel","pair"]):
        ng=g.assign(geom=g.geometry.str.replace("Nanog_","",regex=False)).set_index("geom")
        ref=np.log(ng.at["compressed","mean_omega"]/ng.at["canonical","mean_omega"])
        for rep in [1,2]:
            d=x[x.pair.eq(pair)&x.rep.eq(rep)&x.min4.ge(50)&x.geometry_group.isin(["FF-1","FF0"])]
            q=d.pivot(index=["left_core","right_core"],columns="geometry_group",values="interaction").dropna()
            delta=q["FF-1"]-q["FF0"]
            rows.append(dict(panel=panel,pair=pair,rep=rep,blocks=len(q),coop_log_ratio=delta.mean(),
                             external_log_ratio=ref,agreement=bool(np.sign(delta.mean())==np.sign(ref)) if len(q) else np.nan,
                             emsa_compressed_n=ng.at["compressed","n"],emsa_canonical_n=ng.at["canonical","n"]))
    pd.DataFrame(rows).to_csv(OUT/"emsa_transport.csv",index=False)

def main():
    with threadpool_limits(limits=2):
        x,design=read_inputs()
        # For zero-offset sensitivity, evaluate log only on rows with all counts positive.
        raw=x.copy()
        for threshold in [10,50]:
            assert raw.loc[raw.min4.ge(threshold),["U","S","P","D"]].gt(0).all().all()
        l=np.log(raw[["U","S","P","D"]].clip(lower=1))
        raw["total"]=l.D-l.U;raw["monomers"]=l.S+l.P-2*l.U;raw["interaction"]=l.D+l.U-l.S-l.P
        rows=[]
        for threshold in [50,10]:
            for off,data in [(.5,x),(0,raw)]:rows.extend(mechanism(data,threshold,off))
        blocks=pd.DataFrame(rows)
        blocks.to_csv(OUT/"mutation_core_blocks.csv",index=False)
        summaries=[]
        for (th,off,rep),d in blocks.groupby(["minimum","offset","rep"]):
            for m in ["total","monomers","interaction"]:
                a=d[m].to_numpy();rng=np.random.default_rng(SEED)
                lo,hi=np.quantile(rng.choice(a,(BOOT,len(a))).mean(1),[.025,.975]) if len(a)>=3 else (np.nan,np.nan)
                loo=[np.delete(a,i).mean() for i in range(len(a))] if len(a)>1 else [np.nan]
                summaries.append(dict(minimum=th,offset=off,rep=rep,component=m,blocks=len(a),estimate=a.mean(),lower=lo,upper=hi,
                                      min_leave_one=min(loo),max_leave_one=max(loo),positive_blocks=int((a>0).sum())))
        pd.DataFrame(summaries).to_csv(OUT/"mutation_summary.csv",index=False)
        emsa(x)
        transfer_metrics(predict(x,design))
if __name__=="__main__":main()
