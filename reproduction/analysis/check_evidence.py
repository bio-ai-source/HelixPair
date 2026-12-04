"""Independent numeric/identity checks for the published comparison tables."""
from itertools import combinations
from pathlib import Path
import gzip
import json
import numpy as np
import pandas as pd
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from chip_transport import geometry_patterns,reverse
from sox_tests import CAL,lineage

P=Path(__file__).resolve().parents[1]
O=P/"data/occupancy"
I=O/"inputs"

def molecular():
    counts=pd.read_csv(I/"sox_counts.csv.gz").set_index(["pair","rep","insert"])
    designs=pd.read_csv(I/"sox_design.csv")
    d=designs[designs.geometry_group.isin(["FF-1","FF0"])].set_index(["left_core","right_core","geometry_group"])
    b=pd.read_csv(O/"mutation_core_blocks.csv").query("offset==0.5 and minimum==50")
    err=[]
    for v in b.itertuples():
        total=mono=interaction=0.
        for factor,protein in [(1,"Sox2E46LK57EOct4"),(-1,"Sox2K57EOct4")]:
            for sign,bg in [(1,"FF-1"),(-1,"FF0")]:
                seq=d.loc[(v.left_core,v.right_core,bg),"insert"]
                row=counts.loc[(protein,v.rep,seq)]
                D,S,U,B=[row[k]+.5 for k in ["D","S","U","P"]]
                wt=factor*sign
                interaction+=wt*np.log(D*U/(S*B));total+=wt*np.log(D/U);mono+=wt*np.log(S*B/U**2)
        err.extend([abs(v.interaction-interaction),abs(v.total-total),abs(v.monomers-mono)])
    assert max(err)<1e-10 and len(b)==8
    return max(err)

def predictions():
    design=pd.read_csv(I/"sox_design.csv"); seq=design["insert"].tolist()
    x=np.array([list(s) for s in seq])
    one=(x[:,:,None]==np.array(list("ACGT"))).astype(float)
    feat=np.column_stack([one.reshape(len(seq),-1),
             *[(one[:,i,:,None]*one[:,j,None,:]).reshape(len(seq),16) for i,j in combinations(range(21),2)],
             (design.spacer+1)/7,design.orientation.str[0].eq("R"),design.orientation.str[1].eq("R"),
             design.left_start/57,design.right_start/57])
    raw=pd.read_csv(I/"sox_counts.csv.gz").merge(design[["insert","geometry_group"]],on="insert")
    raw["lineage"]=raw.pair.map(lineage)
    D,S,U,B=[raw[k]+.5 for k in ["D","S","U","P"]]
    raw["h"]=np.log(D/U);raw["m"]=np.log(S*B/U**2);raw["s"]=np.log(D*U/(S*B))
    raw["eligible"]=raw[["D","S","U","P"]].min(axis=1).ge(50)
    edges=pd.read_csv(O/"transfer_edges.csv.gz")
    dif=[];checked=0
    for lin in sorted(raw.lineage.unique()):
        for geometry in ["FF6","FF0"]:
            train=raw[(raw.rep==1)&(raw.lineage!=lin)&(raw.geometry_group!=geometry)&raw.eligible].copy()
            by=train.pivot(index="insert",columns="pair",values="h").dropna().index
            ref=[CAL] if CAL in by else by
            anchor=train[train["insert"].isin(ref)].groupby("pair")[["h","m"]].mean()
            for m in ["h","m"]:train[m]-=train.pair.map(anchor[m])
            y=train.groupby("insert")[["h","m"]].mean()
            tr=[seq.index(i) for i in y.index];test=design.index[design.geometry_group.eq(geometry)].to_numpy()
            mu=feat[tr].mean(axis=0);xt=feat[tr]-mu;yt=y.to_numpy()-y.mean().to_numpy()
            pw=xt.T@solve(xt@xt.T+np.eye(len(xt)),yt,assume_a="pos")
            f=pd.DataFrame((feat[test]-mu)@pw+y.mean().to_numpy(),index=design.loc[test,"insert"],columns=["h","m"])
            for e in edges[(edges.lineage==lin)&(edges.bg==geometry)].itertuples():
                row=f.loc[e.target]-f.loc[e.source];dif.extend([abs(row.h-e.donor_total),abs(row.h-row.m-e.donor_residual)]);checked+=1
    # Verify every R2 label, R1 target monomer difference and the group weighting.
    r1=raw[raw.rep==1].set_index(["pair","insert"]);r2=raw[raw.rep==2].set_index(["pair","insert"])
    a=pd.MultiIndex.from_frame(edges[["pair","source"]]);b=pd.MultiIndex.from_frame(edges[["pair","target"]])
    dif.extend(np.abs(edges.obs-(r2.loc[b,"s"].to_numpy()-r2.loc[a,"s"].to_numpy())))
    dif.extend(np.abs(edges.anchor_only-(r1.loc[a,"m"].to_numpy()-r1.loc[b,"m"].to_numpy())))
    scores=pd.read_csv(O/"transfer_metrics.csv").query("lineage=='all' and metric=='direction' and subset=='all'").set_index("predictor")
    evals=edges[edges.target_r2_eligible&edges.anchor_r1_eligible].copy()
    for m in ["donor_total","donor_residual","target_anchored","anchor_only"]:
        evals["acc"]=np.where((evals[m].abs()<1e-12)|(evals.obs.abs()<1e-12),.5,np.sign(evals[m])==np.sign(evals.obs))
        avg=evals.groupby(["lineage","pair","bg"]).acc.mean().groupby(["lineage","pair"]).mean().groupby("lineage").mean().mean()
        dif.append(abs(avg-scores.at[m,"estimate"]))
    assert max(dif)<1e-9 and len(evals)==4559
    return checked,float(max(dif))

def cellular():
    loc=pd.read_csv(O/"chip_loci.csv.gz");a=loc[loc.layout.eq("primary")].set_index(["chrom","mid"])
    matches=pd.read_csv(O/"chip_pairs.csv.gz").query("layout=='primary' and precision=='primary'")
    p=pd.MultiIndex.from_frame(matches[["chrom","erg_mid"]]);n=pd.MultiIndex.from_frame(matches[["chrom","control_mid"]])
    assert len(set(p)&set(n))==0 and matches.shape[0]==7038
    z=pd.read_csv(O/"chip_estimates.csv").query("layout=='primary' and precision=='primary' and endpoint=='retention'").iloc[0]
    assert abs(z.difference-(a.loc[p,"retention"].mean()-a.loc[n,"retention"].mean()))<1e-10
    for gsm,col in [("GSM2612457","erg"),*[(f"GSM{k}",f"GSM{k}") for k in range(2537234,2537237)]]:
        f=I/(gsm+".bed.gz")
        table=pd.read_csv(f,header=0 if col=="erg" else None,sep="\t",usecols=[0,1,2]);table.columns=["chrom","start","end"]
        for chrom,d in a.reset_index().groupby("chrom"):
            peak=table[table.chrom.eq(chrom)]
            starts=np.sort(peak.start);ends=np.sort(peak.end)
            overlaps=np.searchsorted(starts,d.mid+201,side="left")-np.searchsorted(ends,d.mid-200,side="right")
            assert np.array_equal(overlaps>0,d[col].astype(bool))
    s=pd.read_csv(I/"hg19_windows.csv.gz").set_index(["chrom","mid"]).loc[a.index,"seq"]
    motif=geometry_patterns()["preferred"]
    correct="A"*17+"CGTAAA"+"A"*7+"TCCGGT"+"T"*15
    assert motif.search(correct) and motif.search(reverse(correct))
    assert not motif.search(correct[:24]+correct[25:])
    def preferred(seq):
        for strand in [seq,reverse(seq)]:
            pos=strand.find("CGTAAA")
            while pos>=0:
                if strand[pos+13:pos+19]=="TCCGGT":return True
                pos=strand.find("CGTAAA",pos+1)
        return False
    assert np.array_equal(s.map(preferred),a.preferred)
    return len(a),len(matches),int(a.preferred.sum())

def main():
    with threadpool_limits(limits=2):
        m=molecular();n,df=predictions();cells,pairs,pref=cellular()
    print(json.dumps(dict(max_raw_contrast_error=m,direct_feature_test_folds=8,independent_ridge_edges=n,
                          max_forecast_or_metric_error=df,genomic_loci_checked=cells,matched_pairs=pairs,
                          preferred_exact_windows=pref),indent=2))
if __name__=="__main__":main()
