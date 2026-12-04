"""Frozen exact and one-substitution HOXB13/ERG geometries in independent VCaP data."""
import argparse
import gzip
import hashlib
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

P=Path(__file__).resolve().parents[1];D=P/"data/transfer";I=D/"inputs"
sys.path.insert(0,str(P/"analysis"))
from chip_transport import CHRS,Peaks,Reference,block_interval,make_loci,reverse

LEFT="CGTAAA";RIGHT="TCCGGT"
GEOMS=[("preferred",7,RIGHT),("gap5",5,RIGHT),("gap9",9,RIGHT),("flipped",7,reverse(RIGHT))]
def words(core):
    v={core:0}
    for i in range(len(core)):
        for base in "ACGT":
            if base!=core[i]:v[core[:i]+base+core[i+1:]]=1
    return v
LEFTS=words(LEFT);RIGHTS={w:words(w) for _,_,w in GEOMS}
SEARCH=re.compile("(?=(?:"+"|".join(LEFTS)+"))")
def scan(seq):
    hits=np.zeros((2,4),dtype=np.int16)
    for strand in [seq,reverse(seq)]:
        for m in SEARCH.finditer(strand):
            i=m.start();lm=LEFTS[strand[i:i+6]]
            for k,(_,gap,w) in enumerate(GEOMS):
                j=i+6+gap;rm=RIGHTS[w].get(strand[j:j+6],2)
                if lm+rm<=1:hits[lm+rm,k]+=1
    return hits.reshape(-1)

def load_peaks():
    records=pd.read_csv(I/"chip_sources.csv")
    peaks={}
    for r in records.itertuples():
        f=I/(r.srx+".bed.gz");data=gzip.decompress(f.read_bytes())
        assert hashlib.sha256(data).hexdigest()==r.uncompressed_sha256
        v=pd.read_csv(f,sep="\t",header=None,usecols=[0,1,2,6,9])
        v.columns=["chrom","start","end","signal","offset"]
        v=v[v.chrom.isin(CHRS)].copy()
        v["sample"]=r.srx;v["summit"]=np.where(v.offset>=0,v.start+v.offset,(v.start+v.end)//2)
        assert (v.end>v.start).all() and v.summit.ge(v.start).all() and v.summit.lt(v.end).all()
        peaks[r.srx]=Peaks(v)
    return records,peaks

def independent(genome):
    ids,peaks=load_peaks()
    a=make_loci(ids.loc[ids.factor.eq("HOXB13"),"srx"].tolist(),peaks)
    where=a[["chrom","mid"]].copy();source=I/"held_hg38_windows.csv.gz"
    if genome:
        ref=Reference(genome);where["seq"]=[ref.sequence(c,m-200,m+201) for c,m in where.itertuples(index=False)]
        ref.f.close();where.to_csv(source,index=False,compression={"method":"gzip","mtime":0})
    else:
        q=pd.read_csv(source);assert len(q)==len(where) and q.seq.str.len().eq(401).all()
        where=where.merge(q,on=["chrom","mid"],validate="one_to_one");assert len(q)==len(where)
    a=a.merge(where,on=["chrom","mid"],validate="one_to_one");assert a.seq.str.len().eq(401).all()
    a["gc"]=(a.seq.str.count("G")+a.seq.str.count("C"))/401
    for r in ids[ids.factor.eq("ERG")].itertuples():
        a["ERG_"+r.DHT]=[int(peaks[r.srx].hit(c,m-200,m+201)[0]) for c,m in a[["chrom","mid"]].itertuples(index=False)]
    return a
def discovery():
    d=pd.read_csv(P/"data/occupancy/chip_loci.csv.gz").query("layout=='primary'")
    w=pd.read_csv(P/"data/occupancy/inputs/hg19_windows.csv.gz")
    d=d.merge(w,on=["chrom","mid"],validate="one_to_one")
    assert len(d)==22838
    return d[["chrom","mid","control_support","strength","width","gc","seq","erg","retention"]].rename(columns={"erg":"ERG_hg19"})
def match(x):
    cols=["log_strength","log_width","gc"]
    sd=x[cols].std().replace(0,1);sd=sd.fillna(1)
    pairs=[]
    for _,g in x.groupby(["chrom","control_support"]):
        a=g[g.role.eq("preferred_only")].sort_values("mid");b=g[g.role.eq("other_only")].sort_values("mid")
        if a.empty or b.empty:continue
        dst=cdist(a[cols]/sd,b[cols]/sd,"sqeuclidean")
        ok=(np.abs(a.gc.to_numpy()[:,None]-b.gc.to_numpy())<=.10)&(np.abs(a.log_strength.to_numpy()[:,None]-b.log_strength.to_numpy())<=1)
        i,j=linear_sum_assignment(np.where(ok,dst,1e9))
        pairs.extend((a.index[u],b.index[v]) for u,v in zip(i,j) if ok[u,v])
    return pairs

def main(genome):
    assays={"control_hg19":discovery(),"independent_DHT":independent(genome)}
    cover=[];outcomes=[];matching=[];res=[];balance=[]
    hitcols=[f"n{tier}_{tag}" for tier in [0,1] for tag,_,_ in GEOMS]
    for cohort,a in assays.items():
        den_all=len(a);a=a[~a.seq.str.contains("[^ACGT]")].reset_index(drop=True)
        features=pd.DataFrame(np.stack([scan(s) for s in a.seq]),columns=hitcols)
        a=pd.concat([a.drop(columns="seq"),features],axis=1)
        a["cohort"]=cohort;a["log_strength"]=np.log2(a.strength);a["log_width"]=np.log2(a.width)
        ep=["ERG_hg19","retention"] if cohort=="control_hg19" else ["ERG_2h","ERG_0h","ERG_18h"]
        res.append(a)
        for tier in (0,1):
            x=a.copy();h=x[f"n{tier}_preferred"].gt(0)
            alt=x[[f"n{tier}_"+k for k,_,_ in GEOMS[1:]]].sum(axis=1).gt(0)
            x["role"]=np.select([h&alt,h,alt],["mixed","preferred_only","other_only"],default="neither")
            for role in ["preferred_only","other_only","mixed","neither"]:
                g=x[x.role.eq(role)]
                cover.append(dict(cohort=cohort,mismatches=tier,role=role,loci=len(g),eligible_windows=len(x),
                                  baseline_windows=den_all,discarded_ambiguous=den_all-len(x),
                                  **{k:(float(g[k].mean()) if len(g) else np.nan) for k in ep}))
            x=x[x.role.isin(["preferred_only","other_only"])]
            pairs=match(x)
            enough=min((x.role=="preferred_only").sum(),(x.role=="other_only").sum(),len(pairs))>=20
            pos=x.loc[[p[0] for p in pairs]].reset_index(drop=True);neg=x.loc[[p[1] for p in pairs]].reset_index(drop=True)
            for i in range(len(pairs)):
                matching.append(dict(cohort=cohort,mismatches=tier,chrom=pos.at[i,"chrom"],preferred_mid=pos.at[i,"mid"],other_mid=neg.at[i,"mid"]))
            for k in ["log_strength","log_width","gc","control_support"]:
                scale=x[k].std()
                diff=pos[k].mean()-neg[k].mean()
                balance.append(dict(cohort=cohort,mismatches=tier,covariate=k,matched_mean_difference=diff,
                                    standardized_difference=diff/scale if scale>0 else np.nan))
            for e in ep:
                if pairs:
                    aa=pos[e].astype(float);bb=neg[e].astype(float);delta=aa-bb
                    lo,hi=block_interval(delta,pos.chrom) if enough and pos.chrom.nunique()>1 else [np.nan,np.nan]
                    x1=aa.mean();x0=bb.mean()
                else:lo=hi=x1=x0=np.nan
                outcomes.append(dict(cohort=cohort,mismatches=tier,endpoint=e,pairs=len(pairs),chroms=pos.chrom.nunique(),
                                     adequate=bool(enough),preferred=x1,other=x0,difference=x1-x0,lower=lo,upper=hi))
    pd.DataFrame(cover).to_csv(D/"geometry_coverage.csv",index=False)
    pd.DataFrame(outcomes).to_csv(D/"geometry_estimates.csv",index=False)
    pd.DataFrame(balance).to_csv(D/"geometry_balance.csv",index=False)
    pd.DataFrame(matching,columns=["cohort","mismatches","chrom","preferred_mid","other_mid"]).to_csv(D/"geometry_matches.csv",index=False)
    pd.concat(res,ignore_index=True).to_csv(D/"geometry_windows.csv.gz",index=False,compression={"method":"gzip","mtime":0})
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--genome",type=Path);main(p.parse_args().genome)
