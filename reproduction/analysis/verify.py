"""Independently recompute the deposited site contrasts, splits, geometry counts and peak labels."""
import argparse
import gzip
import hashlib
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

P=Path(__file__).resolve().parents[1];D=P/"data/transfer";I=D/"inputs"
def rc(s):return s.translate(str.maketrans("ACGT","TGCA"))[::-1]

def array_checks():
    raw=pd.read_csv(I/"gcpbm_spots.csv.gz")
    d=pd.read_csv(D/"gc_design.csv").set_index("Name")
    ledger=pd.read_csv(D/"gc_cohort_audit.csv");assert len(ledger)==3197 and ledger.eligible.sum()==len(d)==1819
    assert d.component.nunique()==1735 and d.groupby("component").fold.nunique().max()==1
    owner={}
    for name,row in d.iterrows():
        a,b,c,u=[row[x] for x in ["wt","m1","m2","m3"]]
        assert all(t==(y if y!=x else z) and (y==x or z==x or y==z) for x,y,z,t in zip(a,b,c,u))
        for dna in [a,b,c,u]:
            for k in range(13):
                word=dna[k:k+24];canonical=min(word,rc(word))
                assert owner.setdefault(canonical,row.fold)==row.fold
    cells=raw[raw.Name.isin(d.index)&raw.rep.isin(["r1","r2","r3"])].groupby(["Name","ori","type"])[
        ["ETS1_only","ETS1_RUNX1","RUNX1_only","RUNX1_ETS1"]].median()
    vals=pd.read_csv(D/"gc_parent_contrasts.csv.gz").query("spots=='common_three'").set_index(["Name","ori","tf"])
    error=0.
    for tf,other in [("ETS1","RUNX1"),("RUNX1","ETS1")]:
        ratio=(cells[tf+"_"+other]/cells[tf+"_only"]).unstack("type")
        roles=d[other+"_KO"].reindex(ratio.index.get_level_values("Name")).to_numpy()
        ko=np.where(roles=="m1",ratio.m1,ratio.m2);tg=np.where(roles=="m1",ratio.m2,ratio.m1)
        main=np.log(ratio.wt.to_numpy()/ko);bg=np.log(tg/ratio.m3.to_numpy())
        truth=vals.xs(tf,level="tf").loc[ratio.index]
        error=max(error,np.abs(truth.partner_effect-main).max(),np.abs(truth.both_sites-(main-bg)).max())
    assert error<1e-10
    primary=vals.reset_index().groupby(["component","tf"]).partner_effect.mean().unstack()
    corr=spearmanr(primary.ETS1,primary.RUNX1).statistic
    q=pd.read_csv(D/"gc_reciprocal.csv").query("endpoint=='partner_effect' and orientations=='mean'").iloc[0]
    assert abs(corr-q.spearman)<1e-10
    tuned=pd.read_csv(D/"gc_calibrated_predictions.csv.gz")
    inner=pd.read_csv(D/"gc_calibration_inner.csv");fits=pd.read_csv(D/"gc_calibration_weights.csv")
    assert len(fits)==20
    for z in fits.itertuples():
        cv=inner[(inner.tf==z.tf)&(inner.split==z.split)&(inner.fold==z.fold)]
        assert len(cv)==21 and cv.loc[cv.inner_MAE.idxmin(),"weight"]==z.weight
        f=tuned[(tuned.tf==z.tf)&(tuned.split==z.split)&(tuned.fold==z.fold)]
        assert np.allclose(f.adaptive,f.direct_response*(1-z.weight)+f.anchored*z.weight,rtol=0,atol=1e-12)
    allmae=pd.read_csv(D/"gc_calibration_results.csv").set_index(["tf","split","method"])
    for (tf,split),g in tuned.groupby(["tf","split"]):
        for method in ["adaptive","direct_response","anchored","train_mean_response"]:
            mae=(g[method]-g.observed).abs().groupby(g.component).mean().mean()
            assert abs(mae-allmae.loc[(tf,split,method),"mae_or_difference"])<1e-10
    return dict(parents=len(d),components=d.component.nunique(),physical_parent_channel_orientation_contrasts=len(vals),max_contrast_error=error,
                nested_fits_checked=len(fits))

def where(s,core):
    j=s.find(core)
    while j>=0:
        yield j;j=s.find(core,j+1)
def one_change_neighbors(core):
    return {core[:i]+b+core[i+1:] for i in range(6) for b in "ACGT" if b!=core[i]}
def direct_counts(dna,geom):
    left="CGTAAA";right,gap=geom
    lv=one_change_neighbors(left);rv=one_change_neighbors(right);a=b=0
    for s in (dna,rc(dna)):
        for i in where(s,left):
            j=i+6+gap;w=s[j:j+6];a+=int(w==right);b+=int(w in rv)
        for j in where(s,right):
            i=j-6-gap
            if i>=0:b+=int(s[i:i+6] in lv)
    return a,b

def genome_checks(genome=None):
    tab=pd.read_csv(D/"geometry_windows.csv.gz")
    paths={"control_hg19":P/"data/occupancy/inputs/hg19_windows.csv.gz","independent_DHT":I/"held_hg38_windows.csv.gz"}
    for cohort,f in paths.items():
        a=tab[tab.cohort.eq(cohort)].merge(pd.read_csv(f),on=["chrom","mid"],validate="one_to_one")
        for tag,geom in {"preferred":("TCCGGT",7),"gap5":("TCCGGT",5),"gap9":("TCCGGT",9),"flipped":("ACCGGA",7)}.items():
            calc=np.array([direct_counts(s,geom) for s in a.seq])
            assert np.array_equal(calc,a[[f"n0_{tag}",f"n1_{tag}"]].to_numpy())
    ind=tab[tab.cohort.eq("independent_DHT")]
    records=pd.read_csv(I/"chip_sources.csv")
    for r in records[records.factor.eq("ERG")].itertuples():
        pdf=I/(r.srx+".bed.gz");assert hashlib.sha256(gzip.decompress(pdf.read_bytes())).hexdigest()==r.uncompressed_sha256
        bed=pd.read_csv(pdf,sep="\t",header=None,usecols=[0,1,2],names=["chrom","start","end"])
        for chrom,g in ind.groupby("chrom"):
            p=bed[bed.chrom==chrom]
            n=np.searchsorted(np.sort(p.start),g.mid+201)-np.searchsorted(np.sort(p.end),g.mid-200,side="right")
            assert np.array_equal(n>0,g["ERG_"+r.DHT].astype(bool))
    if genome:
        from Bio import SeqIO
        with genome.open("rb") as h:
            refs=SeqIO.parse(h,"twobit")
            for r in pd.read_csv(paths["independent_DHT"]).sample(301,random_state=1208).itertuples():
                assert str(refs[r.chrom].seq[r.mid-200:r.mid+201]).upper()==r.seq
    return dict(windows_checked=len(tab),independent_windows=len(ind),native_ERG_endpoints=3)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--genome",type=Path)
    print(json.dumps({**array_checks(),**genome_checks(p.parse_args().genome)},indent=2))
