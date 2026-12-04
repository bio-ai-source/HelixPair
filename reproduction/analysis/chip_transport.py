"""Control-defined VCaP HOXB13 loci, ERG knockdown, independent ERG ChIP and exact DNA transport."""
import argparse
from bisect import bisect_right
import gzip
import hashlib
import json
from pathlib import Path
import re
import struct

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

P=Path(__file__).resolve().parents[1]
OUT=P/"data/occupancy"
INPUT=OUT/"inputs"
CHRS=["chr"+str(i) for i in range(1,23)]+["chrX"]
SEED=12037
CTRL=[f"GSM{n}" for n in range(2537231,2537234)]
KD=[f"GSM{n}" for n in range(2537234,2537237)]
ERG="GSM2612457"

class Reference:
    """Read slices of UCSC twoBit including N blocks; strand masks are irrelevant to exact matching."""
    def __init__(self,path):
        self.f=path.open("rb")
        sig=self.f.read(4)
        self.endian="<" if sig==struct.pack("<I",0x1a412743) else ">"
        assert struct.unpack(self.endian+"I",sig)[0]==0x1a412743
        version,n,_=self.ints(3);assert version==0
        offsets={}
        for _ in range(n):
            name=self.f.read(self.f.read(1)[0]).decode("ascii")
            offsets[name]=self.ints(1)[0]
        self.index={}
        for chrom in CHRS:
            self.f.seek(offsets[chrom]);size,c=self.ints(2)
            start=self.ints(c);length=self.ints(c)
            mask_count=self.ints(1)[0];self.f.seek(mask_count*8+4,1)
            self.index[chrom]=(size,start,[a+b for a,b in zip(start,length)],self.f.tell())
        self.decode=[bytes("".join("TCAG"[(byte>>i)&3] for i in (6,4,2,0)),"ascii") for byte in range(256)]
    def ints(self,n):return struct.unpack(self.endian+f"{n}I",self.f.read(4*n))
    def sequence(self,chrom,lo,hi):
        size,starts,ends,offset=self.index[chrom]
        assert 0<=lo<hi<=size
        self.f.seek(offset+lo//4)
        raw=self.f.read((hi+3)//4-lo//4)
        seq=bytearray(b"".join(self.decode[x] for x in raw)[lo%4:lo%4+hi-lo])
        i=bisect_right(ends,lo)
        while i<len(starts) and starts[i]<hi:
            a=max(0,starts[i]-lo);b=min(hi,ends[i])-lo;seq[a:b]=b"N"*(b-a);i+=1
        return seq.decode("ascii")

class Peaks:
    def __init__(self,frame):
        self.frame=frame
        self.by={}
        for chrom,g in frame.groupby("chrom"):
            g=g.sort_values(["start","end"])
            self.by[chrom]=(g.start.to_numpy(),g.end.to_numpy(),g.signal.to_numpy(),np.maximum.accumulate(g.end))
    def hit(self,chrom,lo,hi):
        if chrom not in self.by:return False,np.nan,np.nan
        s,e,q,prefix=self.by[chrom]
        i=np.searchsorted(prefix,lo,side="right");j=np.searchsorted(s,hi,side="left")
        if i>=j:return False,np.nan,np.nan
        ind=np.where(e[i:j]>lo)[0]+i
        if not len(ind):return False,np.nan,np.nan
        peak=ind[np.argmax(q[ind])]
        return True,q[peak],e[peak]-s[peak]

def read_peaks():
    table=pd.read_csv(INPUT/"peak_sources.csv")
    files={}
    for row in table.itertuples():
        f=INPUT/row.file
        assert hashlib.sha256(f.read_bytes()).hexdigest()==row.sha256
        if row.accession==ERG:
            a=pd.read_csv(f,sep="\t")
            a.columns=["chrom","start","end"];a["signal"]=1.;a["summit"]=(a.start+a.end)//2
        else:
            a=pd.read_csv(f,sep="\t",header=None,usecols=[0,1,2,6,9]);a.columns=["chrom","start","end","signal","offset"]
            a["summit"]=np.where(a.offset>=0,a.start+a.offset,(a.start+a.end)//2)
        a=a[a.chrom.isin(CHRS)].copy()
        assert (a.end>a.start).all() and ((a.summit>=a.start)&(a.summit<a.end)).all()
        a["sample"]=row.accession
        files[row.accession]=Peaks(a)
    return files

def make_loci(samples,peaks):
    ctrl=pd.concat([peaks[s].frame for s in samples],ignore_index=True).sort_values(["chrom","start","end","sample"])
    ends=ctrl.groupby("chrom").end.cummax()
    boundary=ctrl.chrom.ne(ctrl.chrom.shift()) | ctrl.start.ge(ends.shift())
    ctrl["cc"]=boundary.cumsum()
    choices=(ctrl.sort_values(["signal","start"],ascending=[False,True]).drop_duplicates(["cc","sample"]))
    centers=choices.groupby(["cc","chrom"]).summit.agg(["median","count"]).reset_index()
    centers=centers[centers["count"].ge(2)]
    loci=[]
    for row in centers.itertuples():
        c=row.chrom;m=int(row.median);lo=m-200;hi=m+201
        if lo<0:continue
        hits=[peaks[s].hit(c,lo,hi) for s in samples]
        measured=[j for j in hits if j[0]]
        if len(measured)<2:continue
        loci.append(dict(chrom=c,mid=m,control_support=len(measured),strength=np.mean([j[1] for j in measured]),
                         width=np.median([j[2] for j in measured])))
    result=pd.DataFrame(loci)
    assert not result.duplicated(["chrom","mid"]).any()
    return result

def reverse(s):return s.translate(str.maketrans("ACGT","TGCA"))[::-1]

def geometry_patterns():
    a=pd.read_csv(P/"data/binding/atlas_decisions.csv").set_index("pair").loc["HOXB13_ERG"]
    motifs=[tuple(i.split(".")) for i in a.kmers.split(";")]
    r=int(a.r_star);gap=int(a.d_star)
    assert motifs[r]==("CGTAAA","TCCGGT") and gap==7
    def pattern(pairs):
        def single(a,b,g):return a+"[ACGT]{"+str(g)+"}"+b
        ss={single(a,b,g) for a,b,g in pairs}|{single(reverse(b),reverse(a),g) for a,b,g in pairs}
        return re.compile("|".join(sorted(ss)))
    return dict(preferred=pattern([(*motifs[r],gap)]),
                orientation_control=pattern([(*m,gap) for i,m in enumerate(motifs) if i!=r]),
                spacing_control=pattern([(*motifs[r],g) for g in range(25) if g!=gap]))

def annotate(seqframe):
    geom=geometry_patterns()
    a=seqframe.copy()
    a["gc"]=(a.seq.str.count("G")+a.seq.str.count("C"))/401
    a["canonical"]=~a.seq.str.contains("[^ACGT]")
    for n,pat in geom.items():a[n]=a.seq.str.contains(pat)
    alt=a.orientation_control|a.spacing_control
    a["geometry_class"]=np.select([a.preferred&alt,a.preferred,alt],["mixed","preferred_only","alternative_only"],default="neither")
    return a.drop(columns="seq")

def balanced_match(frame,bins):
    d=frame.copy()
    d["ln_strength"]=np.log(d.strength);d["ln_width"]=np.log(d.width)
    cols=["ln_strength","ln_width","gc"]
    for key,n in zip(cols,bins):
        d[key+"_bin"]=pd.qcut(d[key],n,labels=False,duplicates="drop")
    sd=d[cols].std().replace(0,1)
    match=[]
    for _,g in d.groupby(["chrom","control_support",*[c+"_bin" for c in cols]],sort=True):
        pos=g[g.erg].sort_values("mid");neg=g[~g.erg].sort_values("mid")
        if pos.empty or neg.empty:continue
        dif=cdist(pos[cols]/sd,neg[cols]/sd,metric="sqeuclidean")
        i,j=linear_sum_assignment(dif)
        match.extend(zip(pos.index[i],neg.index[j]))
    ij=np.asarray(match,dtype=int)
    pp=d.loc[ij[:,0]].reset_index(drop=True);nn=d.loc[ij[:,1]].reset_index(drop=True)
    assert len(set(ij.ravel()))==ij.size and (pp.chrom==nn.chrom).all()
    return pp,nn

def block_interval(d,chrom):
    v=pd.DataFrame(dict(value=np.asarray(d),chrom=np.asarray(chrom))).groupby("chrom").value.agg(["sum","count"])
    w=np.random.default_rng(SEED).multinomial(len(v),np.ones(len(v))/len(v),size=5000)
    arr=(w@v["sum"])/(w@v["count"])
    return np.quantile(arr,[.025,.975])

def main(genome):
    peaks=read_peaks()
    layouts={"primary":CTRL,**{"holdout_"+s:[k for k in CTRL if k!=s] for s in CTRL}}
    frames={name:make_loci(sel,peaks) for name,sel in layouts.items()}
    locations=pd.concat([a[["chrom","mid"]] for a in frames.values()]).drop_duplicates().sort_values(["chrom","mid"])
    seqfile=INPUT/"hg19_windows.csv.gz"
    if genome:
        ref=Reference(genome)
        locations["seq"]=[ref.sequence(c,m-200,m+201) for c,m in locations.itertuples(index=False)]
        ref.f.close()
        assert locations.seq.str.len().eq(401).all()
        locations.to_csv(seqfile,index=False,compression={"method":"gzip","mtime":0})
    else:
        s=pd.read_csv(seqfile)
        assert not s.duplicated(["chrom","mid"]).any() and len(s)==len(locations)
        locations=locations.merge(s,on=["chrom","mid"],validate="one_to_one")
        assert locations.seq.str.len().eq(401).all()
    ann=annotate(locations)
    all_loci=[];summary=[];balance=[];matches=[];inventory=[]
    for name,base in frames.items():
        a=base.merge(ann,on=["chrom","mid"],validate="one_to_one")
        a["erg"]=[peaks[ERG].hit(c,m-200,m+201)[0] for c,m in a[["chrom","mid"]].itertuples(index=False)]
        test=KD+([] if name=="primary" else [name.removeprefix("holdout_")])
        for sample in test:a[sample]=[int(peaks[sample].hit(c,m-200,m+201)[0]) for c,m in a[["chrom","mid"]].itertuples(index=False)]
        a["retention"]=a[KD].mean(axis=1)
        excluded=int((~a.canonical).sum())
        a=a[a.canonical].reset_index(drop=True)
        inventory.append(dict(layout=name,loci_before_N=len(base),excluded_with_N=excluded,eligible_loci=len(a),exposed=int(a.erg.sum())))
        all_loci.append(a.assign(layout=name))
        for precision,bins in ([("primary",(5,3,3)),("fine",(10,5,5))] if name=="primary" else [("primary",(5,3,3))]):
            exp,ctrl=balanced_match(a,bins)
            matches.append(pd.DataFrame(dict(layout=name,precision=precision,chrom=exp.chrom,erg_mid=exp.mid,control_mid=ctrl.mid)))
            endpoints=["retention",*KD] if name=="primary" else ["retention",test[-1],"change_from_held_control"]
            if name!="primary":
                for f in [exp,ctrl]:f["change_from_held_control"]=f.retention-f[test[-1]]
            for metric in endpoints:
                delta=exp[metric]-ctrl[metric];low,high=block_interval(delta,exp.chrom)
                summary.append(dict(layout=name,precision=precision,endpoint=metric,matched=len(exp),chromosomes=exp.chrom.nunique(),
                                    exposed_mean=exp[metric].mean(),control_mean=ctrl[metric].mean(),difference=delta.mean(),lower=low,upper=high))
            for key in ["strength","width","gc","control_support"]:
                orig_a=a[a.erg][key];orig_b=a[~a.erg][key]
                scale=np.sqrt((orig_a.var()+orig_b.var())/2)
                # An exact-match covariate constant in both groups has zero imbalance.
                pre=orig_a.mean()-orig_b.mean();post=exp[key].mean()-ctrl[key].mean()
                if scale==0:assert pre==post==0
                balance.append(dict(layout=name,precision=precision,covariate=key,pre_smd=pre/scale if scale else 0.,
                                    post_smd=post/scale if scale else 0.))
    locus=pd.concat(all_loci,ignore_index=True)
    locus.to_csv(OUT/"chip_loci.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pd.concat(matches,ignore_index=True).to_csv(OUT/"chip_pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pd.DataFrame(summary).to_csv(OUT/"chip_estimates.csv",index=False)
    pd.DataFrame(balance).to_csv(OUT/"chip_balance.csv",index=False)
    pd.DataFrame(inventory).to_csv(OUT/"chip_inventory.csv",index=False)
    pri=locus[locus.layout.eq("primary")]
    geometry=[]
    for k in ["preferred_only","alternative_only","mixed","neither"]:
        g=pri[pri.geometry_class.eq(k)]
        geometry.append(dict(group=k,loci=len(g),erg_overlaps=int(g.erg.sum()),mean_retention=g.retention.mean(),
                             preferred=int(g.preferred.sum()),orientation_control=int(g.orientation_control.sum()),
                             spacing_control=int(g.spacing_control.sum())))
    pd.DataFrame(geometry).to_csv(OUT/"chip_geometry.csv",index=False)
    a=pri[pri.geometry_class.eq("preferred_only")];b=pri[pri.geometry_class.eq("alternative_only")]
    enough=min(len(a),len(b))>=20
    result=dict(preferred_only=len(a),alternative_only=len(b),adequate=bool(enough),
                descriptive_difference=float(a.retention.mean()-b.retention.mean()) if len(a) and len(b) else None)
    if enough:
        g=pd.concat([a,b]);v=g.pivot_table(index="chrom",columns="geometry_class",values="retention",aggfunc=["count","sum"]).fillna(0)
        w=np.random.default_rng(SEED).multinomial(len(v),np.ones(len(v))/len(v),size=5000)
        vals=[]
        for k in ["preferred_only","alternative_only"]:
            den=w@v["count"][k]
            vals.append(np.divide(w@v["sum"][k],den,out=np.full(len(w),np.nan),where=den>0))
        result["chromosome_interval"]=np.nanquantile(vals[0]-vals[1],[.025,.975]).tolist()
    (OUT/"chip_geometry_contrast.json").write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--genome",type=Path);main(p.parse_args().genome)
