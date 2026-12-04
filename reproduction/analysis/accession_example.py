"""From Xie Table 7 and ENA ERR943321 to a paired count profile for POU4F1--ERG."""
import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen

import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd

PKG=Path(__file__).resolve().parents[1]
DATA=PKG/"data/binding/example"
FILES={
 "41586_2025_8844_MOESM9_ESM.xlsx":("https://static-content.springer-cdn.net/esm/art%3A10.1038%2Fs41586-025-08844-z/MediaObjects/41586_2025_8844_MOESM9_ESM.xlsx","98bb5aadaa55d3189f8154cac4e39c306febd0e8e36ba969fd3f93a96abf9d7f"),
 "ERR943321.fastq.gz":("https://ftp.sra.ebi.ac.uk/vol1/fastq/ERR943/ERR943321/ERR943321.fastq.gz","7ddac0b5f8be74d62fcb40485a39cb14d12684218913f09ad41709644b8a267b")}
PAIR="POU4F1_ERG"
POSSIBLE=np.arange(29,4,-1)


def inputs(fetch):
    for name,(url,digest) in FILES.items():
        path=DATA/name
        if fetch:
            with urlopen(url,timeout=120) as response: content=response.read()
            if hashlib.sha256(content).hexdigest()!=digest: raise ValueError("Remote input hash differs: "+name)
            if not path.exists(): path.write_bytes(content)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest: raise ValueError("Source hash differs: "+name)


def positions(seq,word):
    pos=seq.find(word)
    while pos!=-1:
        yield pos
        pos=seq.find(word,pos+1)


def recount(motifs):
    counts=np.zeros((len(motifs),25),int)
    rc=str.maketrans("ACGT","TGCA")
    records=0;usable=0
    with gzip.open(DATA/"ERR943321.fastq.gz","rt",encoding="ascii") as f:
        for line in f:
            seq=f.readline().strip().upper();plus=f.readline();quality=f.readline().strip()
            if not (line.startswith("@") and plus.startswith("+") and len(seq)==len(quality)): raise ValueError("Invalid FASTQ record")
            records+=1
            if len(seq)!=40 or not set(seq)<=set("ACGT"): continue
            usable+=1
            for strand in (seq,seq.translate(rc)[::-1]):
                for k,(left,right) in enumerate(motifs):
                    for start in positions(strand,left):
                        for end in positions(strand,right):
                            gap=end-start-6
                            if 0<=gap<=24: counts[k,gap]+=1
    return counts,records,usable


def contrast(counts,r,d):
    mask=np.ones(counts.shape,bool);mask[r,np.abs(np.arange(25)-d)<=1]=False
    exposure=(mask*POSSIBLE).sum()
    c=np.log((counts[r,d]+.5)/POSSIBLE[d])-np.log((counts[mask].sum()+.5)/exposure)
    return float(c)


def main(fetch=False):
    inputs(fetch)
    book=openpyxl.load_workbook(DATA/next(iter(FILES)),read_only=True,data_only=True)
    groups=defaultdict(list);ids=set();orderless=set();units=set()
    for row in book.active.iter_rows(min_row=5,values_only=True):
        if not row[0]:continue
        pair,barcode,batch,kind,words=row[:5]
        ids.add(pair);orderless.add(tuple(sorted(pair.upper().split("_"))));units.add((pair,barcode,batch))
        if pair==PAIR:groups[(barcode,batch)].append((words,list(row[5:30])))
    book.close()
    unit=max(sorted(groups),key=lambda k:sum(sum(v) for _,v in groups[k]))
    words,n=zip(*groups[unit]); n=np.array(n);rates=(n+.5)/POSSIBLE
    r,d=map(int,np.unravel_index(np.argmax(np.where(n>=10,rates,-np.inf) if (n>=10).any() else rates),n.shape))
    m,total,usable=recount([v.split(".") for v in words])
    c,ind=contrast(n,r,d),contrast(m,r,d)
    atlas=pd.read_csv(PKG/"data/atlas_inputs/fits.csv").set_index("pair").loc[PAIR]
    eq=pd.read_csv(PKG/"data/atlas_inputs/replication.csv")
    ext=eq[(eq.pair==PAIR)&(eq.version=="full")].iloc[0]
    assert (r,d)==(atlas.r_star,atlas.d_star) and np.isclose(c,atlas.C_overall)
    assert np.isclose(ind,ext.C_jolma_at_xie) and m.sum()==ext.total_jolma
    assert (len(ids),len(orderless),len(units))==(1336,1329,1394)
    records=[]
    for study,matrix in [("Atlas",n),("ERR943321",m)]:
        for k,label in enumerate(words):
            records.extend(dict(study=study,orientation=label,gap=g,count=int(matrix[k,g]),positions=int(POSSIBLE[g])) for g in range(25))
    pd.DataFrame(records).to_csv(PKG/"data/binding/accession_profile.csv",index=False)
    fig,axes=plt.subplots(1,2,figsize=(8.1,2.85),layout="constrained")
    for ax,mat,letter,title in zip(axes,[n,m],["a","b"],["Published atlas","Independent run ERR943321"]):
        for k,w in enumerate(words):
            ax.plot(range(25),mat[k]/POSSIBLE, marker=".",lw=1,label=w)
        ax.axvline(d,color="#888888",ls=":",lw=1)
        ax.set_title(letter+"   "+title,loc="left",fontweight="bold",fontsize=9.5,pad=8)
        ax.set(xlabel="Gap (bp)",ylabel="Counts per placement")
        ax.spines[["top","right"]].set_visible(False)
    axes[0].legend(fontsize=6,frameon=False)
    fig.savefig(PKG/"latex/figures/figS9_accession.pdf",metadata={"CreationDate":None});plt.close(fig)
    record=dict(pair=PAIR,barcode=unit[0],batch=unit[1],winner_row=r,gap=d,atlas_C=c,independent_C=ind,
                fastq_records=total,eligible_inserts=usable,independent_occurrences=int(m.sum()),ordered_ids=len(ids),
                unordered_pairs=len(orderless),assay_units=len(units))
    (PKG/"data/binding/accession_result.json").write_text(json.dumps(record,indent=2));print(record)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--fetch",action="store_true");main(parser.parse_args().fetch)
