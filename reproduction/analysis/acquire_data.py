"""Fetch the archived measurements and harmonized peak calls used in the transfer analyses."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import md5,sha256
import io
from pathlib import Path
import time
from zipfile import ZipFile

import pandas as pd
import requests

P=Path(__file__).resolve().parents[1]
I=P/"data/transfer/inputs"
ZENODO="https://zenodo.org/api/records/8209036/files/Cooperative-gcPBM-1.0.0.zip/content"
ASSAYS=["ETS1_only","ETS1_RUNX1","RUNX1_only","RUNX1_ETS1"]
PEAKS=[("GSM8158513","SRX24015773","HOXB13","1h",1),("GSM8158514","SRX24015774","HOXB13","1h",2),
       ("GSM8158515","SRX24015775","HOXB13","1h",3),("GSM717395","SRX059706","ERG","0h",1),
       ("GSM717396","SRX059707","ERG","2h",1),("GSM717397","SRX059708","ERG","18h",1)]

def get(url):
    for attempt in range(6):
        try:
            response=requests.get(url,timeout=(10,45))
            response.raise_for_status();return response.content
        except requests.RequestException:
            if attempt==5:raise
            time.sleep(1+attempt)

def gc_inputs(path):
    data=path.read_bytes() if path else get(ZENODO)
    assert md5(data).hexdigest()=="0f9cd1cfd693ff005116545adac869dc"
    assert sha256(data).hexdigest()=="7ef33b83b992b773410743d9558b739e5d12e15aba36c05ff7dfba103263e5db"
    z=ZipFile(io.BytesIO(data));base="Cooperative-gcPBM-1.0.0/data/"
    k=["Name","type","ori","rep","Sequence"];out=None;receipt=[]
    for i,assay in enumerate(ASSAYS):
        member=base+"probe_files/clean/"+assay+"_pr_clean.csv";source=z.read(member)
        d=pd.read_csv(io.BytesIO(source),usecols=k+["intensity"])
        assert not d.duplicated(k).any()
        s=d.set_index(k).intensity.sort_index().rename(assay)
        if out is None:out=s.to_frame()
        else:
            assert out.index.equals(s.index)
            out[assay]=s
        receipt.append(dict(accession=f"GSM{5232900+i}",assay=assay,member=member,
                            member_sha256=sha256(source).hexdigest(),rows=len(s),url=ZENODO))
    out.to_csv(I/"gcpbm_spots.csv.gz",compression={"method":"gzip","mtime":0})
    for tf in ["Ets1","Runx1"]:
        name=tf+"_kmer_alignment.txt";(I/name).write_bytes(z.read(base+"sitemodels/"+name))
    pd.DataFrame(receipt).to_csv(I/"gc_sources.csv",index=False)

def peak(item):
    gsm,srx,target,tx,rep=item
    meta=get("https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc="+gsm+"&targ=self&form=text&view=full")
    assert srx.encode() in meta and b"vcap" in meta.lower() and target.lower().encode() in meta.lower()
    (I/(gsm+".soft.txt")).write_bytes(meta)
    url=f"https://chip-atlas.dbcls.jp/data/hg38/eachData/bed05/{srx}.05.bed"
    raw=get(url);assert raw.startswith(b"chr") and len(raw.splitlines())>100
    (I/(srx+".bed.gz")).write_bytes(gzip.compress(raw,mtime=0))
    return dict(gsm=gsm,srx=srx,factor=target,DHT=tx,replicate=rep,genome="hg38",q_threshold=1e-5,
                rows=len(raw.splitlines()),url=url,uncompressed_sha256=sha256(raw).hexdigest())
def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["gc","chip"]);p.add_argument("--zenodo",type=Path)
    a=p.parse_args();I.mkdir(parents=True,exist_ok=True)
    if a.mode=="gc":gc_inputs(a.zenodo)
    else:
        with ThreadPoolExecutor(6) as ex:records=list(ex.map(peak,PEAKS))
        pd.DataFrame(records).to_csv(I/"chip_sources.csv",index=False)
if __name__=="__main__":main()
