"""Fetch the seven specified author-called VCaP peak sets and audit their provenance."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
from pathlib import Path
import time

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/occupancy" / "inputs"
def fetch(url):
    error = None
    for retry in range(4):
        try:
            reply = requests.get(url, timeout=(10, 90))
            reply.raise_for_status()
            return reply.content
        except requests.RequestException as exc:
            error = exc
            time.sleep(retry + 1)
    raise error

def deposit(item):
    acc, factor, treatment, replicate, filename = item
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/samples/{acc[:-3]}nnn/{acc}/suppl/{acc}_{filename}.bed.gz"
    soft = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={acc}&targ=self&form=text&view=full"
    file = OUT / (acc + ".bed.gz")
    raw = fetch(url)
    meta = fetch(soft)
    assert b"vcap" in meta.lower() and b"hg19" in meta.lower() and filename.encode() in meta
    assert len(gzip.decompress(raw).splitlines()) > 100
    file.write_bytes(raw)
    (OUT/(acc+".soft.txt")).write_bytes(meta)
    return dict(accession=acc,factor=factor,treatment=treatment,replicate=replicate,genome="hg19",file=file.name,
                url=url,sha256=hashlib.sha256(raw).hexdigest())

def main():
    items = []
    for k in range(6):
        tx = "siCtl" if k < 3 else "siERG"
        n = k % 3 + 1
        items.append((f"GSM{2537231+k}","HOXB13",tx,n,f"VCaP_{tx}_HOXB13_rep{n}_calledpeaks"))
    items.append(("GSM2612457","ERG","external_VCaP",1,"G2_ERG_peaks"))
    OUT.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(ThreadPoolExecutor(7).map(deposit,items)).to_csv(OUT/"peak_sources.csv",index=False)

if __name__ == "__main__":
    main()
