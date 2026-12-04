"""Extract compressed and canonical measured means from Ng et al. supplementary Table S1."""
import argparse
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile
import pandas as pd

P=Path(__file__).resolve().parents[1]
URL="https://www.ebi.ac.uk/europepmc/webservices/rest/PMC3367189/supplementaryFiles"

def main(path):
    import xlrd
    if path:
        raw=path.read_bytes()
    else:
        import requests
        a=requests.get(URL,timeout=120);a.raise_for_status()
        with ZipFile(io.BytesIO(a.content)) as z:
            name,=[n for n in z.namelist() if n.endswith("File006.xls")]
            raw=z.read(name)
    book=xlrd.open_workbook(file_contents=raw)
    mapping={"Sox15":"Sox15Oct4","Sox18":"Sox18Oct4","Sox5":"Sox5Oct4","Sox2KE":"Sox2K57EOct4"}
    records=[]
    for n in [0,1]:
        s=book.sheet_by_index(n)
        for j in range(1,s.ncols,3):
            protein=s.cell_value(0,j)
            if protein not in mapping:continue
            for row in (2,3):
                records.append(dict(panel=s.name,protein=protein,pair=mapping[protein],geometry=s.cell_value(row,0),
                                   mean_omega=s.cell_value(row,j),sd_omega=s.cell_value(row,j+1),n=int(s.cell_value(row,j+2)),
                                   workbook_sha256=hashlib.sha256(raw).hexdigest()))
    pd.DataFrame(records).to_csv(P/"data/occupancy/inputs/ng_emsa.csv",index=False)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--xls",type=Path);main(p.parse_args().xls)
