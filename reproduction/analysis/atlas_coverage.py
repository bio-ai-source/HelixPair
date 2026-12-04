"""Cross-reference exact assay pairs to the 93 cell-line / motif rows in Xie Table S2c."""
import argparse
import hashlib
from pathlib import Path
import pandas as pd

P=Path(__file__).resolve().parents[1]
OUT=P/"data/occupancy"
def key(pair):return "|".join(sorted(pair.upper().split("_")))
def main(workbook):
    table=OUT/"inputs/xie_s2c.csv"
    if workbook:
        import openpyxl
        w=openpyxl.load_workbook(workbook,read_only=True,data_only=True)
        s=w["Supplementary Table S2"]
        vals=list(s.iter_rows(min_row=286,max_col=7,values_only=True))
        src=pd.DataFrame(vals[1:],columns=vals[0]).dropna(subset=["cell_line","pair"])
        assert len(src)==93
        src["published_file_sha256"]=hashlib.sha256(workbook.read_bytes()).hexdigest()
        src.to_csv(table,index=False)
    src=pd.read_csv(table);src["key"]=src.pair.map(key)
    atlas=pd.read_csv(P/"data/binding/atlas_decisions.csv")
    a=atlas[atlas.supported_exact.eq(True)][["pair","passed_examined","batch","barcode","d_star","r_star"]].copy()
    a["key"]=a.pair.map(key)
    assert a.pair.is_unique and len(a)==190
    x=a.merge(src[["key","cell_line","pair","batch","ligand sequence","seed"]].rename(columns={"pair":"published_pair","batch":"published_batch"}),
              on="key",how="left",validate="many_to_many")
    x["same_source_assay"]=x.batch.eq(x.published_batch)&x.barcode.eq(x["ligand sequence"])
    x.to_csv(OUT/"atlas_cell_coverage.csv",index=False)
    z=x.groupby(["passed_examined","pair"]).cell_line.count().reset_index()
    print(z.groupby("passed_examined").cell_line.agg(pairs="size",covered=lambda v:(v>0).sum(),cell_line_rows="sum").to_string())
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--workbook",type=Path);main(p.parse_args().workbook)
