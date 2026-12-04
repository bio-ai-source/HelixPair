"""Publish a tidy numeric source table for the panels of main Figure 8."""
from pathlib import Path
import pandas as pd

P=Path(__file__).resolve().parents[1];S=P/"data/occupancy"
def main():
    blocks=[]
    def add(panel,metric,group,method,unit,est,lo=None,hi=None,n=None):
        blocks.append(dict(panel=panel,metric=metric,group=group,method=method,unit=unit,estimate=est,
                           lower_95=lo,upper_95=hi,denominator=n))
    for r in pd.read_csv(S/"mutation_summary.csv").query("minimum==50 and offset==0.5").itertuples():
        add("8a","mutation_by_geometry","R"+str(r.rep),r.component,"natural log",r.estimate,r.lower,r.upper,r.blocks)
    for r in pd.read_csv(S/"transfer_metrics.csv").query("lineage=='all' and metric=='direction' and subset=='all'").itertuples():
        if "minus" not in r.predictor:add("8b","edit direction","all four Sox identities",r.predictor,"percent",100*r.estimate,100*r.lower,100*r.upper,r.edges)
    for r in pd.read_csv(S/"emsa_transport.csv").itertuples():
        add("8c","compressed / canonical",r.pair+" / "+r.panel,"Coop R"+str(r.rep),"log ratio",r.coop_log_ratio,n=r.blocks)
        if r.rep==1:add("8c","compressed / canonical",r.pair+" / "+r.panel,"single-probe EMSA","log ratio of reported means",r.external_log_ratio)
    for r in pd.read_csv(S/"chip_estimates.csv").query("layout=='primary' and precision=='primary'").itertuples():
        add("8d","ERG-overlap minus matched non-overlap","VCaP / siERG",r.endpoint,"percentage points",100*r.difference,100*r.lower,100*r.upper,r.matched)
    pd.DataFrame(blocks).to_csv(P/"Source_Data_Figure_8.csv",index=False)
if __name__=="__main__":main()
