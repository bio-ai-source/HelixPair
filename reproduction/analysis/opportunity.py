"""Conditional motif-opportunity diagnostic; enumerate exactly all within-window relative shifts."""
from pathlib import Path
import math
import re

import numpy as np
import pandas as pd

from geometry import LEFT,RIGHT,reverse,words

P=Path(__file__).resolve().parents[1];D=P/"data/transfer"
cores=[LEFT,RIGHT,reverse(LEFT),reverse(RIGHT)]
maps=[words(x) for x in cores]
patterns=[re.compile("(?=(?:"+"|".join(w)+"))") for w in maps]

def shift_fraction(seq):
    n=len(seq)-5
    points=[]
    for pat,lookup in zip(patterns,maps):
        hits=[(m.start(),lookup[seq[m.start():m.start()+6]]) for m in pat.finditer(seq)]
        points.append(hits)
    offsets=[set(),set()];joint=[False,False]
    # Physical forward strand: B must occur 13 bases to the right of A;
    # on the reverse strand, the partner start must be 13 bases to its left.
    for home,ets,step in [(points[0],points[1],13),(points[2],points[3],-13)]:
        for i,ai in home:
            req=i+step
            if not 0<=req<n:continue
            for j,bi in ets:
                tier=ai+bi
                if tier<=1:
                    joint[tier]=True
                    offsets[tier].add((req-j)%n)
    # The same offset rotates both physical strands' partner motif tracks.
    return [v for k in range(2) for v in (joint[k],len(offsets[k])/n,0 in offsets[k])]

def main():
    known=pd.read_csv(D/"geometry_windows.csv.gz")
    refs={"control_hg19":P/"data/occupancy/inputs/hg19_windows.csv.gz",
          "independent_DHT":D/"inputs/held_hg38_windows.csv.gz"}
    rows=[]
    for cohort,f in refs.items():
        a=known[known.cohort.eq(cohort)].merge(pd.read_csv(f),on=["chrom","mid"],validate="one_to_one")
        data=np.array([shift_fraction(s) for s in a.seq])
        for j in [0,1]:
            opp,q,observed=data[:,3*j:3*j+3].T
            assert np.array_equal(observed.astype(bool),a[f"n{j}_preferred"].gt(0))
            pzero=0. if np.any(q==1) else math.exp(np.log1p(-q).sum())
            rows.append(dict(cohort=cohort,mismatches=j,windows=len(a),orientation_compatible_windows=int(opp.sum()),
                             expected_windows=q.sum(),sd_windows=np.sqrt((q*(1-q)).sum()),prob_zero=pzero,
                             observed_windows=int(observed.sum())))
    pd.DataFrame(rows).to_csv(D/"geometry_opportunity.csv",index=False)
if __name__=="__main__":main()
