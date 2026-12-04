"""Fixed validation slots, study-level risk and paired family-fold prediction differences."""
from pathlib import Path
import numpy as np
import pandas as pd
S=Path(__file__).resolve().parents[1]/'data/binding'
def main():
    data=pd.read_csv(S/'finite_trials.csv.gz',keep_default_na=False,na_values=[''])
    test=data[(data.split=='test')&data.condition.isin(['independent','planted'])].copy()
    ordered=['raw','centre','searched','upper'];rows=[]
    for n in (115,230,461,691,922,1152):
        for m in ordered:
            ranked=test.sort_values([m,'family','batch','trial','chosen'],ascending=[False,True,True,True,True],kind='stable').iloc[:n]
            rows.append(dict(slots=n,method=m,correct=int(ranked.correct_location.sum()),null=int(ranked.condition.eq('independent').sum()),wrong_location=int((ranked.condition.eq('planted') & ~ranked.correct_location).sum()),yield_fraction=ranked.correct_location.mean()))
    pd.DataFrame(rows).to_csv(S/'finite_fixed_slots.csv',index=False)
    counts=[]
    for cond,q in test.groupby('condition'):
        positive=q['upper']>0; witness=q.lower<=q.L;unknown=~positive&~witness
        counts.append(dict(mechanism=cond,n=len(q),positive=int(positive.sum()),witness=int(witness.sum()),unresolved=int(unknown.sum()),decision_fraction=float((positive|witness).mean()),mean_bracket_width=float((q.U-q.L).mean())))
    pd.DataFrame(counts).to_csv(S/'finite_decision_coverage.csv',index=False)
    cap=pd.read_csv(S/'cap_disjoint.csv')
    out=[]
    for m in sorted(set(cap.method)-{'frozen'}):
        for metric in ['BCE','AP']:
            p=cap.pivot(index=['fold','pair'],columns='method',values=metric)
            delta=p[m]-p.frozen
            cells=delta.groupby('fold').agg(['sum','size']).to_numpy()
            ids=np.random.default_rng(661).integers(len(cells),size=(5000,len(cells)))
            boot=cells[ids].sum(1);lo,hi=np.quantile(boot[:,0]/boot[:,1],[.025,.975])
            out.append(dict(method=m,compare_to='frozen',metric=metric,mean=delta.mean(),lower=lo,upper=hi))
    pd.DataFrame(out).to_csv(S/'cap_disjoint_differences.csv',index=False)
    print(counts)
if __name__=='__main__':main()
