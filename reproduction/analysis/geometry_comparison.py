"""Check MODER's training-ranked geometry using independent read-level opportunities."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
S=Path(__file__).resolve().parents[1]/"data/binding"
D=S/"target_labels"
def rc(x):return x.translate(str.maketrans("ACGT","TGCA"))[::-1]
def contains(seq,word1,word2,gap):
    # Collapse repeated placements within a ligand to one Bernoulli outcome.
    for s in (seq,rc(seq)):
        for i in range(len(s)-len(word1)-len(word2)-gap+1):
            j=i+len(word1)+gap
            if sum(a!=b for a,b in zip(s[i:i+len(word1)],word1))<=1 and sum(a!=b for a,b in zip(s[j:j+len(word2)],word2))<=1:return True
    return False
def main():
    reads=pd.read_csv(D/'reads.csv.gz');rows=[]
    for pair,g in reads[reads.fold.eq('test')].groupby('pair'):
        folder=D/pair.replace('::','_')/'fitted'
        cob=pd.read_csv(folder/'TF0-TF1.cob',sep='\t',index_col=0)
        ori,col=cob.stack().idxmax();gap=int(col)
        a,b=[''.join(np.array(list('ACGT'))[np.loadtxt(folder/f'TF{i}.pfm').argmax(0)]) for i in (0,1)]
        a=a if ori[0]=='H' else rc(a);b=b if ori[1]=='T' else rc(b)
        hit=np.array([contains(s,a,b,gap) for s in g.canonical40])
        y=g.label.to_numpy();k=int(hit[y==1].sum());j=int(hit[y==0].sum());n=int((y==1).sum());m=int((y==0).sum())
        rows.append(dict(pair=pair,orientation=ori,gap=gap,word_A=a,word_B=b,lambda_weight=cob.loc[ori,col],selected_with_geometry=k,selected_n=n,input_with_geometry=j,input_n=m,
                         fisher_two_sided_p=fisher_exact([[k,n-k],[j,m-j]]).pvalue))
    pd.DataFrame(rows).to_csv(S/'target_geometry.csv',index=False);print(rows)
if __name__=='__main__':main()
