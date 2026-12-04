"""Same-fold predictor comparison and protein/construct stratification on four-state data."""
import itertools
import os
from pathlib import Path
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

OUT=Path(__file__).resolve().parents[1]/"data/binding"
CAL="CATTGTTGGCGGCATGCTAAT"


def features(d):
    bases=np.array([[list("ACGT").index(b) for b in s] for s in d["insert"]])
    one=np.eye(4)[bases];parts=[one.reshape(len(d),-1)]
    for i,j in itertools.combinations(range(21),2):
        parts.append((one[:,i,:,None]*one[:,j,None,:]).reshape(len(d),16))
    parts.append(np.column_stack([(d.spacer+1)/7,d.orientation.str[0]=="R",d.orientation.str[1]=="R",d.left_start/57,d.right_start/57]))
    x=np.column_stack(parts);return x-x[d["insert"].eq(CAL)][0]


def main():
    s=OUT/"coop_inputs"
    levels=pd.read_csv(s/"levels.csv.gz");folds=pd.read_csv(s/"folds.csv.gz")
    edges=pd.read_csv(s/"edges.csv.gz");pred={}; maxdiff=0.
    torch.set_num_threads(3)
    dev="cuda" if torch.cuda.is_available() else "cpu"
    for pair,d in levels.groupby("pair"):
        d=d.reset_index(drop=True); lookup=pd.Index(d.case)
        x=features(d); y=d[["H","M"]].to_numpy()
        for k,g in folds[folds.pair.eq(pair)].groupby("fold"):
            tr=lookup.get_indexer(g[g.role.eq("train")].case);te=lookup.get_indexer(g[g.role.eq("test")].case)
            assert min(tr)>=0 and min(te)>=0 and not set(tr)&set(te)
            assert np.isfinite(y[tr]).all()
            # A single linear smoother applied to H, M and H-M.
            smoother=(x[te]@x[tr].T)@np.linalg.solve(x[tr]@x[tr].T+np.eye(len(tr)),np.eye(len(tr)))
            z,ref=(smoother@y[tr]).T
            maxdiff=max(maxdiff,float(np.max(np.abs(z-ref-smoother@(y[tr,0]-y[tr,1])))))
            torch.manual_seed(1201)
            net=torch.nn.Sequential(torch.nn.Linear(x.shape[1],32),torch.nn.ReLU(),torch.nn.Linear(32,1)).to(dev)
            opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
            train=torch.tensor(x[tr],dtype=torch.float32,device=dev);target=torch.tensor(y[tr,0],dtype=torch.float32,device=dev)
            for _ in range(80):
                loss=(net(train).flatten()-target).square().mean();opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad(): neural=net(torch.tensor(x[te],dtype=torch.float32,device=dev)).flatten().cpu().numpy()
            for pos,idx in enumerate(te):pred[pair,d.case[idx]]=(z[pos],ref[pos],neural[pos])
    def delta(col):return np.array([pred[r.pair,r.target][col]-pred[r.pair,r.source][col] for r in edges.itertuples()])
    z,ref,nn=[delta(i) for i in range(3)]
    errors={"smoother_linearity":maxdiff,"ridge_total_replay":float(np.abs(z-edges.total_edit).max()),
            "ridge_residual_replay":float(np.abs(z-ref-edges.dS_predicted).max())}
    assert max(errors.values())<1e-5,errors
    edges["ridge"]=z-edges.dM_measured
    edges["neural"]=nn-edges.dM_measured
    rows=[]
    for panel,g in edges.groupby("panel"):
        g=g[g.obs_dS.abs()>=.1].copy()
        for subset,d in [("all",g),*g.groupby("pair")]:
            chosen={}
            for metric in ["ridge","neural","dS_predicted","dS_bio_import","dS_probound_import"]:
                hit=np.sign(d[metric])==np.sign(d.obs_dS)
                cells=d.assign(hit=hit).groupby(["pair","background"]).hit.mean().groupby("background").mean()
                chosen[metric]=cells
            chosen["neural_minus_ridge"]=chosen["neural"]-chosen["ridge"]
            for metric,cells in chosen.items():
                rng=np.random.default_rng(1201)
                arr=cells.to_numpy(); vals=arr[rng.integers(len(arr),size=(4000,len(arr)))].mean(axis=1)
                rows.append(dict(panel=panel,protein=subset,predictor=metric,edits=len(d),backgrounds=len(arr),
                                 accuracy_or_difference=arr.mean(),lower=np.quantile(vals,.025),upper=np.quantile(vals,.975)))
    pd.DataFrame(rows).to_csv(OUT/"coop_comparison.csv",index=False)
    import json
    (OUT/"coop_identity.json").write_text(json.dumps(errors,indent=2))
    print(errors);print(pd.DataFrame(rows).query("protein=='all'")[["panel","predictor","accuracy_or_difference","lower","upper"]].round(3).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=2):main()
