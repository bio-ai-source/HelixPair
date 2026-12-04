"""Target-labelled pilot with native ProBound binding modes, MODER fits and HelixPair."""
import ast
import gzip
import io
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.special import logsumexp
from sklearn.metrics import average_precision_score
from torch import nn
from cap_stress import Predictor,take

ROOT=Path(__file__).resolve().parents[1]/"data/binding"
DATA=ROOT/"target_labels"


def moder_score(sequences,y,train,folder):
    text=(folder/'fit.log').read_text()
    get=lambda key:re.search(key+r" (.*)",text[text.rfind("Results:"):]).group(1)
    q=np.array(ast.literal_eval(get("Background distribution:")))
    bg=float(get("Background lambda is"))
    mono=np.array(ast.literal_eval(get("Fixed lambdas are")))
    p=[np.loadtxt(folder/'fitted'/f'TF{i}.pfm') for i in range(2)]
    c=pd.read_csv(folder/'fitted'/'TF0-TF1.cob',sep='\t',index_col=0)
    components=list(zip(p,mono))
    for ori,weights in c.iterrows():
        a=p[0] if ori[0]=='H' else p[0][::-1,::-1]
        b=p[1] if ori[1]=='T' else p[1][::-1,::-1]
        for ds,lam in weights.items():
            if lam<=0:continue
            d=int(ds);m=np.ones((4,a.shape[1]+b.shape[1]+d))
            m[:,:a.shape[1]]*=a;m[:,-b.shape[1]:]*=b;m/=m.sum(0)
            dev=folder/'fitted'/f'TF0-TF1.{ori}.{d}.dev'
            if dev.is_file():m+=np.loadtxt(dev)
            m=np.maximum(m,0);m/=m.sum(0)
            components.append((m,lam))
    assert abs(sum(v for _,v in components)+bg-1)<1e-3
    x=np.array([["ACGT".index(ch) for ch in seq] for seq in sequences])
    qin=np.bincount(x[train[y[train]==0]].ravel(),minlength=4)+.5;qin/=float(qin.sum())
    z=np.full(len(x),np.log(bg))
    for m,lam in components:
        length=m.shape[1]
        windows=np.lib.stride_tricks.sliding_window_view(x,length,axis=1)
        # Average over possible starts and both strands for each learnt PWM.
        strands=[]
        for mat in (m,m[::-1,::-1]):
            logm=np.log(np.maximum(mat,1e-300)/q[:,None])
            strands.append(logsumexp(logm[windows,np.arange(length)].sum(2),axis=1))
        z=np.logaddexp(z,np.log(lam)+np.logaddexp(*strands)-np.log(2*windows.shape[1]))
    return z+np.log(q/qin)[x].sum(1)


def probound_score(sequences,y,train,seeds,device):
    import pyprobound as pb
    alphabet=pb.alphabets.DNA()
    table=pb.CountTable(pd.DataFrame(np.ones((len(sequences),2)),index=sequences),alphabet=alphabet)
    x=table.seqs.to(device);y=torch.tensor(y,dtype=torch.float32,device=device)
    modes=[]
    for seed in seeds:
        psam=pb.layers.PSAM(len(seed),alphabet=alphabet,seed=[seed],normalize=False,information_threshold=0.)
        modes.append(pb.Mode.from_psam(psam,table,normalize=False))
    spacing=pb.Spacing(modes[0].key(),modes[1].key(),max_spacing=10,max_overlap=3,normalize=False)
    coop=pb.Cooperativity(spacing,*modes,normalize=False).to(device)
    spacing.log_spacing.requires_grad_(True)
    for m in modes:
        for v in m.layers[0].layer_spec.betas.values():v.requires_grad_(True)
    mix=nn.Parameter(torch.zeros(4,device=device));intercept=nn.Parameter(torch.tensor(0.,device=device))
    scale=nn.Parameter(torch.tensor(0.,device=device))
    def components(xx):
        a,b=[m(xx) for m in modes];return torch.stack((torch.zeros_like(a),a,b,coop(xx)),1)
    with torch.no_grad():offset=components(x[train[:32]]).mean(0)
    def score(xx):return torch.logsumexp(components(xx)-offset+mix,1)*scale.exp()+intercept
    opt=torch.optim.Adam([v for v in coop.parameters() if v.requires_grad]+[mix,intercept,scale],lr=.014)
    rng=np.random.default_rng(81208);yhat=nn.BCEWithLogitsLoss()
    for _ in range(16):
        for ids in np.array_split(rng.permutation(train),8):
            opt.zero_grad();loss=yhat(score(x[ids]),y[ids]);loss.backward();opt.step()
    assert spacing.log_spacing.detach().std()>1e-5
    with torch.no_grad():
        return torch.cat([score(xx) for xx in x.split(96)]).cpu().numpy()


def run():
    d=pd.read_csv(DATA/'reads.csv.gz');seeds=json.loads((DATA/'seeds.json').read_text())
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(2); spec=json.loads((ROOT/'prediction_inputs/spec.json').read_text())
    ref=torch.load(ROOT/'prediction_inputs/reference.pt',map_location=device,weights_only=True)
    # Load the archived tensor once before PyTorch seeks within its records.
    with gzip.open(DATA / "paired.pt.gz", "rb") as packed:
        all_inputs = torch.load(io.BytesIO(packed.read()), map_location=device, weights_only=True)
    out=[]; rows=[]
    for pair,g in d.groupby('pair'):
        torch.manual_seed(81208)
        x=g.canonical40.tolist();y=g.label.to_numpy().astype(float)
        tr=np.flatnonzero(g.fold.to_numpy()=='train');te=np.flatnonzero(g.fold.to_numpy()=='test')
        inputs=take(all_inputs,g.index.to_numpy());assert np.array_equal(inputs['labels'].cpu().numpy(),y)
        model=Predictor(spec['spec'],spec['offset'],inputs['geometry_features'][tr].cpu(),ref).to(device)
        model.ref.requires_grad_(False);model.eval()
        with torch.no_grad(): zz=torch.cat([model(take(inputs,j)) for j in np.array_split(np.arange(len(g)),12)]).cpu().numpy()
        logits={'HelixPair monomer prior':zz}
        opt=torch.optim.AdamW(model.head.parameters(),lr=.0003,weight_decay=.01)
        rng=np.random.default_rng(81208)
        for _ in range(10):
            model.train()
            for ids in np.array_split(rng.permutation(tr),8):
                opt.zero_grad();est=model(take(inputs,ids));nn.functional.binary_cross_entropy_with_logits(est,inputs['labels'][ids]).backward();torch.nn.utils.clip_grad_norm_(model.head.parameters(),1);opt.step()
        model.eval()
        with torch.no_grad():logits['HelixPair target-trained residual']=torch.cat([model(take(inputs,j)) for j in np.array_split(np.arange(len(g)),12)]).cpu().numpy()
        logits['ProBound monomers + cooperativity']=probound_score(x,y,tr,[seeds[t] for t in pair.split('::')],'cpu')
        logits['MODER monomers + dimer mixture']=moder_score(x,y,tr,DATA/pair.replace('::','_'))
        for name,z in logits.items():
            # Same orientation-preserving training-only logistic calibration for the balanced held-out readout.
            from scipy.optimize import minimize
            def loss(v):
                zz=v[0]*z[tr]+v[1]
                return (np.logaddexp(0,zz)-y[tr]*zz).mean()+1e-6*v[0]**2
            fit=minimize(loss,[1.,-np.median(z[tr])],bounds=[(1e-8,1000),(None,None)],method='L-BFGS-B')
            assert fit.success,fit.message
            pred=fit.x[0]*z[te]+fit.x[1]
            out.append(dict(pair=pair,model=name,train=len(tr),test=len(te),AP=average_precision_score(y[te],z[te]),BCE=(np.logaddexp(0,pred)-y[te]*pred).mean()))
            rows.extend(dict(pair=pair,model=name,row_id=r,label=int(t),raw_score=float(h),calibrated_logit=float(k)) for r,t,h,k in zip(g.row_id.to_numpy()[te],y[te],z[te],pred))
        print(pair,out[-2:],flush=True)
    pd.DataFrame(out).to_csv(ROOT/'target_comparison.csv',index=False)
    pd.DataFrame(rows).to_csv(ROOT/'target_predictions.csv.gz',index=False,compression={'method':'gzip','mtime':0})


if __name__=='__main__':run()
