"""Family- and input-run-disjoint pair-label stress test, with a known single-factor prior."""
import copy
import json
import os
from pathlib import Path
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from cap_backbone import Residual, SingleReference

ROOT=Path(__file__).resolve().parents[1]/"data/binding"
SRC=ROOT/"prediction_inputs"
IDS=("family_id","subfamily_id","paralog_id","tf_id")
EPOCHS=10
SEED=11


class Predictor(nn.Module):
    def __init__(self,spec,offset,geometry,ref):
        super().__init__()
        self.ref=SingleReference(spec)
        self.ref.load_state_dict(ref)
        self.offset=offset
        self.head=Residual("anchor_candidate",{"mean":geometry.mean(0),"scale":geometry.std(0,unbiased=False).clamp_min(.01)})
        nn.init.zeros_(self.head.readout[-1].weight);nn.init.zeros_(self.head.readout[-1].bias)

    def features(self,b):
        z=0.;out=dict(b)
        for side in ("left","right"):
            emb=self.ref.embedding(**{k:b[side+"_"+k] for k in IDS})
            mono=self.ref.monomer_head
            lat=mono._offset_latents(b[side+"_anchor_offsets"],emb)
            energy,weights=mono._marginalize(lat,emb,use_anchor_refinement=self.ref.use_anchor_refinement)
            z=z-energy+self.offset
            out[side+"_embedding"]=emb
            out[side+"_latent"]=(weights.unsqueeze(-1)*lat).sum(1)
        return z,out

    def forward(self,b):
        z,features=self.features(b)
        return z+self.head(features,torch.arange(len(z),device=z.device))


def take(b,idx):
    return {k:v[idx] for k,v in b.items()}


def single(model,b):
    return model.ref(b["anchor"],**{k:b[k] for k in IDS})+model.offset


def across(z,y):return float(np.mean(np.logaddexp(0,z)-y*z))


def main():
    if not (SRC/"paired.pt").is_file():
        import subprocess
        import sys
        subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1]/"data_prep/rebuild_cap.py")], check=True)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    device="cuda" if torch.cuda.is_available() else "cpu"
    meta=pd.read_csv(SRC/"cohort.csv.gz")
    def load(name):return torch.load(SRC/name,map_location=device,weights_only=True)
    b=load("paired.pt"); ref=load("reference.pt");spec=json.loads((SRC/"spec.json").read_text())
    mono={k:load(k+".pt") for k in ("train","valid")};mono_meta={k:pd.read_csv(SRC/(k+"_rows.csv")) for k in mono}
    fam=lambda v:set(part.strip() for part in v.split(";"))
    meta["families"]=[fam(x)|fam(y) for x,y in zip(meta.family1,meta.family2)]
    taxonomy=dict(zip(meta.tf1,meta.family1))|dict(zip(meta.tf2,meta.family2))
    target=meta[meta.source.eq("target")].copy()
    target["group"]=[" / ".join(sorted(v)) for v in target.families]
    validation_order = json.loads((SRC / 'validation_order.json').read_text())
    rank = {pair: i for i, pair in enumerate(validation_order)}
    out=[]; splits=[]
    for group,test in target.groupby("group"):
        excluded=set.union(*test.families); controls=set(test.input_run)
        candidates=meta[meta.source.eq("development")&~meta.families.map(lambda f:bool(f&excluded))&~meta.input_run.isin(controls)]
        ordered=sorted(candidates.pair.unique(),key=rank.__getitem__)
        if len(ordered)<2: raise ValueError("Insufficient source pairs: "+group)
        valid=set(ordered[:max(1,len(ordered)//4)])
        train=candidates[~candidates.pair.isin(valid)];va=candidates[candidates.pair.isin(valid)]
        assert not set(train.input_run)&controls and not set.union(*candidates.families)&excluded
        assert not (set(candidates.tf1)|set(candidates.tf2))&(set(test.tf1)|set(test.tf2))
        splits.append(dict(fold=group,train=sorted(train.pair.unique()),valid=sorted(valid),test=sorted(test.pair.unique()),
                           source_runs=sorted(candidates.input_run.unique()),target_runs=sorted(controls)))
        t=np.array(train.index);vi=np.array(va.index);ti=np.array(test.index)
        mm={}
        for name,g in mono_meta.items():
            keep=[j for j,tf in enumerate(g.pair) if tf in taxonomy and not fam(taxonomy[tf])&excluded]
            mm[name]=take(mono[name],keep)
        criterion=nn.BCEWithLogitsLoss()
        torch.manual_seed(SEED)
        base=Predictor(spec["spec"],spec["offset"],b["geometry_features"][t].cpu(),ref).to(device)
        with torch.no_grad():
            teacher=single(base,mm["train"]).sigmoid()
            teacher_bce=float(criterion(single(base,mm["valid"]),mm["valid"]["labels"]))
        def predict(model,idx):
            model.eval()
            with torch.no_grad():
                return np.concatenate([model(take(b,s)).cpu().numpy() for s in np.array_split(idx,max(1,int(np.ceil(len(idx)/256))))])
        for method,replay,freeze in [("frozen",False,True),("pair_only",False,False),("replay",True,False),("generic",False,True)]:
            torch.manual_seed(SEED);rng=np.random.default_rng(120111); replay_rng=np.random.default_rng(120112)
            model=copy.deepcopy(base)
            if method=="generic":
                with torch.no_grad():
                    z,features=model.features(take(b,np.r_[t,vi,ti]))
                    l=features["left_embedding"];r=features["right_embedding"]
                    matrix=torch.cat((features["interface_tensor"].flatten(1),l*r,l,r,features["geometry_features"],features["left_latent"],features["right_latent"]),dim=1)
                    matrix=(matrix-matrix[:len(t)].mean(0))/matrix[:len(t)].std(0,unbiased=False).clamp_min(.01)
                    all_ix=np.r_[t,vi,ti];cached=torch.zeros((len(meta),matrix.shape[1]),device=device);cached[all_ix]=matrix
                    anchor=torch.zeros(len(meta),device=device);anchor[all_ix]=z
                head=nn.Sequential(nn.Linear(matrix.shape[1],302),nn.GELU(),nn.Linear(302,1)).to(device)
                nn.init.zeros_(head[-1].weight);nn.init.zeros_(head[-1].bias)
                def logits(ix):return anchor[ix]+head(cached[ix]).squeeze(-1)
            else:
                if freeze: model.ref.requires_grad_(False)
                def logits(ix):return model(take(b,ix))
            opt=torch.optim.AdamW(head.parameters() if method=="generic" else model.parameters(),lr=.0003,weight_decay=.01)
            choices=["free"] if freeze else ["free","gate"]
            best={k:(np.inf,None,0,0.) for k in choices}
            for epoch in range(EPOCHS+1):
                model.eval()
                with torch.no_grad():
                    mb=float(criterion(single(model,mm["valid"]),mm["valid"]["labels"]))
                    val=np.concatenate([logits(v).cpu().numpy() for v in np.array_split(vi,max(1,len(vi)//256))])
                    score=across(val,meta.loc[vi,"label"].to_numpy())
                    for k in choices:
                        if score<best[k][0] and (k=="free" or mb-teacher_bce<=.01):
                            state=copy.deepcopy((head if method=="generic" else model).state_dict())
                            best[k]=(score,state,epoch,mb-teacher_bce)
                if epoch==EPOCHS: break
                model.train()
                for ix in np.array_split(rng.permutation(t),int(np.ceil(len(t)/128))):
                    loss=criterion(logits(ix),b["labels"][ix])
                    if replay:
                        mi=replay_rng.integers(0,len(teacher),128)
                        prediction=single(model,take(mm["train"],mi))
                        loss=loss+.5*criterion(prediction,mm["train"]["labels"][mi])+.5*criterion(prediction,teacher[mi])
                    opt.zero_grad();loss.backward()
                    nn.utils.clip_grad_norm_(head.parameters() if method=="generic" else model.parameters(),1.);opt.step()
            for k,(_,state,epoch,rise) in best.items():
                (head if method=="generic" else model).load_state_dict(state)
                model.eval()
                with torch.no_grad(): zz=np.concatenate([logits(v).cpu().numpy() for v in np.array_split(ti,max(1,len(ti)//256))])
                for pair,q in test.assign(logit=zz).groupby("pair"):
                    out.append(dict(fold=group,pair=pair,method=method if freeze else method+"_"+k,
                                    n=len(q),BCE=across(q.logit.to_numpy(),q.label.to_numpy()),AP=average_precision_score(q.label,q.logit),
                                    epoch=epoch,valid_single_rise=rise,input_in_pretraining=bool(q.in_monomer_run_bank.iloc[0])))
        print(group,len(test.pair.unique()),len(ordered),flush=True)
    pd.DataFrame(out).to_csv(ROOT/"cap_disjoint.csv",index=False)
    (ROOT/"cap_disjoint_splits.json").write_text(json.dumps(splits,indent=2))
    print(pd.DataFrame(out).groupby("method")[["BCE","AP"]].mean())


if __name__=="__main__":main()
