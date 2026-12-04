"""Independently rescore saved reference pairs and crossed/single-end moves on new draws."""
import argparse
import json
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PACKAGE = Path(__file__).resolve().parents[1]
import exact_core as ec

CENTRE = "refit_first_seed11"
DEFAULT_PAIRS = ("ETV2_TBX6", "SPIB_FLI1", "TGIF2_RFX3", "HOXC11_ERG", "HOXA10_ERG", "ETV5_ISX", "ETV4_ISX")


def evaluate(pair, device, cap, out):
    src = PACKAGE / "data/atlas_inputs"
    atlas = pd.read_csv(src / "fits.csv").set_index("pair")
    row = atlas.loc[pair]
    r, d = int(row.r_star), int(row.d_star)
    rows = [tuple(s.split(".")) for s in row.kmers.split(";")]
    moved = torch.load(src / "moved_models" / (pair + ".pt"), weights_only=True, map_location="cpu")
    forms = {}
    for side, tf in zip("AB", (row.tf1, row.tf2)):
        states = torch.load(PACKAGE / "data/binding/recheck_bank" / (tf + ".pt"), weights_only=True, map_location="cpu")
        forms[side] = dict(states)
        forms[side]["centre"] = moved["centre"][side]
        for variant in ("v1", "v2"):
            forms[side][variant] = moved["dual"][r,d,0.01,variant][side]
        for name, zeta in (("loose", .01), ("tight", .0025)):
            forms[side][name] = moved["classification"][r,d,zeta][side]
    # Select the largest historical discrete combination on the original sample,
    # then evaluate it, the original moves and the crosses on the independent sample.
    candidates = pd.read_csv(src / "discrete_references.csv.gz")
    candidates = candidates[candidates.pair.eq(pair)]
    old = candidates.loc[candidates.delta.idxmax()]
    historical = (old["model_A"], old["model_B"])
    combos = list(itertools.product(("centre","v1","v2"), repeat=2))
    combos += [("loose","loose"), ("tight","tight"), historical]
    combos = list(dict.fromkeys(combos))
    proposed = [("centre","centre"), ("loose","loose"), ("tight","tight"), ("v1","v1"), ("v2","v2"), historical]
    components = [(a,b,1/len(proposed)) for a,b in proposed]
    prop = ec.Proposal(forms["A"], forms["B"], components, row.barcode, device)
    models = {f"{s}/{name}":ec.rm.model_from_state(forms[s][name]).to(device).eval()
              for s, names in zip("AB", zip(*combos)) for name in set(names)}
    seed = json.loads((src / "rescore_seeds.json").read_text())[pair]
    gen = torch.Generator(device=device).manual_seed(seed)
    star, bg, ns, nb = ec.unit_masks(len(rows), r, d, device)
    sums = np.zeros((len(combos),5))
    samples = 0
    while samples < cap:
        block = ec.Reads(prop, rows, models, device)
        block.add(min(250000,cap-samples), gen)
        samples += block.drawn
        if block.n:
            occ = block.matrix().double()
            xs, xb = occ @ star, occ @ bg
            for j,(a,b) in enumerate(combos):
                w = (block.cat("A/"+a).double() + block.cat("B/"+b).double() - block.log_density().double()).exp()
                u,v = w*xs,w*xb
                sums[j] += torch.stack([u.sum(),v.sum(),u.square().sum(),v.square().sum(),(u*v).sum()]).cpu().numpy()
        del block
        if samples >= 1000000 and (sums[:,0]**2 >= 400*sums[:,2]).all() and (sums[:,1]**2 >= 400*sums[:,3]).all() and (sums[:,:2]>0).all():
            break
    records = []
    for (a,b), (u,v,uu,vv,uv) in zip(combos,sums):
        delta = np.log((u/ns)/(v/nb)) if min(u,v)>0 else np.nan
        se = np.sqrt(max(0,uu/u**2 + vv/v**2-2*uv/(u*v))) if min(u,v)>0 else np.nan
        records.append(dict(pair=pair,A=a,B=b,delta=delta,mc_se=se,ess_star=u*u/uu if uu else 0,
                            ess_bg=v*v/vv if vv else 0,draws=samples,seed=seed,
                            historical=(a,b)==historical, count_threshold=row.C_overall-3.29*row.se_overall))
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(records).to_csv(out/(pair+".csv"),index=False)
    print(pair, samples, "minimum preferred ESS", round(min(q["ess_star"] for q in records)), flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs",nargs="+",default=DEFAULT_PAIRS)
    p.add_argument("--max-draws",type=int,default=16000000)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out",type=Path,default=PACKAGE/"data/binding/independent_IS")
    args=p.parse_args()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    with torch.no_grad():
        for pair in args.pairs:
            evaluate(pair,torch.device(args.device),args.max_draws,args.out)
