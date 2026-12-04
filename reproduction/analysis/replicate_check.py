"""Screen public run metadata and test moved references in a changed salt condition."""
import argparse, gzip, hashlib, json, sys, zlib, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parents[1];S=P/'data/binding'
O=S/'repeat_runs'
def metadata():
    O.mkdir(exist_ok=True)
    e=pd.read_csv(S/'PRJEB9797_metadata.tsv.gz',sep='\t')
    zero=pd.read_csv(S/'PRJEB20112_inputs.tsv.gz',sep='\t').set_index('sample_alias')
    names=e.sample_alias.str.extract(r'^(?P<TF>[^_]+)_(?P<construct>[^_]+)_3_(?P<batch>[^_]+)_(?P<tag>[ACGT]+40N[ACGT]+)$')
    e=e.join(names)
    plan=pd.read_csv(P/'data/atlas_inputs/experiments.csv').set_index('TF')
    atlas=pd.read_csv(S/'atlas_decisions.csv').dropna(subset=['threshold_exact'])
    items=[];runs={}
    for tf in sorted(set(atlas.tf1)|set(atlas.tf2)):
        first=plan.loc[tf,'first_run'];r=e[e.run_accession.eq(first)].iloc[0]
        pool=e[e.TF.eq(tf)&e.construct.eq(r.construct)&(e.read_count>=10000)&e.batch.ne(r.batch)]
        matched=pool[pool.sample_title.eq(r.sample_title)]
        salt=pool[pool.sample_title.eq('High salt concentration HT-SELEX sample '+tf+'_'+r.construct)]
        items.append(dict(TF=tf,first_run=first,first_title=r.sample_title,first_batch=r.batch,same_condition=len(matched),same_condition_runs=';'.join(matched.run_accession),high_salt_unmethylated=len(salt)))
        if tf in {'HOXC11','HOXA10','ERG'}:
            assert len(salt)==1
            h=salt.iloc[0];i=zero.loc['ZeroCycle_'+h.tag]
            for label,y in [(1,h),(0,i)]:
                runs[y.run_accession]=dict(TF=tf,label=label,run=y.run_accession,url='https://'+y.fastq_ftp,full_md5=y.fastq_md5)
    pd.DataFrame(items).to_csv(S/'same_condition_search.csv',index=False)
    pd.DataFrame(runs.values()).to_csv(O/'manifest.csv',index=False)
    return runs
def stream(rec):
    import requests
    run=rec['run'];url=rec['url']
    for attempt in range(3):
        try:
            # Fixed FASTQ record count. Some mirrors ignore HTTP Range.
            with requests.get(url,stream=True,headers={'Range':'bytes=0-1599999'},timeout=(15,45)) as r:
                r.raise_for_status(); decomp=zlib.decompressobj(31);buf=bytearray()
                for chunk in r.iter_content(65536):
                    buf.extend(decomp.decompress(chunk))
                    if buf.count(b'\n')>=40000:break
            lines=buf.splitlines();assert len(lines)>=40000,(run,len(lines))
            seq=[lines[i+1].decode() for i in range(0,40000,4) if lines[i].startswith(b'@') and lines[i+2].startswith(b'+')]
            assert len(seq)==10000
            content=('\n'.join(seq)+'\n').encode()
            (O/(run+'.seq.gz')).write_bytes(gzip.compress(content,mtime=0))
            return run,hashlib.sha256(content).hexdigest()
        except Exception:
            if attempt==2:raise
            time.sleep(2+attempt)
def score(runs):
    import torch
    import refmodels as rm
    bp=rm.bp;zs=pd.read_csv(P/'data/atlas_inputs/reference_gates.csv')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    feats={};results=[]
    for rec in runs.values():
        seq=gzip.decompress((O/(rec['run']+'.seq.gz')).read_bytes()).decode().splitlines()
        seen=set();seqs=[]
        for s in seq:
            if len(s)!=40 or set(s)-set('ACGT'):continue
            k=min(s,s.translate(str.maketrans('ACGT','TGCA'))[::-1])
            if k not in seen: seen.add(k);seqs.append(s)
        feats[rec['TF'],rec['label']]=bp.features(bp.encode(seqs),device)
    def logits(state,x):return rm.model_from_state(state).to(device)(x).detach().double().cpu().numpy()
    for pair in ['HOXC11_ERG','HOXA10_ERG']:
        row=pd.read_csv(S/'atlas_decisions.csv').set_index('pair').loc[pair]
        v=torch.load(P/'data/atlas_inputs/moved_models'/(pair+'.pt'),weights_only=True,map_location='cpu')
        for side,tf in zip('AB',pair.split('_')):
            for tag in ['v1','v2']:
                state=v['dual'][int(row.r_star),int(row.d_star),.01,tag][side]
                old=zs[zs.pair.eq(pair)&zs.TF.eq(tf)&zs.kind.eq('dual_'+tag)].iloc[0]
                norm=old['drop']-old.gain_selected
                gains=[];bce=[]
                for label in [0,1]:
                    x=feats[tf,label];zz=logits(v['centre'][side],x);zm=logits(state,x)
                    gains.append((zz-zm).mean())
                    bce.append((np.logaddexp(0,zm)-label*zm-np.logaddexp(0,zz)+label*zz).mean())
                results.append(dict(pair=pair,tf=tf,move=tag,unused_original_drop=old['drop'],unused_original_BCE=old.held_bce_rise,other_salt_drop=gains[1]+norm,other_salt_BCE=np.mean(bce),n_input=len(feats[tf,0][0]),n_selected=len(feats[tf,1][0])))
    out=pd.DataFrame(results);out['both_gates']=(out.other_salt_drop<=.02)&(out.other_salt_BCE<=.01)
    out.to_csv(S/'additional_batch_sensitivity.csv',index=False);print(out.to_string(index=False))
if __name__=='__main__':
    pa=argparse.ArgumentParser();pa.add_argument('--fetch',action='store_true');pa.add_argument('--metadata-only',action='store_true');a=pa.parse_args()
    runs=metadata()
    if a.fetch:
        with ThreadPoolExecutor(max_workers=4) as pool: hashes=dict(pool.map(stream,runs.values()))
        (O/'read_sha256.json').write_text(json.dumps(hashes,indent=2,sort_keys=True))
    if not a.metadata_only:score(runs)
