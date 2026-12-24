from pathlib import Path
import csv,numpy as np,time,sys,json,os
from collections import defaultdict
D=Path(__file__).resolve().parent
H=Path("new_human_mouse")
E=Path("encoder_baselines/Results_Enformer_Original_MiniBatch_Graph_Full")
def rows(p):
    with p.open() as fh: return list(csv.DictReader(fh))
def score(y,p):
    def rank(v):
        _,inv,counts=np.unique(v,return_inverse=True,return_counts=True)
        return (np.cumsum(counts)-counts*.5)[inv]
    return [float(np.corrcoef(y,p)[0,1]),float(1-((y-p)**2).sum()/((y-y.mean())**2).sum()),float(np.corrcoef(rank(y),rank(p))[0,1])]
def get(p,g,y):
    a=rows(p); b={i['gene_id']:i for i in a}
    assert len(a)==len(b)==len(g) and set(g)==set(b)
    assert np.allclose(y,[float(b[i]['label']) for i in g],atol=3e-6,rtol=1e-6)
    return np.array([float(b[i]['prediction']) for i in g])
def split(s,k):
    a=rows(H/f'Results_NT_Frozen_MLP_ProteinCoding_ThreeSeed_ChrSplit/{s}/sequence_only/seed_{k}/target_manifest.csv')
    g=[i['gene_id'] for i in a]; y=np.array([float(i['label']) for i in a])
    assert len(g)==len(set(g))
    m=[np.array([i['split']==t for i in a]) for t in ('train','val','test')]
    assert np.all(sum(m)==1)
    return g,y,*m
def report(x):print(json.dumps(x),flush=True)
def en():
    for s in ['human','mouse']:
        for k in [42,456,1024]:
            g,y,_,_,te=split(s,k); ids=np.array(g)[te]; y=y[te]
            vals={}
            for a in ['sequence_only','hgnt','randomized_graph']:
                p=get(E/f'{s}/{a}/seed_{k}/test_predictions.csv',ids,y)
                st=score(y,p)
                r=next(i for i in rows(E/'performance_by_seed.csv') if (i['species'],i['mode'],int(i['seed']))==(s,a,k))
                assert np.allclose(st,[float(r[j]) for j in ['pearson','r2','spearman']],atol=5e-6)
                vals[a]=st
            ref=get(H/f'UpdatedBaselines/results/enformer/{s}/enformer/seed_{k}/test_predictions.csv',ids,y)
            vals['published']=score(y,ref)
            report(['Enformer',s,k,len(y),vals])
def cre(s,k):
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(1)
    g,y,tr,va,te=split(s,k)
    base=H/f'UpdatedBaselines/results/sequence_models/{s}/deepcre/seed_{k}'
    meta=json.loads((base/'result.json').read_text())
    state=torch.load(base/'best.pt',map_location='cpu',weights_only=False)['state_dict']
    assert meta['seed']==k and meta['target_count']==len(g)
    orig=get(base/'test_predictions.csv',np.asarray(g)[te],y[te])
    f=H/('UpdatedBaselines/inputs/human_3kb_targets.pt' if s=='human' else 'precomputed_sequences/mouse_sequences.pt')
    z=torch.load(f,map_location='cpu',weights_only=False,mmap=True)
    idx={str(j).split('.')[0]:i for i,j in enumerate(z['target_genes'])}
    assert len(idx)==len(z['target_genes'])
    loc=np.array([idx[i] for i in g])
    result=D/f'{s}_{k}.npz'
    if not result.exists():
        ts=time.time()
        xs=[]
        with torch.inference_mode():
            for b in range(0,len(g),16):
                x=z['sequences'][loc[b:b+16]].float()
                for j in (1,2,3):
                    for l in (0,2):
                        q=f'conv{j}.{l}.'
                        x=F.conv1d(x,state[q+'weight'],state[q+'bias'],padding=4).relu_()
                    x=F.max_pool1d(x,8,8)
                x=x.flatten(1)
                for l in [0,3]:
                    q=f'fc.{l}.'
                    x=F.linear(x,state[q+'weight'],state[q+'bias']).relu_()
                xs.append(x.numpy())
                if b in [160,4096,12288]:report(['timing',s,k,b,round(time.time()-ts,1)])
        X=np.vstack(xs)
        p=(X@state['fc.5.weight'].numpy().T+state['fc.5.bias'].numpy()).ravel()*float(meta['label_train_std'])+float(meta['label_train_mean'])
        err=abs(p[te]-orig); report(['QC',s,k,err.max(),np.corrcoef(p[te],orig)[0,1]])
        assert np.corrcoef(p[te],orig)[0,1]>.999 and np.isfinite(X).all() and X.shape==(len(g),64)
        np.savez(result,x=X,ids=np.array(g),maxerr=err.max(),corr=np.corrcoef(p[te],orig)[0,1])
if __name__=='__main__':
    en()
    for k in (42,456,1024):
        for s in ['human','mouse']:cre(s,k)

