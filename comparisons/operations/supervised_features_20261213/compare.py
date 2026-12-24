"""Frozen, split-specific DeepCRE activations. Paired downstream sensitivity analysis."""
from check import *
import time
def aggregate(g,s):
    ix={i:j for j,i in enumerate(g)}; rel=[]
    for name in ['ppi','tf']:
        q=torch.load(f'cross_species_v2/network_sources/processed/graphs/{s}_{name}_strict.pt',map_location='cpu',weights_only=False)
        assert not q.get('contains_expression_derived_edges',True) and not q.get('contains_coexpression_edges',True)
        ids=[str(j).split('.')[0] for j in q['gene_ids']];assert len(set(ids))==len(ids)
        idx=np.array([ix.get(i,-1) for i in ids])
        a,b=idx[q['edge_index'].numpy()]
        ok=(a>=0)&(b>=0)&(a!=b)
        z=np.c_[a[ok],b[ok]]
        if not q['directed']:z=np.concatenate([z,z[:,::-1]])
        z=np.unique(z,axis=0)
        assert len(z)>100 and (bool(q['directed'])==(name=='tf'))
        rel.append(z)
    return rel
def inputs(x,edges,k,randomize):
    perm=torch.randperm(len(x),generator=torch.Generator().manual_seed(k+19073)).numpy()
    views=[]
    for z in edges:
        a,b=(perm[z] if randomize else z).T
        v=torch.zeros_like(x)
        for j in range(0,len(a),8192):
            v.index_add_(0,torch.from_numpy(b[j:j+8192]),x[a[j:j+8192]])
        n=torch.from_numpy(np.bincount(b,minlength=len(x)))[:,None]
        views.append(v/n.clamp_min(1))
    return torch.cat((x,*views),dim=1)
def fit(mx,y,tr,va,k,use):
    torch.manual_seed(k)
    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            nn=torch.nn
            self.head=nn.Sequential(nn.Linear(64,32),nn.GELU(),nn.Linear(32,1))
            self.K=nn.Linear(64,16,bias=False)
            self.Q=nn.Linear(64,16,bias=False)
            self.A=nn.ModuleList([nn.Linear(64,64,bias=False) for _ in range(2)])
            self.V=nn.Linear(64,64,bias=False)
            self.proj=nn.Linear(128,64,bias=False)
        def forward(self,x):
            h,p,t=x.split(64,dim=1)
            if use:
                key=self.K(h)
                def branch(v):return self.V(v)*torch.sigmoid((self.Q(v)*key).sum(1,keepdim=True)/4.)
                h=h+self.proj(torch.cat([branch(self.A[0](p)),branch(self.A[1](t))],dim=1))
            return self.head(h).view(-1)
    m=M()
    o=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001)
    yt=torch.tensor(y,dtype=torch.float32);mu=yt[tr].mean();sd=yt[tr].std(unbiased=False)
    yt=(yt-mu)/sd
    gen=torch.Generator().manual_seed(10009+k)
    best=float('inf'); ii=torch.where(torch.from_numpy(tr))[0]
    for ep in range(1,81):
        m.train()
        for j in ii[torch.randperm(len(ii),generator=gen)].split(1024):
            o.zero_grad(set_to_none=True)
            loss=(m(mx[j])-yt[j]).square().mean()
            loss.backward()
            o.step()
        m.eval()
        with torch.no_grad():val=(m(mx[va])-yt[va]).square().mean().item()
        if val<best:
            best=val;at=ep;save={a:p.clone() for a,p in m.state_dict().items()}
        elif ep-at>=10:break
    m.load_state_dict(save)
    with torch.no_grad():return (m(mx)*sd+mu).numpy(),at
def run(s,k):
    g,y,tr,va,te=split(s,k)
    a=np.load(D/f'{s}_{k}.npz')
    assert np.array_equal(a['ids'],g)
    x=torch.from_numpy(a['x'])
    x=((x-x[tr].mean(0))/x[tr].std(0,unbiased=False).clamp_min(.0001)).clamp(-20,20)
    edges=aggregate(g,s)
    original=get(H/f'UpdatedBaselines/results/sequence_models/{s}/deepcre/seed_{k}/test_predictions.csv',np.array(g)[te],y[te])
    res={'published':score(y[te],original)}
    opt={};saved={}
    for mode in ['sequence_only','randomized_graph','hgnt']:
        mx=inputs(x,edges,k,mode=='randomized_graph')
        pred,epoch=fit(mx,y,tr,va,k,mode!='sequence_only')
        assert np.isfinite(pred).all()
        res[mode]=score(y[te],pred[te]);opt[mode]=epoch;saved[mode]=pred[te]
    audit=[float(a['maxerr']),float(a['corr']),[len(q) for q in edges],opt]
    obj=['DeepCRE',s,k,int(te.sum()),res,audit]
    np.savez(D/f'paired_{s}_{k}.npz',**saved)
    (D/f'metrics_{s}_{k}.json').write_text(json.dumps(obj))
    report(obj)
if __name__=='__main__':
    for k in (42,456,1024):
        for s in ['human','mouse']:
            if (D/f'metrics_{s}_{k}.json').exists():continue
            for _ in range(300):
                if (D/f'{s}_{k}.npz').is_file():break
                time.sleep(5)
            else:raise RuntimeError('Missing checkpoint features')
            time.sleep(2)
            import torch
            torch.set_num_threads(1)
            run(s,k)

