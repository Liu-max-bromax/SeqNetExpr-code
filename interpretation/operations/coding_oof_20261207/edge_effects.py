"""Exact two-layer GCN edge deletions by updating only affected normalization terms (FP32)."""
import numpy as np
import scipy.sparse as sparse
import torch
from torch.nn import functional as F


class Relation:
    def __init__(self,adapter,seq,name):
        self.name=name
        idx=adapter.graph[name][0]; n=len(seq)
        self.first,self.second=adapter.model.downstream.convolutions[name].layers
        u,v=idx.cpu().numpy()
        self.raw_indegree=np.bincount(v,minlength=n)
        nonself=u!=v;u,v=u[nonself],v[nonself]
        a=sparse.csr_matrix((np.ones(len(u),np.float32),(v,u)),shape=(n,n))
        assert a.nnz==len(u)
        self.present=self.raw_indegree>0
        self.a=(a+sparse.eye(n,format="csr",dtype=np.float32)).tocsr()
        self.a.sort_indices()
        self.degree=np.diff(self.a.indptr)
        self.z=self.first.lin(seq)
        self.first_base=self.first(seq,idx)-self.first.bias
        self.g=F.elu(self.second(F.elu(self.first_base+self.first.bias),idx))

    def edits(self,i):
        p=self.a.indices[self.a.indptr[i]:self.a.indptr[i+1]]
        selfpos=int(np.searchsorted(p,i))
        others=np.flatnonzero(p!=i)
        if not len(others):return
        d=self.degree[p]; inv=d.astype(np.float64)**-.5
        dev=self.z.device
        def ar(x):return torch.as_tensor(x,dtype=torch.float32,device=dev)
        nodes=torch.tensor(p.astype(np.int64),device=dev)
        adjacency=self.a[p][:,p].tocsc()
        for ix in range(0,len(others),max(1,min(64,24000//len(p)))):
            js=others[ix:ix+max(1,min(64,24000//len(p)))]
            j=p[js];b=len(js)
            rp=np.ones((b,len(p)),dtype=np.float32)
            rp[:,selfpos]=np.sqrt(d[selfpos]/(d[selfpos]-1))
            reverse=adjacency[js,selfpos].toarray().reshape(-1).astype(bool) if self.name=="ppi" else np.zeros(b,bool)
            revix=np.flatnonzero(reverse)
            rp[revix,js[revix]]=np.sqrt(d[js[revix]]/(d[js[revix]]-1))
            coeff_i=(rp[:,[selfpos]]-1)*adjacency[:,selfpos].toarray().T*inv[selfpos]*inv
            coeff_j=(rp[np.arange(b),js]-1)[:,None]*adjacency[:,js].toarray().T*inv[js,None]*inv
            coeff_j[:,selfpos]-=rp[np.arange(b),js]*inv[js]*inv[selfpos]
            coeff_i[revix,js[revix]]-=rp[revix,selfpos]*inv[selfpos]*inv[js[revix]]
            x=(self.first_base[nodes][None]+ar(coeff_i)[:,:,None]*self.z[i]
               +ar(coeff_j)[:,:,None]*self.z[nodes[js]][:,None])*ar(rp)[:,:,None]+self.first.bias
            weight=rp[:,[selfpos]]*rp*inv[selfpos]*inv
            weight[np.arange(b),js]=0
            mixed=(ar(weight)[:,None]@F.elu(x)).squeeze(1)
            yield j,F.elu(self.second.lin(mixed)+self.second.bias)


class Edges:
    def __init__(self,ad):
        self.ad=ad;w=ad.windows
        self.seq=ad.model.aggregate(w["x"],w["gene_index"],w["region"],w["n_genes"])
        self.head=ad.model.downstream
        self.rels={k:Relation(ad,self.seq,k) for k in ["ppi","tf"]}
        self.base=ad.model(w,ad.graph).reshape(-1)*ad.label_std+ad.label_mean
        self.checked=set()

    def emit(self,i):
        rows=[];base=float(self.base[i])
        for name,relation in self.rels.items():
            for neighbors,altered in relation.edits(i):
                count=len(neighbors); gated=[];any_available=False
                for k,other in self.rels.items():
                    modified=k==name
                    present=bool(other.raw_indegree[i]>1) if modified else bool(other.present[i])
                    g=altered if modified else other.g[i:i+1].expand(count,-1)
                    gate=torch.sigmoid((self.head.query(g)*self.head.key(self.seq[i])).sum(-1,keepdim=True)/self.head.attention_scale)
                    gated.append(self.head.value(g)*gate*present);any_available|=present
                x=self.seq[i]+self.head.fusion_mlp(torch.cat(gated,dim=-1))*any_available
                pred=(self.head.head(x).reshape(-1)*self.ad.label_std+self.ad.label_mean).tolist()
                # Check the first low-, medium- and high-degree case for each edge type against
                # a full forward pass (same arithmetic); check degree-one last-edge removal too.
                key=(name,min(3,int(np.log2(relation.degree[i]-1))))
                if key not in self.checked:
                    j=int(neighbors[0]);edge,weights=self.ad.graph[name]
                    keep=~((edge[0]==j)&(edge[1]==i))
                    if name=="ppi":keep &= ~((edge[0]==i)&(edge[1]==j))
                    g={**self.ad.graph,name:(edge[:,keep],weights[keep])}
                    oracle=float(self.ad.model(self.ad.windows,g).reshape(-1)[i]*self.ad.label_std+self.ad.label_mean)
                    assert abs(oracle-pred[0])<.0003,(name,i,j,oracle,pred[0])
                    self.checked.add(key)
                rows.extend((name,self.ad.genes[int(j)],float(v),float(v-base)) for j,v in zip(neighbors,pred))
        return base,rows
