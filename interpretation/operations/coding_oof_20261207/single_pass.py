"""Evaluate the native frozen encoder once and differentiate the target's scalar output."""
import json
import os
import sys
import time
import numpy as np
import torch
from analyze_folds import AuditAdapter,FrozenSequenceEncoder,encoder_config,gradient_map,load_sequences
from run_folds import JOB,MODELS,save


def single_pass(ad, enc, gene, dna):
    i = ad.gene_index[gene]
    tok = enc.tokenizer
    agro = enc.config['kind']=='agro_nt'
    inp = enc._tokenize_agro([dna]) if agro else tok([dna],return_tensors='pt',padding='max_length',
                            truncation=True,max_length=enc.config['max_tokens']).to(ad.device)
    ids,mask = inp['input_ids'],inp['attention_mask']
    lookup = enc.model.get_input_embeddings()
    leaves = []
    def capture(module,args,output):
        leaf = output.detach().requires_grad_()
        leaves.append(leaf)
        return leaf
    hook = lookup.register_forward_hook(capture)
    try:
        hidden = enc.model.base_model(input_ids=ids,attention_mask=mask).last_hidden_state
    finally:
        hook.remove()
    if agro:
        keep = mask.bool()
        for special in tok.all_special_ids:
            keep &= ids.ne(special)
        feature = ((hidden*keep[...,None]).sum(1)/keep.sum(1,keepdim=True).clamp(min=1))[0].float()
    else:
        weights = mask[...,None].expand_as(hidden).float()
        feature = ((hidden*weights).sum(1)/weights.sum(1).clamp(min=1e-9))[0]
    cached = ad.windows['x'][i]*ad.feature_std+ad.feature_mean
    cos = float(torch.nn.functional.cosine_similarity(feature.detach()[None],cached[None]))
    x = ad.windows['x'].clone()
    x[i] = (feature-ad.feature_mean)/ad.feature_std
    with torch.autocast(ad.device.type,dtype=torch.float16,enabled=ad.device.type=='cuda'):
        y = ad.model({**ad.windows,'x':x},ad.graph)[i].float()*ad.label_std+ad.label_mean
    drift = float(y.detach())-float(ad.baseline[i])
    if cos<.999 or abs(drift)>.01:
        return None,dict(status='baseline_excluded',drift=drift,cosine=cos)
    # Keep loss scaling downstream of the graph model, identical to the archived chain rule.
    direction, = torch.autograd.grad(y,feature)
    grad, = torch.autograd.grad((feature*direction.detach()).sum()*128,leaves[0])
    grad = grad[0].float()/128
    assert torch.isfinite(grad).all()
    raw = tok(dna,add_special_tokens=True,truncation=False,verbose=False)['input_ids']
    spans = {}
    offset = 0
    for j,(code,word) in enumerate(zip(raw,tok.convert_ids_to_tokens(raw))):
        if code in tok.all_special_ids:continue
        assert dna[offset:offset+len(word)]==word
        spans[j] = (offset,word)
        offset += len(word)
    assert offset==len(dna)
    length = ids.shape[1]
    actual = ids[0,mask[0].bool()].tolist()
    pos = list(range(len(raw)))
    if len(raw)>length:
        pos = pos[:length//2]+pos[-(length-length//2):] if agro else pos[:length]
    assert [raw[k] for k in pos]==actual
    valid = [(j,*spans[p]) for j,p in enumerate(pos) if p in spans and len(spans[p][1])==6 and set(spans[p][1])<=set('ACGT')]
    if not valid:return None,dict(status='no_sixmers')
    if not hasattr(enc,'alt_lookup'):
        vocab = tok.get_vocab()
        table = np.zeros((lookup.num_embeddings,6,4),dtype=np.int64)
        for word,code in vocab.items():
            if len(word)==6 and set(word)<=set('ACGT'):
                table[code] = [[vocab[word[:b]+a+word[b+1:]] for a in 'ACGT'] for b in range(6)]
        enc.alt_lookup = torch.as_tensor(table,device=ad.device)
    vocab = tok.get_vocab()
    for j,o,word in (valid[0],valid[len(valid)//2],valid[-1]):
        alt = next(a for a in 'ACGT' if a!=word[2])
        new = tok(dna[:o+2]+alt+dna[o+3:],add_special_tokens=True,truncation=False,verbose=False)['input_ids']
        assert len(new)==len(raw) and [k for k,(a,b) in enumerate(zip(new,raw)) if a!=b]==[pos[j]]
        assert new[pos[j]]==vocab[word[:2]+alt+word[3:]]
    scores = np.full((len(dna),4),np.nan,dtype=np.float32)
    emb = lookup.weight.detach()
    with torch.no_grad():
        for k in range(0,len(valid),24):
            parts = valid[k:k+24]
            js = [j for j,_,_ in parts]
            ref = ids[0,js]
            vectors = emb[enc.alt_lookup[ref]].float()-emb[ref,None,None].float()
            delta = (vectors*grad[js,None,None,:]).sum(-1).cpu().numpy()
            for n,(_,off,_) in enumerate(parts):
                scores[off:off+6] = delta[n]
    return scores,dict(status='scored',cosine=cos,drift=drift,covered_bases=6*len(valid),sequence_length=len(dna))

