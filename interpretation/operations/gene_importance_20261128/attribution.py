"""Audit first-order DNA substitution estimates and quantify direct neighbor effects."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from scipy.stats import spearmanr

JOB = Path(__file__).resolve().parent
ALL = JOB.parents[1]/"all"
for folder in ["new_interpretability","encoder_baselines","unified_interpretability"]:
    sys.path.insert(0,str(ALL/folder))
from model_adapter import UnifiedModelAdapter
from sequence_sources import encoder_config, load_sequences
from motif_pipeline import FrozenSequenceEncoder


def gradient_map(adapter, encoder, gene, seq):
    idx = adapter.gene_index[gene]
    # Differentiate the gene's scalar expression output, keeping all other nodes fixed.
    feature = encoder.encode([seq])[0].to(adapter.device).requires_grad_()
    cached = adapter.windows["x"][idx]*adapter.feature_std+adapter.feature_mean
    cosine = torch.nn.functional.cosine_similarity(feature.detach()[None],cached[None]).item()
    x = adapter.windows["x"].clone()
    x[idx] = (feature-adapter.feature_mean)/adapter.feature_std
    with torch.autocast("cuda",dtype=torch.float16):
        y = adapter.model({**adapter.windows,"x":x},adapter.graph)[idx].float()*adapter.label_std+adapter.label_mean
    drift = float(y.detach())-float(adapter.baseline[idx])
    if cosine<.999 or abs(drift)>.01:
        return None,dict(status="baseline_excluded",drift=drift,cosine=cosine)
    direction, = torch.autograd.grad(y,feature)
    tok = encoder.tokenizer
    agro = encoder.config["kind"]=="agro_nt"
    if agro:
        inp=encoder._tokenize_agro([seq])
    else:
        inp=tok([seq],return_tensors="pt",padding="max_length",truncation=True,max_length=1000).to(adapter.device)
    ids=inp["input_ids"]; mask=inp["attention_mask"]
    # Leave input_ids and the original attention/position/mask rules intact.
    lookup=encoder.model.get_input_embeddings()
    leaf=[]
    def capture(module,args,output):
        e=output.detach().requires_grad_()
        leaf.append(e)
        return e
    hook=lookup.register_forward_hook(capture)
    try:
        hidden=encoder.model.base_model(input_ids=ids,attention_mask=mask).last_hidden_state
    finally:
        hook.remove()
    if agro:
        keep=mask.bool()
        for special in tok.all_special_ids:
            keep &= ids.ne(special)
        pooled=(hidden*keep[...,None]).sum(1)/keep.sum(1,keepdim=True).clamp_min(1)
    else:
        weights=mask[...,None].expand_as(hidden).float()
        pooled=(hidden*weights).sum(1)/weights.sum(1).clamp(min=1e-9)
    assert torch.allclose(pooled[0].float().detach(),feature.detach(),atol=0.001,rtol=0.0001), "Encoder forward mismatch"
    gradient,=torch.autograd.grad((pooled[0].float()*direction.detach()).sum()*128,leaf[0])
    grad=gradient[0].float()/128
    assert torch.isfinite(grad).all() and grad.abs().max()>0
    raw=tok(seq,add_special_tokens=True,truncation=False,verbose=False)["input_ids"]
    spans={}; offset=0
    for j,t in enumerate(tok.convert_ids_to_tokens(raw)):
        if raw[j] in tok.all_special_ids:
            continue
        assert seq[offset:offset+len(t)]==t, "Tokenizer coverage mismatch"
        spans[j]=(offset,t); offset+=len(t)
    assert offset==len(seq)
    length=len(ids[0]); actual=ids[0][mask[0].bool()].tolist()
    positions=list(range(len(raw)))
    if len(raw)>length:
        positions=positions[:length//2]+positions[-(length-length//2):] if agro else positions[:length]
    assert [raw[i] for i in positions]==actual
    vocab=tok.get_vocab()
    if not hasattr(encoder,"alt_lookup"):
        table=np.zeros((lookup.num_embeddings,6,4),dtype=np.int64)
        for t,n in vocab.items():
            if len(t)==6 and set(t)<=set("ACGT"):
                table[n]=[[vocab[t[:k]+alt+t[k+1:]] for alt in "ACGT"] for k in range(6)]
        encoder.alt_lookup=torch.as_tensor(table,device=adapter.device)
    valid=[(j,spans[p][0],spans[p][1]) for j,p in enumerate(positions) if p in spans and
           len(spans[p][1])==6 and set(spans[p][1])<=set("ACGT")]
    if not valid:
        return None,dict(status="no_sixmers")
    for j,o,t in (valid[0],valid[len(valid)//2],valid[-1]):
        alt=next(a for a in "ACGT" if a!=t[2]); mutated=seq[:o+2]+alt+seq[o+3:]
        raw_alt=tok(mutated,add_special_tokens=True,truncation=False,verbose=False)["input_ids"]
        assert len(raw_alt)==len(raw) and [k for k,(a,b) in enumerate(zip(raw,raw_alt)) if a!=b]==[positions[j]]
        assert raw_alt[positions[j]]==vocab[t[:2]+alt+t[3:]]
    scores=np.full((len(seq),4),np.nan,dtype=np.float32)
    emb=lookup.weight.detach()
    with torch.no_grad():
        for start in range(0,len(valid),24):
            chunk=valid[start:start+24]; js=[j for j,_,_ in chunk]; ref_ids=ids[0,js]
            vectors=emb[encoder.alt_lookup[ref_ids]].float()-emb[ref_ids,None,None].float()
            delta=(vectors*grad[js,None,None,:]).sum(-1).cpu().numpy()
            for i,(_,o,_) in enumerate(chunk): scores[o:o+6]=delta[i]
    return scores,dict(status="scored",cosine=cosine,drift=drift,covered_bases=6*len(valid),sequence_length=len(seq))
