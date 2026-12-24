"""Cross-check a chain-rule estimate on the exact end-to-end path and at shrinking steps."""
import numpy as np
import torch
import json
from review import JOB

def verify(ad,enc,g,dna,scores):
    i=ad.gene_index[g]; tok=enc.tokenizer
    ids=tok([dna],return_tensors="pt",padding="max_length",truncation=True,max_length=enc.config["max_tokens"]).to(ad.device)
    peak,alt=np.unravel_index(np.nanargmax(abs(scores)),scores.shape);alt="ACGT"[alt]
    previous=JOB/f"pilot_detail_{ad.device.type}.json"
    if ad.device.type=="cuda" and (JOB/"gpu_pilot_fp16.json").is_file():
        previous=JOB/"gpu_pilot_fp16.json"
    if previous.is_file():
        record=json.loads(previous.read_text())
        if record["gene"]==g:peak,alt=record["model_offset0"],record["alt"]
    changed=dna[:peak]+alt+dna[peak+1:]
    alt_ids=tok([changed],return_tensors="pt",padding="max_length",truncation=True,max_length=enc.config["max_tokens"]).to(ad.device)
    j=(ids.input_ids!=alt_ids.input_ids).nonzero().tolist();assert len(j)==1 and j[0][0]==0;j=j[0][1]
    lookup=enc.model.get_input_embeddings()
    vector=(lookup.weight[alt_ids.input_ids[0,j]]-lookup.weight[ids.input_ids[0,j]]).detach()
    def evaluate(step,grad=False):
        # Differentiating the interpolation scalar directly tests both halves together.
        t=torch.tensor(float(step),device=ad.device,requires_grad=True);unit=torch.zeros_like(ids.input_ids,dtype=vector.dtype)
        unit[0,j]=1
        def change(module,args,x):return x+t*unit[...,None]*vector
        h=lookup.register_forward_hook(change)
        try:
            hidden=enc.model.base_model(input_ids=ids.input_ids,attention_mask=ids.attention_mask).last_hidden_state
        finally:h.remove()
        weights=ids.attention_mask[...,None].float()
        feature=((hidden*weights).sum(1)/weights.sum(1).clamp(min=1))[0]
        x=ad.windows["x"].clone();x[i]=(feature-ad.feature_mean)/ad.feature_std
        with torch.autocast(ad.device.type,dtype=torch.float16,enabled=ad.device.type=="cuda"):
            y=ad.model({**ad.windows,"x":x},ad.graph)[i].float()*ad.label_std+ad.label_mean
        value=y.item()
        return (value,torch.autograd.grad(y,t)[0].item()) if grad else value
    center,direct=evaluate(0,True)
    expected=float(scores[peak,"ACGT".index(alt)])
    analytic=np.isclose(expected,direct,rtol=.015,atol=1e-4)
    central={};passing=[]
    for step in (.005,.001,.0002,.00005,.0000125):
        lo=evaluate(-step);hi=evaluate(step)
        est=(hi-lo)/(2*step);central[str(step)]=est
        passing.append(abs(est-direct)<=max(.002,.15*abs(direct)))
        from review import status
        status("pilot_progress_"+ad.device.type,gene=g,offset0=int(peak),alt=alt,gradient=expected,
               end_to_end_gradient=direct,central_difference=central,current_step=step)
        if len(passing)>=2 and all(passing[-2:]):break
    return dict(gene=g,model_offset0=int(peak),alt=alt,center=center,gradient=expected,
                independent_end_to_end_gradient=direct,analytic_agreement=bool(analytic),
                central_difference=central,numerical_pass=bool(analytic and any(a and b for a,b in zip(passing,passing[1:]))))
