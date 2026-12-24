"""Score primary held-out coding genes and track masks, baseline discrepancies and prerequisites."""
from collections import defaultdict
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
from run_folds import ALL, JOB, MODELS, ROOT, model_path, save
sys.path.insert(0,str(ROOT/"operations/gene_importance_20261128"))
from attribution import (UnifiedModelAdapter,FrozenSequenceEncoder,encoder_config,load_sequences,
                         gradient_map)
from edge_effects import Edges


class AuditAdapter(UnifiedModelAdapter):
    def _verify_predictions(self):
        # Retain full per-gene drift instead of rejecting a complete archived GPU fold
        # if the CPU implementation differs. Strict matches are flagged in the output.
        self.saved_test_rows=list(csv.DictReader(self.prediction_path.open()))
        assert {self.genes[i] for i in self.test_indices}=={r['gene_id'] for r in self.saved_test_rows}
        self.old={r['gene_id']:float(r['prediction']) for r in self.saved_test_rows}
        self.baseline=self.predict_all()
        assert torch.isfinite(self.baseline).all()
        for r in self.saved_test_rows:
            assert abs(float(self.labels[self.gene_index[r['gene_id']]])-float(r['label']))<2e-5


def work(stage,device,shard,nshards):
    if stage not in ('edges','supp_edges'): raise ValueError(stage)
    torch.set_num_threads(int(os.environ.get('HG_THREADS','4')));torch.set_num_interop_threads(1)
    os.environ['PLANT_EXPRESSION_SOURCE']='external'
    cfg=json.loads((JOB/'folds.json').read_text()); genome={}
    for sp in ['human','zea']:
        with (JOB/f'{sp}_coding.csv').open() as f:genome[sp]=list(csv.DictReader(f))
    windows=defaultdict(list)
    for r in csv.DictReader((ROOT/'operations/gene_importance_20261128/dna_windows.csv').open()):
        windows[(r['species'],r['seed'],r['gene_id'])].append(r)
    # Alternate species so that both get a pilot as early as possible.
    cfg=[c for group in zip([x for x in cfg if x['species']=='human'],[x for x in cfg if x['species']=='zea']) for c in group]+[x for x in cfg if x['species']=='zea'][sum(x['species']=='human' for x in cfg):]
    if stage=='supp_edges':
        cfg=[x for x in cfg if x['species']=='human' and x['seed']==456]
    waiting=cfg
    while waiting:
        later=[]
        for fold in waiting:
            sp,seed=fold['species'],fold['seed']
            if not (model_path(MODELS,sp,seed)/'result.json').exists():
                later.append(fold);continue
            ad=AuditAdapter(sp,seed,MODELS,device).load();ad.model.requires_grad_(False)
            status=JOB/f'{stage}_{device}_{shard}.json'
            targets=[r for r in genome[sp] if r['status']=='fold_candidate' and int(r['seed'])==seed]
            if sp=='zea' and seed==456:
                # All scaffolds were absent from every train/validation split. Their
                # sequence embeddings and network nodes already exist in the native graph.
                targets += [r for r in genome[sp] if not r['seed'] and r['gene'] in ad.gene_index and r['sequence_length']=='6000']
            if stage=='supp_edges':
                targets=[r for r in genome[sp] if not r['seed'] and r['sequence_length']=='6000' and r['gene'] in ad.gene_index]
            assert all(r['gene'] in ad.old or not r['seed'] for r in targets)
            key=lambda r:(not bool(windows.get((sp,str(seed),r['gene']))),r['gene'])
            targets=sorted(targets,key=key)[shard::nshards]
            is_edge=stage in ('edges','supp_edges')
            dest=JOB/('edges' if is_edge else stage)/sp/str(seed);dest.mkdir(parents=True,exist_ok=True)
            targets=[r for r in targets if not (dest/(r['gene']+'.json')).exists()]
            if not targets:
                del ad;continue
            if is_edge:
                with torch.inference_mode():net=Edges(ad)
            for k,r in enumerate(targets):
                g=r['gene'];idx=ad.gene_index[g];base=float(ad.baseline[idx]);old=ad.old.get(g)
                out=dict(gene=g,species=sp,seed=seed,model_reference=base,saved=old,
                         reload_drift=base-old if old is not None else None,device=device,
                         heldout_role='outer_test' if old is not None else 'outside_training_chromosomes',
                         observed=float(r['expression']) if r['expression'] else None)
                if is_edge:
                    with torch.inference_mode():b,edges=net.emit(idx)
                    out.update(fp32_reference=b,edges=edges,edge_count=len(edges))
                save(dest/(g+'.json'),out)
                if k%10==0:save(status,dict(state='running',species=sp,seed=seed,processed_in_batch=k+1,last=g))
            if is_edge:del net
            del ad
        waiting=later
        if waiting:time.sleep(20)
    save(JOB/f'{stage}_{device}_{shard}.json',dict(state='complete',shard=shard))


if __name__=='__main__':
    stage,device,shard,total=sys.argv[1:];assert stage in ('edges','supp_edges')
    with (JOB/f'{stage}_{device}_{shard}.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        work(stage,device,int(shard),int(total))
