"""Produce species-level summaries as soon as the corresponding inputs are complete."""
import csv
import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from run_folds import JOB, save


def network(sp,rows,dest):
    groups=defaultdict(list);edges=Counter();connected=Counter()
    for g,r in rows.items():
        seed=int(r['seed'] or 456)
        item=json.loads((JOB/'edges'/sp/str(seed)/(g+'.json')).read_text())
        assert item['gene']==g and item['species']==sp and item['seed']==seed and item['edge_count']==len(item['edges'])
        if r['seed']:
            assert item['saved'] is not None
            groups['chromosome_test'].append((float(r['expression']),item['saved']))
        else:
            groups['outside_supervised_chromosomes'].append((float(r['expression']),item['fp32_reference']))
        links=Counter(e[0] for e in item['edges'])
        edges.update(links);connected.update(links.keys())
    result={}
    for group,pairs in groups.items():
        y,p=np.asarray(pairs).T
        def finite(v):return float(v) if np.isfinite(v) else None
        denom=np.sum((y-y.mean())**2)
        result[group]=dict(n=len(y),MAE=float(np.abs(p-y).mean()),RMSE=float(np.sqrt(((p-y)**2).mean())),
                           R2=finite(1-np.sum((p-y)**2)/denom) if denom else None,
                           Pearson=finite(np.corrcoef(y,p)[0,1]),Spearman=finite(spearmanr(y,p).statistic))
    save(dest/'network_summary.json',dict(genes=len(rows),prediction_metrics=result,
         deletion_records=dict(edges),genes_with_direct_neighbors_by_relation=dict(connected)))


def positions(sp,rows,dest):
    sums=np.zeros(6000,dtype=np.float64);counts=np.zeros(6000,dtype=np.int64);quality=Counter()
    for g,r in rows.items():
        p=JOB/'gradients'/sp/str(int(r['seed'] or 456))/(g+'.json')
        item=json.loads(p.read_text())
        assert item['gene']==g and item['species']==sp and item['seed']==int(r['seed'] or 456)
        quality[item['status']]+=1
        if item['status']!='scored':
            assert item['status'] in ('baseline_excluded','no_sixmers')
            continue
        with np.load(p.with_suffix('.npz')) as z:
            arr=z['first_order_delta']
            assert arr.shape==(6000,4)
            valid=np.isfinite(arr).all(axis=1)
            assert valid.sum()==item['covered_bases']
            sums[valid]+=np.abs(arr[valid]).sum(axis=1,dtype=np.float64)/3
            counts+=valid
    path=dest/'position_profile.csv'
    with path.with_suffix('.tmp').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['input_end','offset_from_reference','covered_genes','mean_abs_first_order_delta'])
        for i,n in enumerate(counts):
            w.writerow(['TSS' if i<3000 else 'TTS',i-2000 if i<3000 else i-4000,int(n),sums[i]/n if n else ''])
    path.with_suffix('.tmp').replace(path)
    save(dest/'position_summary.json',dict(genes=len(rows),quality=dict(quality),profile=path.name))


if __name__=='__main__':
    sp,stage=sys.argv[1:];assert sp in ('human','zea')
    dest=JOB/'analysis'/sp;dest.mkdir(parents=True,exist_ok=True)
    with (JOB/f'{sp}_coding.csv').open() as f:
        rows={r['gene']:r for r in csv.DictReader(f) if r['sequence_length']=='6000' and r['expression']}
    {'network':network,'position':positions}[stage](sp,rows,dest)
