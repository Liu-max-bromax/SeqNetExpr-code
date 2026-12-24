import csv,hashlib,json
from pathlib import Path
import torch

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def apply_split(task, run_root, expected_sha=None):
    from train_refseq_protein_coding_baselines import load_targets
    run_root=Path(run_root); path=run_root/'split_manifest.csv'
    sha=digest(path)
    if expected_sha is not None and sha!=expected_sha:
        raise ValueError('Frozen split checksum differs from checkpoint')
    with path.open() as f: rows=list(csv.DictReader(f))
    targets=load_targets()
    expected=targets.gene_id.tolist()
    if [r['gene_id'] for r in rows]!=expected or task['genes'][:len(expected)]!=expected:
        raise ValueError('Frozen split target IDs/order differ from current audited targets')
    if [r['chromosome'] for r in rows]!=targets.chromosome.astype(str).tolist():
        raise ValueError('Frozen split chromosomes differ from audited RefSeq')
    if set(r['split'] for r in rows)!={'train','val','test'}:
        raise ValueError('Invalid split labels')
    chromosomes={name:{r['chromosome'] for r in rows if r['split']==name} for name in ['train','val','test']}
    if any(chromosomes[a]&chromosomes[b] for a,b in [('train','val'),('train','test'),('val','test')]):
        raise ValueError('Chromosome leakage across partitions')
    if len(set.union(*chromosomes.values()))!=94: raise ValueError('Incomplete chromosome coverage')
    task['indices']={name:torch.tensor([i for i,r in enumerate(rows) if r['split']==name],dtype=torch.long) for name in chromosomes}
    if not all(len(v)>0 for v in task['indices'].values()): raise ValueError('Empty partition')
    task['audit']={**task['audit'],'split_chromosomes':{k:sorted(v,key=int) for k,v in chromosomes.items()},'split_sizes':{k:len(v) for k,v in task['indices'].items()},'split_manifest_sha256':sha,'purpose':'Candidate-enriched supplementary interpretation fold; not the original random-seed benchmark'}
    return task
