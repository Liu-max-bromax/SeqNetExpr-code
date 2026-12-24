"""Share held-out DNA attribution jobs between CPU and an idle project GPU."""
import csv
import fcntl
import hashlib
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from analyze_folds import AuditAdapter, FrozenSequenceEncoder, encoder_config, gradient_map, load_sequences
from run_folds import JOB, MODELS, ROOT, model_path, save

OLD = ROOT / 'operations/gene_importance_20261128'


def inputs(species):
    with (JOB / f'{species}_coding.csv').open() as f:
        rows = list(csv.DictReader(f))
    return {r['gene']: r for r in rows if r['sequence_length'] == '6000' and r['expression']}


def seed_for(row):
    return int(row['seed'] or 456)


def pilot_state(sp):
    files = list((JOB/'pilot'/sp/'456').glob('*.json'))
    if len(files) < 2:
        return 'waiting_pilot'
    records = [json.loads(p.read_text()) for p in files]
    if all(r.get('finite_difference', {}).get('numerical_pass') for r in records):
        return 'ready'
    return 'review_pilot'


def run(species, device, worker_id):
    torch.set_num_threads(int(os.environ.get('HG_THREADS', '4')))
    torch.set_num_interop_threads(1)
    shared=device=='cuda' and os.environ.get('HG_SHARED_GPU')=='1'
    written=0
    if shared:
        from shared_gpu import pause_point
        torch.cuda.set_per_process_memory_fraction(.60)
        fallback=JOB/'gpu_cpu_retry'/species
        fallback.mkdir(parents=True,exist_ok=True)
        pause_point()
    rows = inputs(species)
    folds = [r for r in json.loads((JOB/'folds.json').read_text()) if r['species'] == species]
    locks = JOB/'sequence_locks'
    locks.mkdir(exist_ok=True)
    state_path = JOB/f'sequence_{species}_{device}_{worker_id}.json'
    encoder = None
    last_state = None
    while True:
        gate = pilot_state(species)
        if gate != 'ready':
            if gate != last_state:
                save(state_path, dict(state=gate))
            last_state = gate
            time.sleep(30)
            continue
        pending = 0
        for fold in folds:
            seed = fold['seed']
            dest = JOB/'gradients'/species/str(seed)
            dest.mkdir(parents=True, exist_ok=True)
            done = {p.stem for p in dest.glob('*.json')}
            ids = [g for g, r in rows.items() if seed_for(r) == seed and g not in done]
            pending += len(ids)
            if shared:
                defer={p.stem for p in fallback.glob('*.json')}
                ids=[g for g in ids if g not in defer]
            if not ids or not (model_path(MODELS,species,seed)/'result.json').exists():
                continue
            random.Random(f'coding-attribution-v1:{device}:{worker_id}').shuffle(ids)
            if shared:pause_point()
            ad = AuditAdapter(species,seed,MODELS,device).load()
            ad.model.requires_grad_(False)
            assert all(g in ad.old or (not rows[g]['seed'] and g in ad.gene_index) for g in ids)
            if encoder is None:
                if shared:pause_point()
                encoder = FrozenSequenceEncoder(encoder_config(species), ad.device, 1)
                encoder.model.requires_grad_(False)
            seq = load_sequences(species, ids)
            for g in ids:
                if shared:pause_point()
                record = dest/(g+'.json')
                if record.is_file():
                    continue
                bucket = hashlib.sha256(g.encode()).hexdigest()[:3]
                with (locks/bucket).open('a') as lock:
                    try:
                        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if record.is_file():
                        continue
                    start = time.monotonic()
                    ix = ad.gene_index[g]
                    baseline = float(ad.baseline[ix])
                    old = ad.old.get(g)
                    calc = gradient_map
                    if device=='cpu' and (JOB/f'single_pass_{species}_cpu.json').is_file():
                        from single_pass import single_pass
                        calc=single_pass
                    scores, quality = calc(ad,encoder,g,seq[g])
                    if shared and scores is None and quality['status']=='baseline_excluded':
                        save(fallback/(g+'.json'),dict(gene=g,seed=seed,**quality))
                        continue
                    if scores is not None:
                        tmp = dest/f'{g}.{os.getpid()}.tmp.npz'
                        np.savez_compressed(tmp,first_order_delta=scores)
                        tmp.replace(dest/(g+'.npz'))
                    elapsed = time.monotonic()-start
                    save(record,dict(gene=g,species=species,seed=seed,model_reference=baseline,
                                     saved=old,device=device,observed=float(rows[g]['expression']),
                                     method=calc.__name__,elapsed_seconds=elapsed,**quality))
                    written+=int(scores is not None)
                    save(state_path,dict(state='running',seed=seed,last=g,elapsed_seconds=elapsed,
                                         pid=os.getpid(),maps_written=written))
            del ad
        if not pending:
            save(state_path,dict(state='complete',eligible=len(rows)))
            return
        time.sleep(15)


if __name__ == '__main__':
    run(*sys.argv[1:])
