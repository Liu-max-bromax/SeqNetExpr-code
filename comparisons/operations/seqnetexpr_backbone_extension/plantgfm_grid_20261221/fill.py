from pathlib import Path
import sys, os, time, json, fcntl, traceback, subprocess, argparse, gc, itertools
base=Path(__file__).resolve().parent
lock=(base/'lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
sys.path.insert(0,str(base.parents[2]/'all/encoder_baselines/seqnetexpr_extension'))
import protocol as p, experiment as e
p.add_project_imports()
import train_backbone_comparison as baseline, report as rep, torch, numpy as np, pandas as pd
torch.set_num_threads(4)
old=base.parent/'real_run_20261208'/'plantgfm'/'results'
new=base/'results'
feats=old.parent/'features'
model='plantgfm'
def get(path):
    return json.loads(path.read_text())
args=argparse.Namespace(output_dir=new,features_dir=feats,**get(old/'protocol.json'))
assert args.epochs==300 and not args.pilot and args.device=='cuda'
new.mkdir(exist_ok=True)
e.write_json(new/'protocol.json',get(old/'protocol.json'),require_match=True)
grid=('gatv2_qv',*p.PLANT_SUPPLEMENT_GRID)
tasks={t.key:t for t in p.TASKS.values() if t.plant}
allkeys=set(itertools.product(tasks,grid,p.SEEDS))
rows={}; refs={}; orig=set()
def status(state,detail=''):
    obj=dict(updated=time.strftime('%F %T'),state=state,detail=str(detail),original=len(orig),new=len(rows)-len(orig),remaining=len(allkeys-set(rows)),tasks_complete=sum(all((k,a,s) in rows for a in grid for s in p.SEEDS) for k in tasks),pid=os.getpid())
    tmp=base/'status.tmp'
    tmp.write_text(json.dumps(obj,indent=2)+'\n')
    tmp.replace(base/'status.json')
    print(obj,flush=True)
def verify(root,path):
    r=get(path)
    if r['condition'] not in ('hgnt',r['architecture']):return
    k,a,s=r['task'],r['architecture'],r['seed']
    key=(k,a,s)
    assert key in allkeys and key not in rows and r['model']==model,key
    ids,y,yhat=rep.read_predictions(root/r['predictions'])
    assert y.shape==yhat.shape and y.shape[1]==1 and np.isfinite(yhat).all() and np.isfinite(y).all()
    if r['condition']=='hgnt' and root==old:refs[k,s]=(ids,y)
    if (k,s) in refs:
        ids0,y0=refs[k,s]
        assert ids0.equals(ids) and np.array_equal(y,y0),key
    result=get(root/r['result'])
    scores=rep.result_metrics(result); calc=rep.metrics(y,yhat)
    assert all(abs(scores[m]-calc[m])<=2e-5 for m in rep.METRICS),(key,scores,calc)
    val=result['best_val_mse']
    assert np.isfinite(val) and result.get('configuration',{}).get('epochs',300)==300
    rows[key]=dict(task=k,architecture=a,seed=s,model=model,n_test=len(ids),best_val_mse=val,**scores,source='original' if root==old else 'completion',record=str(path.relative_to(base.parent)),seconds=result.get('total_seconds',result.get('seconds')))
    if root==old:orig.add(key)
def export():
    frame=pd.DataFrame(rows.values()).sort_values(['task','architecture','seed'])
    assert len(frame)==378 and len(orig)==198 and set(rows)==allkeys
    sm=frame.groupby(['task','architecture'])[['best_val_mse',*rep.METRICS]].agg(['mean','std'])
    sm.columns=['_'.join(a) for a in sm.columns]
    assert len(sm)==126 and np.isfinite(sm.to_numpy()).all()
    for name,data in [('by_seed',frame),('summary',sm.reset_index())]:
        tmp=base/(name+'.tmp')
        data.to_csv(tmp,index=False)
        tmp.replace(base/('plantgfm_full_'+name+'.csv'))
def check_mem():
    return int(subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
def one(k,s,jobs):
    t=tasks[k]
    with e.label_environment(t):
        split=new/'splits'/k/f'seed_{s}'
        split.mkdir(exist_ok=True,parents=True)
        data=e.assemble(t,s,split/'legacy')
        genes,ref,graph,labels,ids,*_=data
        e.write_json(split/'audit.json',e.split_record(genes,graph,labels,ids),require_match=True)
        assert get(split/'audit.json')==get(old/'splits'/k/f'seed_{s}'/'audit.json'),(k,s)
        feature=baseline.load_windows(model,t.species,genes,ref,feats)
        for a in jobs:
            key=(k,a,s)
            if key in rows:continue
            for attempt in range(5):
                gc.collect();torch.cuda.empty_cache()
                while check_mem()<18432:
                    status('waiting_for_memory',key)
                    time.sleep(90)
                status('running',key)
                try:
                    e.execute(t,model,a,a,s,data,feature,args)
                except torch.cuda.OutOfMemoryError:
                    if attempt==4:raise
                    status('waiting_after_oom',key)
                else:break
                time.sleep(120)
            verify(new,new/'runs'/k/model/a/f'seed_{s}'/'run_record.json')
            status('verified',key)
def main():
    status('checking_original_records')
    for t in tasks.values():
        missing=[str(path) for path in e.paths_for(t,p.SEEDS) if not path.is_file()]
        assert not missing,missing
        man=get(feats/model/t.species/'config.json')
        assert man==get(old/'feature_manifests'/model/f'{t.species}.json'),t
        e.write_json(new/'feature_manifests'/model/f'{t.species}.json',man,require_match=True)
    for root in [old,new]:
        for path in sorted(root.glob('runs/*/plantgfm/*/seed_*/run_record.json'),key=lambda f:f.parts[-3]!='hgnt'):
            verify(root,path)
    assert len(refs)==54 and len(orig)==198 and len(allkeys)==378,(len(refs),len(orig),len(allkeys))
    missing=allkeys-orig
    assert len([q for q in missing if q[0].startswith('rice')])==36
    e.write_json(base/'planned.json',sorted([list(q) for q in missing]),require_match=True)
    keys=sorted({q[0] for q in missing},key=lambda k:(not k.startswith('rice'),k))
    status('validated_inputs',keys)
    torch.cuda.set_per_process_memory_fraction(min(1.,17*(1024**3)/torch.cuda.get_device_properties(0).total_memory),device=0)
    for k in [keys[0],keys[2]]:
        if (k,'gcn_qv',42) not in rows:one(k,42,['gcn_qv'])
    for k in keys:
        for s in p.SEEDS:
            skip=[a for a in grid if (k,a,s) not in rows]
            if skip:one(k,s,skip)
    export()
    status('completed')
try:main()
except Exception as exc:
    traceback.print_exc()
    status('error',repr(exc))
    raise

