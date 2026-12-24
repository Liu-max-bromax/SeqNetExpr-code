"""Freeze and train complementary chromosome holdouts for crayfish A eQTL interpretation."""
import argparse,csv,gc,hashlib,json,os,random,subprocess,sys,time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

ALL=Path(__file__).resolve().parents[3]; ROOT=ALL.parent; HERE=ROOT/'operations/crayfish_reaudit_20261209/models'
os.environ.pop('CRAYFISH_LABELS_FILE',None)
os.environ['OMP_NUM_THREADS']='4'
sys.path.insert(0,str(ALL/'unified_interpretability'))
from train_unified import train_one
from train_backbone_comparison import build_task,load_windows
from train_refseq_protein_coding_baselines import load_targets,chromosome_split
from targeted_split import apply_split,digest
import torch
torch.set_num_threads(4)

def train():
    plan=json.loads((HERE/'plan.json').read_text())
    if plan['training_source_sha256']!=digest(ALL/'unified_interpretability/train_unified.py'):raise ValueError('Training source changed')
    if torch.cuda.mem_get_info()[0]<12*1024**3:raise RuntimeError('Less than 12 GiB free GPU memory')
    summary=[]
    for fold in plan['folds']:
        directory=HERE/f"fold_{fold['fold']:02d}";start=time.time()
        task=apply_split(build_task('crayfish',42,directory/'splits'),directory,fold['split_sha256'])
        cache=load_windows('reference','crayfish',task['genes'],task['reference'],ALL/'encoder_baselines/features_masked_unk_v2')
        args=SimpleNamespace(output_dir=directory,device='cuda',dropout=.3,learning_rate=1e-4,weight_decay=1e-3,lr_patience=5,min_lr=1e-6,epochs=300,patience=15)
        record=train_one(args,'crayfish','expression',42,'full_graph',task,cache)
        del task, cache
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit",action="store_true",required=True)
    parser.parse_args()
    train()
