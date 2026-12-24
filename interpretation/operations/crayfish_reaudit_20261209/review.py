"""Crayfish A replay. All generated files live beside this script."""
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from collections import defaultdict, Counter

JOB=Path(__file__).resolve().parent
entrypoint=Path(sys.argv[0])
if entrypoint.suffix==".py" and entrypoint.resolve().parent==JOB and (JOB/"paused_by_user.json").is_file():
    raise SystemExit("Crayfish analysis is paused by the user.")
ROOT=JOB.parents[1]
ALL=ROOT/"all"
AUD=ALL/"journal_materials/interpretability_vcf_audit"
SUP=AUD/"crayfish_eqtl_complementary_holdouts"
COORD=ALL/"cross_species_v2/reports/crayfish_refseq_audit/matched_task_gene_coordinates.tsv"
SEQ=ALL/"new_crayfish/refseq_sequence_cache/crayfish_sequences_6000.tsv.gz"

def status(name,**value):
    path=JOB/(name+".json")
    tmp=path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(dict(updated=time.time(),**value),indent=2,allow_nan=False))
    tmp.replace(path)

def table(p,sep=","):
    with p.open(newline="") as f:return list(csv.DictReader(f,delimiter=sep))

def sequences(genes):
    with gzip.open(SEQ,"rt") as f:
        d={r["gene_id"]:r["sequence"].upper() for r in csv.DictReader(f,delimiter="\t") if r["gene_id"] in genes}
    assert set(d)==set(genes) and all(len(s)==6000 and set(s)<=set("ACGTN") for s in d.values())
    return d

def parts(r):
    a,b=int(r["start"])-1,int(r["end"])
    if r["strand"]=="+":return [(a-2000,a+1000,0,False),(b-1000,b+2000,3000,False)]
    assert r["strand"]=="-"
    return [(b-1000,b+2000,0,True),(a-2000,a+1000,3000,True)]


def desc(uid):
    return (("original",uid,ALL/"unified_interpretability/results_unified") if uid<2000
            else (f"fold_{uid-2000:02}",42,SUP/f"fold_{uid-2000:02}"))

