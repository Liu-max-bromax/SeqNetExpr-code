"""Keep the archived test genes and observed expression needed to verify new runs."""
import csv
import hashlib
import struct
import json
import sys
from pathlib import Path
from recover import old_dirs, tasks, SEEDS
def labels(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        rows=csv.DictReader(f,delimiter="\t" if path.suffix==".tsv" else ",")
        names=["label"] if "label" in rows.fieldnames else sorted(k for k in rows.fieldnames if k.startswith("true__"))
        if not names:raise ValueError(path)
        data={}
        for row in rows:
            g=row["gene_id"]
            if g in data:raise ValueError(("Duplicate gene",path,g))
            data[g]=[float(row[k]) for k in names]
    ids=hashlib.sha256()
    labels_digest=hashlib.sha256()
    for gene in sorted(data):
        ids.update((gene+"\n").encode())
        for value in data[gene]:
            labels_digest.update(struct.pack("<f",value))
    return dict(n=len(data),outputs=len(names),genes_sha256=ids.hexdigest(),labels_sha256=labels_digest.hexdigest())
def main():
    all_dir=Path(sys.argv[1])
    selected={}
    for task,sp,tissue,cohort,model in tasks():
        if sp=="crayfish":continue
        for seed in SEEDS:
            key=f"{task}/{seed}"
            if key in selected:continue
            for mode in ("real_graph","sequence_only","randomized_graph","graph_no_edges"):
                for folder in old_dirs(sp,tissue,cohort,model,mode):
                    paths=list((all_dir/folder/f"seed_{seed}").glob("test_predictions.*"))
                    if not paths:continue
                    value=labels(paths[0])
                    selected[key]=value
                    break
                if key in selected:break
    if len(selected)!=72:raise ValueError(("Expected 24 tasks x 3 splits",len(selected),sorted(selected)))
    print(json.dumps(selected,separators=(",",":"),allow_nan=False))
if __name__=="__main__": main()
