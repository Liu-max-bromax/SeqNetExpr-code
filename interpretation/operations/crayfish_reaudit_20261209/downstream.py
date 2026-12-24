import csv
from collections import Counter,defaultdict
import json
from review import JOB,status,table

def mapfile(r):
    return JOB/"gradients/crayfish"/r["uid"]/(r["gene"]+".npz")

def main():
    rows={r["gene"]:r for r in table(JOB/"cohort.csv")};total=len(rows);retry=0
    while True:
        files=list((JOB/"gradients/crayfish").glob("*/*.json"))
        if len(files)==total:break
        raise RuntimeError("Incomplete gradient records")
    genes=[];audit=Counter()
    for p in files:
        r=json.loads(p.read_text());g=r["gene"]
        assert p==mapfile(rows[g]).with_suffix(".json") and int(rows[g]["seed"])==r["seed"]
        audit[r["status"]]+=1
        if r["status"]=="scored":
            assert p.with_suffix(".npz").exists();genes.append(g)
    assert len(set(genes))==len(genes) and sum(audit.values())==total
    status("gradients_complete",expected=total,counts=dict(audit))

if __name__=="__main__":
    try:main()
    except Exception as exc:
        status("downstream",state="failed",error=repr(exc));raise
