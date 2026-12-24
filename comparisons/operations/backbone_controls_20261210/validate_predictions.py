"""Independent metric check on the lab host; prints only aggregate deviations."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata

def validate(root):
    largest={k:0.0 for k in ("pearson","spearman","r2")}
    worst={}
    files=sorted((root/"scored").glob("*/*/*/seed_*.json"))
    for f in files:
        r=json.loads(f.read_text())
        directory=(root/r["source"]).parent
        paths=list(directory.glob("test_predictions.*"))
        if len(paths)!=1:raise ValueError(directory)
        src=paths[0]
        data=pd.read_csv(src,sep="\t" if src.suffix==".tsv" else ",")
        if data.gene_id.duplicated().any():raise ValueError(("Duplicate genes",src))
        pairs=[("label","prediction")] if "label" in data else [(s,"pred__"+s[6:]) for s in data if s.startswith("true__")]
        results=[]
        for a,b in pairs:
            y=data[a].to_numpy(dtype=float);pred=data[b].to_numpy(dtype=float)
            err=pred-y;dev=y-y.mean()
            results.append([np.corrcoef(y,pred)[0,1],np.corrcoef(rankdata(y),rankdata(pred))[0,1],
                            1-(err@err)/(dev@dev)])
        mean=np.mean(results,axis=0)
        if not np.isfinite(mean).all():raise ValueError(("undefined statistic",src))
        for k,n in zip(("pearson","spearman","r2"),mean):
            diff=abs(n-r[k])
            if diff>largest[k]:largest[k]=float(diff);worst[k]=str(f.relative_to(root))
    print(json.dumps({"groups":len(files),"max_abs_error":largest,"worst":worst}))
    if any(v>1e-4 for v in largest.values()):raise ValueError("Review metric differences before publication")
if __name__=="__main__":validate(Path(sys.argv[1]))
