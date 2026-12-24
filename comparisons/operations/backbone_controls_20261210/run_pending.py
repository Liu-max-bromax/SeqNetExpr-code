"""Sequentially fill pending cells, allowing unaffected tasks to continue on failure."""
import collections
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
def status(**data):
    tmp=ROOT/"progress.tmp"
    tmp.write_text(json.dumps(data,indent=2));tmp.replace(ROOT/"progress.json")

def main():
    lock=(ROOT/"queue.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    groups=collections.defaultdict(list)
    for r in json.loads((ROOT/"pending.json").read_text()):
        groups[r["species"],r["model"],r["cohort"]].append(r)
    logs=ROOT/"logs";logs.mkdir(exist_ok=True)
    total=sum(map(len,groups.values()))
    failed={}
    while True:
        wait=[];done=0;ready=[]
        for group,rows in groups.items():
            sp,m,c=group
            missing=[r for r in rows if not (ROOT/"scored"/r["task"]/m/r["mode"]/f"seed_{r['seed']}.json").is_file()]
            done+=len(rows)-len(missing)
            if not missing or group in failed:continue
            if (ROOT/"features"/m/sp/"archive_verified.json").is_file():ready.append(group)
            else:wait.append(group)
        if not ready:
            state="waiting_features" if wait else "needs_repair" if failed else "complete"
            status(state=state,scored=done,total=total,failed=[list(k) for k in failed],awaiting=wait)
            if not wait: return int(bool(failed))
            time.sleep(8);continue
        group=ready[0]
        status(state="running",active=list(group),scored=done,total=total,failed=[list(k) for k in failed])
        with (logs/("_".join(group)+".log")).open("a",buffering=1) as log:
            rc=subprocess.call([sys.executable,"-u",str(ROOT/"train_missing.py"),*group],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if rc:failed[group]=rc

if __name__=="__main__": sys.exit(main())
