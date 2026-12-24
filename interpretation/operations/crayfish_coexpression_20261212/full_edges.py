"""All directly connected targets, one previously assigned test model per target."""
import csv
import fcntl
import gc
import gzip
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
OPS = HERE.parent
ROOT = OPS.parent
SOURCE = OPS / "crayfish_reaudit_20261209"
SUP = ROOT / "all/journal_materials/interpretability_vcf_audit/crayfish_eqtl_complementary_holdouts"
sys.path[:0] = [str(OPS / "coding_oof_20261207"), str(SUP)]
from analyze_folds import AuditAdapter
from edge_effects import Edges
from targeted_adapter import UnifiedModelAdapter as Complement


class TestComplement(Complement):
    _verify_predictions = AuditAdapter._verify_predictions


def write_json(path, values):
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(values, indent=2, allow_nan=False))
    temp.replace(path)


def update(**items):
    write_json(HERE / "status.json", dict(updated=time.time(), **items))


def check_one(adapter, i, j):
    edge, weight = adapter.graph["ppi"]
    skip = ((edge[0]==i) & (edge[1]==j)) | ((edge[0]==j) & (edge[1]==i))
    assert int(skip.sum()) == 2
    graph = dict(adapter.graph, ppi=(edge[:, ~skip], weight[~skip]))
    value = adapter.model(adapter.windows, graph).reshape(-1)[i]
    return float(value * adapter.label_std + adapter.label_mean)


def score_fold(uid, rows, device):
    model_dir = SOURCE / "models" / rows[0]["fold"]
    adapter = AuditAdapter if uid < 2000 else TestComplement
    ad = adapter("crayfish", int(rows[0]["seed"]), model_dir, device).load()
    ad.model.requires_grad_(False)
    checks = []
    counted = 0
    zeros = 0
    drifted = 0
    file = HERE / f"edge_{uid}.tsv.gz"
    temp = file.with_suffix(".part")
    with torch.inference_mode(), gzip.open(temp, "wt", newline="", compresslevel=3) as fh:
        net = Edges(ad)
        assert not net.rels["tf"].present.any()
        degrees = net.rels["ppi"].raw_indegree
        assert len(degrees) == 36243 and int(degrees.sum()) == 207664
        writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
        writer.writerow(["target", "neighbor", "uid", "degree", "observed", "saved", "baseline",
                         "deleted", "rank", "baseline_ok"])
        for k, row in enumerate(rows):
            g = row["gene"]
            i = ad.gene_index[g]
            assert i in ad.test_indices and abs(ad.old[g]-float(row["prediction"])) < 2e-5
            degree = int(degrees[i])
            if not degree:
                zeros += 1
                continue
            base, edges = net.emit(i)
            assert len(edges) == degree == len({e[1] for e in edges})
            assert all(e[0] == "ppi" and np.isfinite(e[2]) for e in edges)
            ordered = sorted(edges, key=lambda e:(-abs(e[3]), e[1]))
            if not checks or (k > len(rows)//2 and len(checks) == 1):
                name, other, value, change = ordered[0]
                ref = check_one(ad, i, ad.gene_index[other])
                assert abs(value-ref) < .0003
                checks.append(dict(gene=g, neighbor=other, exact=ref, optimized=value))
            passed = abs(base-ad.old[g]) <= .01
            drifted += int(not passed)
            for rank, (_, other, pred, delta) in enumerate(ordered, 1):
                writer.writerow([g, other, uid, degree, row["observed"], ad.old[g], base, pred, rank, int(passed)])
            counted += degree
            if counted//5000 != (counted-degree)//5000:
                update(state="scoring", uid=uid, examined=k+1, fold_size=len(rows), fold_edges=counted)
    file_tmp_stats = dict(uid=uid, assigned=len(rows), no_neighbor=zeros, targets=len(rows)-zeros,
                          edges=counted, excluded_targets=drifted, crosschecks=checks,
                          checkpoint=str(ad.checkpoint_path.resolve()), device=device)
    temp.replace(file)
    write_json(HERE / f"fold_{uid}.json", file_tmp_stats)
    return file_tmp_stats


def main():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = sys.argv[1]
    start = time.time()
    with (SOURCE / "cohort.csv").open() as fh:
        cohort = list(csv.DictReader(fh))
    assert len({r["gene"] for r in cohort}) == len(cohort) == 36167
    reports = []
    for uid in sorted({int(row["uid"]) for row in cohort}):
        report = HERE / f"fold_{uid}.json"
        if report.is_file() and (HERE / f"edge_{uid}.tsv.gz").is_file():
            reports.append(json.loads(report.read_text()))
            continue
        rows = [r for r in cohort if int(r["uid"]) == uid]
        update(state="loading", device=device, uid=uid, complete_folds=len(reports))
        reports.append(score_fold(uid, rows, device))
        print(json.dumps(reports[-1]), flush=True)
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    totals = {key:sum(r[key] for r in reports) for key in
              ["targets", "assigned", "edges", "excluded_targets", "no_neighbor"]}
    assert totals["targets"] == 7404 and totals["assigned"] == 36167
    update(state="complete", **totals, folds=reports, seconds=time.time()-start)


if __name__ == "__main__":
    with (HERE / "job.lock").open("a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            main()
        except Exception as exc:
            update(state="error", error=repr(exc))
            raise

