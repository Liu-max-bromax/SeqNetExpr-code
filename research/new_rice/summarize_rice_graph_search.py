"""Compare exploratory and confirmed rice graph variants with fixed baselines."""

import csv
import json
from pathlib import Path

import numpy as np

from train_rice_graph_search import GRID_VARIANTS, VARIANTS


HERE = Path(__file__).resolve().parent
SEEDS = (42, 456, 1024)
METRICS = ("r2", "pearson_corr", "spearman_corr")


def read_result(method, tissue, seed):
    if method in ("sequence", "hgnt"):
        path = HERE / "Results_Rice_HGNT" / method / tissue / f"seed_{seed}/result.json"
    else:
        path = HERE / "Results_Rice_Graph_Search" / method / tissue / f"seed_{seed}/result.json"
    return json.loads(path.read_text()) if path.exists() else None


def main():
    rows = []
    for tissue in ("leaf", "root"):
        for method in ("sequence", "hgnt", *VARIANTS):
            records = {seed: read_result(method, tissue, seed) for seed in SEEDS}
            present = {seed: result for seed, result in records.items() if result is not None}
            if not present:
                continue
            row = {"tissue": tissue, "method": method, "completed_seeds": len(present),
                   "missing_seeds": ",".join(str(seed) for seed in SEEDS if seed not in present)}
            for key in METRICS:
                values = np.array([r["metrics"][key] for r in present.values()], dtype=float)
                row[f"{key}_mean"] = float(values.mean())
                row[f"{key}_std"] = (float(values.std(ddof=1)) if len(values) > 1 else "")
            val = np.array([r["best_val_mse"] for r in present.values()], dtype=float)
            row["best_val_mse_mean"] = float(val.mean())
            row["best_val_mse_std"] = (float(val.std(ddof=1)) if len(val) > 1 else "")
            row["seed42_val_mse"] = (present[42]["best_val_mse"] if 42 in present else "")
            if method in VARIANTS:
                row["operator"], row["depth"], row["fusion"] = VARIANTS[method]
                row["n_parameters"] = next(iter(present.values()))["n_parameters"]
            else:
                row.update({"operator": "", "depth": "", "fusion": "", "n_parameters": ""})
            rows.append(row)
    out = HERE / "Results_Rice_Graph_Search/comparison.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(out, flush=True)
    ranked = []
    for tissue in ("leaf", "root"):
        complete = sorted((row for row in rows
                           if row["tissue"] == tissue and row["method"] in GRID_VARIANTS
                           and row["completed_seeds"] == 3),
                          key=lambda row: row["best_val_mse_mean"])
        if len(complete) != len(GRID_VARIANTS):
            raise RuntimeError(f"Incomplete full grid for {tissue}: {len(complete)}/30")
        for rank, row in enumerate(complete, 1):
            ranked.append({"validation_rank": rank, **row})
    ranked_out = HERE / "Results_Rice_Graph_Search/full_grid_ranked.csv"
    with ranked_out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ranked[0])
        writer.writeheader()
        writer.writerows(ranked)
    print(ranked_out, flush=True)
    for tissue in ("leaf", "root"):
        print(f"\n{tissue}: three-seed mean validation ranking", flush=True)
        for row in (item for item in ranked if item["tissue"] == tissue):
            print(f"  {row['validation_rank']:>2}. {row['method']:<18} "
                  f"val={row['best_val_mse_mean']:.5f} R2={row['r2_mean']:.4f}", flush=True)


if __name__ == "__main__":
    main()
