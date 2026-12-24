"""Summarize completed rice baselines without treating queued runs as results."""

import csv
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SEEDS = (42, 456, 1024)
METRICS = ("r2", "pearson_corr", "spearman_corr")
GROUPS = {
    "ML": (HERE / "Results_Rice_Comparators/ml",
           ("random_forest", "svm", "ridge", "lightgbm", "xgboost")),
    "CNN": (HERE / "Results_Rice_Comparators/sequence",
            ("deepcre", "plantcre_basenji2", "deepcba")),
    "Frozen encoder, no graph": (HERE / "Results_Rice_Backbone_NoGraph",
                                 ("reference", "dnabert2", "gena", "hyenadna", "plantcad2")),
    "Earlier AgroNT controls": (HERE / "Results_Rice_HGNT",
                                ("sequence", "hgnt")),
    "Selected graph architecture": (HERE / "Results_Rice_Graph_Search",
                                    ("gcn2_ntquery",)),
}


def main():
    rows = []
    for group, (root, models) in GROUPS.items():
        for tissue in ("leaf", "root"):
            for model in models:
                records = {}
                for seed in SEEDS:
                    path = root / model / tissue / f"seed_{seed}/result.json"
                    if path.exists():
                        records[seed] = json.loads(path.read_text())
                row = {"group": group, "model": model, "tissue": tissue,
                       "completed_seeds": len(records),
                       "missing_seeds": ",".join(str(seed) for seed in SEEDS if seed not in records)}
                for metric in METRICS:
                    values = np.array([record["metrics"][metric]
                                       for record in records.values()], dtype=float)
                    row[f"{metric}_mean"] = float(values.mean()) if len(values) else ""
                    row[f"{metric}_std"] = (float(values.std(ddof=1))
                                            if len(values) > 1 else "")
                rows.append(row)
    out = HERE / "Results_Rice_Comparators/comparison_status.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(out, flush=True)
    for row in rows:
        print(f"{row['group']}: {row['model']}/{row['tissue']} "
              f"{row['completed_seeds']}/3 R2={row['r2_mean']}", flush=True)


if __name__ == "__main__":
    main()
