"""Summarize same-head controls for selected crayfish and four-plant models."""

import csv
import json
import statistics
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "encoder_baselines"
OUTPUT = HERE / "selected_graph_controls"
SEEDS = (42, 456, 1024)
METRICS = ("r2", "pearson", "spearman")
TASKS = {
    "crayfish_a": BASE / "Results_Crayfish_SinglePPI_Graph_Grid/gcn2_qv/crayfish/expression",
    "zea_leaf_b": BASE / "Results_AgroNT_Plant_Graph_Grid/reference_gatv22_qv/zea/leaf",
    "zea_root_b": BASE / "Results_AgroNT_Plant_Graph_Grid/reference_gatv22_qv/zea/root",
    "sol_leaf_b": BASE / "Results_AgroNT_Plant_Graph_Grid/reference_gcn2_qv/sol/leaf",
    "sol_root_b": BASE / "Results_AgroNT_Plant_Graph_Grid/reference_gcn2_qv/sol/root",
    "ara_leaf_b": BASE / "Results_AgroNT_Plant_Graph_Grid/reference_gcn_qv/ara/leaf",
    "ara_root_b": BASE / "Results_AgroNT_Plant_Graph_Grid/reference_gcn_qv/ara/root",
    "sor_leaf_b": BASE / "Results_AgroNT_Plant_Graph_Grid/reference_gatv22_qv/sor/leaf",
    "sor_root_b": BASE / "Results_AgroNT_Plant_Graph_Grid/reference_gatv22_qv/sor/root",
}
MODES = ("hgnt", "graph_no_edges", "randomized_graph", "ppi_only", "tf_only")


def write_csv(path, fields, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    by_seed, summary, deltas, missing = [], [], [], []
    for task, base in TASKS.items():
        records = {}
        reference_predictions = {}
        for mode in MODES:
            if task == "crayfish_a" and mode in ("ppi_only", "tf_only"):
                continue
            found = []
            for seed in SEEDS:
                path = base / mode / f"seed_{seed}" / "result.json"
                if not path.is_file():
                    missing.append({"task": task, "mode": mode, "seed": seed})
                    continue
                result = json.loads(path.read_text())
                if result["mode"] != mode or result["seed"] != seed:
                    raise ValueError(f"Result identity mismatch: {path}")
                prediction_path = path.with_name("test_predictions.csv")
                prediction = pd.read_csv(prediction_path, usecols=["gene_id", "label"])
                prediction = prediction.set_index("gene_id", verify_integrity=True).sort_index()
                if mode == "hgnt":
                    reference_predictions[seed] = prediction
                else:
                    baseline = reference_predictions.get(seed)
                    if baseline is None or not prediction.index.equals(baseline.index) or not np.allclose(
                            prediction.label, baseline.label, rtol=0, atol=1e-5):
                        raise ValueError(f"Test genes/labels differ for {path}")
                records[(mode, seed)] = result
                found.append(result)
                by_seed.append({"task": task, "architecture": base.parents[1].name,
                                "mode": mode, "seed": seed,
                                **{key: result["metrics"][key] for key in METRICS},
                                "source": str(path)})
            if len(found) == len(SEEDS):
                row = {"task": task, "architecture": base.parents[1].name,
                       "mode": mode, "n_seeds": len(found)}
                for key in METRICS:
                    values = [item["metrics"][key] for item in found]
                    row[f"{key}_mean"] = statistics.mean(values)
                    row[f"{key}_sd"] = statistics.stdev(values)
                summary.append(row)
        for control in ("graph_no_edges", "randomized_graph"):
            for seed in SEEDS:
                full, other = records.get(("hgnt", seed)), records.get((control, seed))
                if full is None or other is None:
                    continue
                deltas.append({"task": task, "control": control, "seed": seed,
                               **{f"delta_{key}": full["metrics"][key] - other["metrics"][key]
                                  for key in METRICS}})
    write_csv(OUTPUT / "by_seed.csv",
              ["task", "architecture", "mode", "seed", *METRICS, "source"], by_seed)
    write_csv(OUTPUT / "mean_sd_complete.csv",
              ["task", "architecture", "mode", "n_seeds",
               *(item for key in METRICS for item in (f"{key}_mean", f"{key}_sd"))],
              summary)
    write_csv(OUTPUT / "paired_deltas_by_seed.csv",
              ["task", "control", "seed", *(f"delta_{key}" for key in METRICS)],
              deltas)
    write_csv(OUTPUT / "missing.csv", ["task", "mode", "seed"], missing)
    print(f"Complete modes: {len(summary)}; missing seed-runs: {len(missing)}")


if __name__ == "__main__":
    main()
