"""Summarize complete three-seed fish NT architecture runs by task."""

import csv
import json
import statistics
from pathlib import Path


HERE = Path(__file__).resolve().parent
TASKS = {
    "fish_stage18": HERE / "Results_Fish_Architecture_Grid",
    "fish_bgee8": HERE.parent / "journal_materials/zebrafish_bgee_trial/results_architecture_grid",
}
SEEDS = (42, 456, 1024)
METRICS = ("r2", "pearson_corr", "spearman_corr")


def summarize(task, directory):
    rows = []
    model_dir = directory / "reference"
    if not model_dir.exists():
        return rows
    for variant_dir in sorted(path for path in model_dir.iterdir() if path.is_dir()):
        paths = [variant_dir / f"seed_{seed}/result.json" for seed in SEEDS]
        if not all(path.is_file() for path in paths):
            continue
        results = [json.loads(path.read_text()) for path in paths]
        if any(result.get("seed") != seed or result.get("mode") != variant_dir.name
               or result.get("model") != "reference"
               for seed, result in zip(SEEDS, results)):
            raise ValueError(f"Inconsistent result metadata: {variant_dir}")
        row = {"task": task, "variant": variant_dir.name, "n_seeds": len(SEEDS)}
        for metric in METRICS:
            values = [float(result["macro_metrics"][metric]) for result in results]
            row[f"{metric}_mean"] = statistics.mean(values)
            row[f"{metric}_std"] = statistics.stdev(values)
        rows.append(row)
    return rows


def main():
    rows = [row for task, directory in TASKS.items() for row in summarize(task, directory)]
    output = HERE / "fish_nt_architecture_grid_summary.csv"
    fields = ["task", "variant", "n_seeds", *(f"{metric}_{stat}"
              for metric in METRICS for stat in ("mean", "std"))]
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    for task in TASKS:
        print(f"{task}: {sum(row['task'] == task for row in rows)}/18 complete variants")
    print(output)


if __name__ == "__main__":
    main()
