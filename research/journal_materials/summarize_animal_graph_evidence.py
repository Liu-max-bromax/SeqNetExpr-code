#!/usr/bin/env python3
"""Audit paired animal graph controls and test-gene edge-coverage gains."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import r2_score


HERE = Path(__file__).resolve().parent
ALL = HERE.parent
ENCODER = ALL / "encoder_baselines"
sys.path.insert(0, str(ENCODER))
from train_backbone_comparison import build_task  # noqa: E402


SPECIES = ("human", "mouse", "crayfish")
MODELS = ("reference", "dnabert2", "gena", "hyenadna")
SEEDS = (42, 456, 1024)
MODES = ("sequence_only", "hgnt", "graph_no_edges", "randomized_graph")
TOP_TWO = {"human": ("reference", "gena"),
           "mouse": ("reference", "dnabert2"),
           "crayfish": ("dnabert2", "reference")}
SOURCE_ROOTS = {
    "human": ENCODER / "Results_Backbone_Comparison_Zscore_FixedInit",
    "mouse": ENCODER / "Results_Backbone_Comparison_Zscore_FixedInit",
    "crayfish": ENCODER / "Results_Backbone_Comparison_Crayfish_STRING_PPI",
}


def paths(root, species, model, mode, seed):
    directory = root / model / species / "expression" / mode / f"seed_{seed}"
    return directory / "result.json", directory / "test_predictions.csv"


def result_root(species, model, mode, controls):
    if mode in ("sequence_only", "hgnt"):
        return SOURCE_ROOTS[species]
    if model == "reference":
        return ENCODER / ("Results_Network_Controls_Current" if species != "crayfish"
                          else "Results_Network_Controls_Crayfish_Current")
    return controls / ("controls_human_mouse" if species != "crayfish"
                       else "controls_crayfish")


def read_run(species, model, mode, seed, controls):
    result_path, prediction_path = paths(result_root(species, model, mode, controls),
                                         species, model, mode, seed)
    if not result_path.exists() or not prediction_path.exists():
        raise FileNotFoundError(f"Missing matched run: {result_path} / {prediction_path}")
    result = json.loads(result_path.read_text())
    if (result["species"], result["model"], result["seed"], result["mode"]) != (
            species, model, seed, mode):
        raise ValueError(f"Run identity mismatch: {result_path}")
    predictions = pd.read_csv(prediction_path).set_index("gene_id", verify_integrity=True)
    if not predictions[["label", "prediction"]].notna().all().all():
        raise ValueError(f"Nonfinite prediction or label: {prediction_path}")
    return result, predictions


def metrics(labels, predictions):
    if len(labels) < 3:
        return {name: np.nan for name in ("r2", "pearson", "spearman", "mae", "rmse")}
    error = predictions - labels
    return {
        "r2": float(r2_score(labels, predictions)),
        "pearson": float(pearsonr(labels, predictions).statistic),
        "spearman": float(spearmanr(labels, predictions).statistic),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
    }


def graph_groups(species, seed, output_dir):
    task = build_task(species, seed, output_dir / "task_audit" / species / f"seed_{seed}")
    genes = task["genes"]
    counts = {}
    for relation in ("ppi", "tf"):
        if relation not in task["graph"]:
            counts[relation] = torch.zeros(len(genes), dtype=torch.long)
            continue
        edges = task["graph"][relation][0].cpu()
        edges = edges[:, edges[0] != edges[1]]
        counts[relation] = torch.bincount(edges[1], minlength=len(genes))
    test_indices = task["indices"]["test"].cpu().tolist()
    labels = {str(genes[index]): {"ppi_degree": int(counts["ppi"][index]),
                                   "tf_in_degree": int(counts["tf"][index])}
              for index in test_indices}
    target_count = int(task["audit"].get(
        "target_count", task["audit"].get("target_nodes", len(genes))))
    target_any = (counts["ppi"][:target_count] + counts["tf"][:target_count]) > 0
    audit = {"species": species, "seed": seed, "target_count": target_count,
             "test_count": len(test_indices),
             "covered_targets_all": int(target_any.sum()),
             "covered_targets_test": sum(info["ppi_degree"] + info["tf_in_degree"] > 0
                                         for info in labels.values()),
             "graph_nodes": len(genes),
             "ppi_directed_edges": int(task["graph"]["ppi"][0].shape[1]),
             "tf_directed_edges": int(task["graph"]["tf"][0].shape[1])
             if "tf" in task["graph"] else 0}
    del task
    gc.collect()
    return labels, audit


def group_name(info):
    ppi, tf = info["ppi_degree"] > 0, info["tf_in_degree"] > 0
    if ppi and tf:
        return "ppi_and_tf"
    if ppi:
        return "ppi_only"
    if tf:
        return "tf_only"
    return "no_edge"


def summarize_numeric(frame, keys, group_cols):
    summary = frame.groupby(group_cols, dropna=False)[keys].agg(["mean", "std"])
    summary.columns = [f"{name}_{stat}" for name, stat in summary.columns]
    return summary.reset_index()


def run(output_dir, controls):
    output_dir.mkdir(parents=True, exist_ok=True)
    run_rows, delta_rows, group_rows, group_gain_rows, gene_rows = [], [], [], [], []
    coverage_rows = []
    for species in SPECIES:
        for seed in SEEDS:
            coverage, audit = graph_groups(species, seed, output_dir)
            coverage_rows.append(audit)
            for model in MODELS:
                records, result_meta = {}, {}
                for mode in MODES:
                    result, pred = read_run(species, model, mode, seed, controls)
                    records[mode] = pred
                    result_meta[mode] = result
                    run_rows.append({"species": species, "model": model, "seed": seed,
                                     "mode": mode, "n": len(pred),
                                     **{metric: float(result["metrics"][metric])
                                        for metric in ("r2", "pearson", "spearman")},
                                     "best_val_mse": float(result["best_val_mse"]),
                                     "parameters": int(result["n_parameters"])})
                real = result_meta["hgnt"]
                for mode in ("graph_no_edges", "randomized_graph"):
                    control = result_meta[mode]
                    for field in ("n_parameters", "feature_source",
                                  "feature_normalization"):
                        if real[field] != control[field]:
                            raise ValueError(f"Mismatched {field}: {species}/{model}/{seed}/{mode}")
                    for field in ("split_chromosomes", "split_counts", "split_sizes"):
                        if real["split_audit"].get(field) != control["split_audit"].get(field):
                            raise ValueError(f"Mismatched {field}: {species}/{model}/{seed}/{mode}")
                baseline = records["sequence_only"].sort_index()
                for mode, pred in records.items():
                    pred = pred.sort_index()
                    if not pred.index.equals(baseline.index):
                        raise ValueError(f"Test genes differ: {species}/{model}/{seed}/{mode}")
                    if not np.allclose(pred["label"], baseline["label"], atol=1e-6):
                        raise ValueError(f"Test labels differ: {species}/{model}/{seed}/{mode}")
                rows = {row["mode"]: row for row in run_rows
                        if row["species"] == species and row["model"] == model
                        and row["seed"] == seed}
                for other in ("sequence_only", "graph_no_edges", "randomized_graph"):
                    delta_rows.append({"species": species, "model": model, "seed": seed,
                                       "contrast": f"hgnt_minus_{other}",
                                       **{f"delta_{metric}": rows["hgnt"][metric] - rows[other][metric]
                                          for metric in ("r2", "pearson", "spearman")}})
                if model not in TOP_TWO[species]:
                    continue
                if set(baseline.index) != set(coverage):
                    raise ValueError(f"Graph coverage and test genes differ: {species}/{seed}")
                group_labels = pd.Series({gene: group_name(info) for gene, info in coverage.items()})
                ppi_degree = pd.Series({gene: info["ppi_degree"] for gene, info in coverage.items()})
                tf_degree = pd.Series({gene: info["tf_in_degree"] for gene, info in coverage.items()})
                for gene in baseline.index:
                    label = float(baseline.loc[gene, "label"])
                    predictions = {mode: float(records[mode].loc[gene, "prediction"])
                                   for mode in MODES}
                    gene_rows.append({
                        "species": species, "model": model, "seed": seed, "gene_id": gene,
                        "group": group_labels[gene], "ppi_degree": int(ppi_degree[gene]),
                        "tf_in_degree": int(tf_degree[gene]), "label": label,
                        **{f"prediction_{mode}": value for mode, value in predictions.items()},
                        **{f"absolute_error_{mode}": abs(value - label)
                           for mode, value in predictions.items()},
                        "absolute_error_reduction_vs_sequence":
                            abs(predictions["sequence_only"] - label)
                            - abs(predictions["hgnt"] - label),
                        "absolute_error_reduction_vs_zero_edge":
                            abs(predictions["graph_no_edges"] - label)
                            - abs(predictions["hgnt"] - label),
                    })
                groups = ("all", "has_edge", "no_edge", "ppi_only", "tf_only", "ppi_and_tf")
                for group in groups:
                    if group == "all":
                        genes = baseline.index
                    elif group == "has_edge":
                        genes = group_labels.index[group_labels != "no_edge"]
                    else:
                        genes = group_labels.index[group_labels == group]
                    if len(genes) == 0:
                        continue
                    target = baseline.loc[genes, "label"].to_numpy()
                    row_base = {"species": species, "model": model, "seed": seed,
                                "group": group, "n": len(genes),
                                "mean_ppi_degree": float(ppi_degree.loc[genes].mean()),
                                "mean_tf_in_degree": float(tf_degree.loc[genes].mean())}
                    group_metrics = {}
                    for mode in MODES:
                        prediction = records[mode].loc[genes, "prediction"].to_numpy()
                        group_metrics[mode] = metrics(target, prediction)
                        group_rows.append({**row_base, "mode": mode,
                                           **group_metrics[mode]})
                    for other in ("sequence_only", "graph_no_edges", "randomized_graph"):
                        graph_prediction = records["hgnt"].loc[genes, "prediction"].to_numpy()
                        other_prediction = records[other].loc[genes, "prediction"].to_numpy()
                        graph_abs_error = np.abs(graph_prediction - target)
                        other_abs_error = np.abs(other_prediction - target)
                        group_gain_rows.append({
                            **row_base, "contrast": f"hgnt_minus_{other}",
                            **{f"delta_{metric}": group_metrics["hgnt"][metric]
                               - group_metrics[other][metric]
                               for metric in ("r2", "pearson", "spearman")},
                            "mae_reduction": float(np.mean(other_abs_error - graph_abs_error)),
                            "fraction_genes_better": float(np.mean(graph_abs_error < other_abs_error)),
                        })
            print(f"Audited {species}/seed={seed}", flush=True)
    tables = {
        "animal_backbone_by_seed.csv": pd.DataFrame(run_rows),
        "animal_graph_gain_by_seed.csv": pd.DataFrame(delta_rows),
        "top2_test_coverage_by_seed.csv": pd.DataFrame(coverage_rows),
        "top2_group_metrics_by_seed.csv": pd.DataFrame(group_rows),
        "top2_group_gain_by_seed.csv": pd.DataFrame(group_gain_rows),
        "top2_gene_level_gain_INTERNAL.csv": pd.DataFrame(gene_rows),
    }
    numeric = {
        "animal_backbone_summary.csv": (tables["animal_backbone_by_seed.csv"],
                                         ["r2", "pearson", "spearman", "best_val_mse"],
                                         ["species", "model", "mode"]),
        "animal_graph_gain_summary.csv": (tables["animal_graph_gain_by_seed.csv"],
                                           ["delta_r2", "delta_pearson", "delta_spearman"],
                                           ["species", "model", "contrast"]),
        "top2_group_metrics_summary.csv": (tables["top2_group_metrics_by_seed.csv"],
                                            ["n", "r2", "pearson", "spearman", "mae", "rmse"],
                                            ["species", "model", "group", "mode"]),
        "top2_group_gain_summary.csv": (tables["top2_group_gain_by_seed.csv"],
                                         ["n", "delta_r2", "delta_pearson", "delta_spearman",
                                          "mae_reduction", "fraction_genes_better"],
                                         ["species", "model", "group", "contrast"]),
    }
    for name, (frame, keys, group_cols) in numeric.items():
        tables[name] = summarize_numeric(frame, keys, group_cols)
    for name, frame in tables.items():
        frame.to_csv(output_dir / name, index=False, float_format="%.8g")
    metadata = {"species": SPECIES, "models": MODELS, "seeds": SEEDS,
                "modes": MODES, "top_two_selected_by_three_seed_hgnt_r2": TOP_TWO,
                "edge_definition": "non-self incoming edges in actual graph view",
                "source_roots": {key: str(value) for key, value in SOURCE_ROOTS.items()},
                "control_root": str(controls),
                "reference_control_roots": {
                    "human_mouse": str(ENCODER / "Results_Network_Controls_Current"),
                    "crayfish": str(ENCODER / "Results_Network_Controls_Crayfish_Current"),
                },
                "metric_direction": "delta is hgnt minus comparator; MAE reduction positive is better"}
    (output_dir / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print({name: len(frame) for name, frame in tables.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=HERE / "animal_graph_evidence")
    args = parser.parse_args()
    run(args.output_dir, args.output_dir)


if __name__ == "__main__":
    main()
