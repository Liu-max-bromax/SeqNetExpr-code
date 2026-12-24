#!/usr/bin/env python3
"""Audit and compare selected graph models to every Table-1 baseline by task."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


HERE = Path(__file__).resolve().parent
ALL = HERE.parent
OUT = HERE / "all_dataset_significance"
SEEDS = (42, 456, 1024)
METRICS = ("r2", "pearson", "spearman")
ANIMAL = pd.read_csv(HERE / "crayfish_b/integrated_animal/table_1.csv")
PLANT_MAIN = pd.read_csv(HERE / "plant_review/table_1_main_selected.csv")
PLANT_SUPP = pd.read_csv(HERE / "plant_review/table_1_models_DRAFT.csv")
PLANT_SUPP = PLANT_SUPP[PLANT_SUPP.task.str.endswith("_a") &
                        ~PLANT_SUPP.task.str.startswith("rice_")]
PLANT_BY_SEED = {
    source: pd.read_csv(HERE / f"plant_{source}_corrected_summary/performance_by_seed.csv")
    for source in ("original", "external")
}
ML_NAMES = {"LightGBM": "lightgbm", "XGBoost": "xgboost",
            "Random Forest": "random_forest", "RandomForest": "random_forest",
            "SVM": "svm", "Ridge": "ridge"}
DEEP_NAMES = {"DeepCRE": "deepcre", "Basenji2": "basenji2",
              "PlantCRE/Basenji2": "plantcre_basenji2", "DeepCBA": "deepcba"}


def run(root: Path, seed: int) -> tuple[dict, Path]:
    path = root / f"seed_{seed}/result.json"
    result = json.loads(path.read_text())
    score = result.get("macro_metrics", result.get("metrics"))
    if score is None:
        raise ValueError(f"Missing test metrics: {path}")
    values = {"r2": float(score["r2"]),
              "pearson": float(score.get("pearson", score.get("pearson_corr"))),
              "spearman": float(score.get("spearman", score.get("spearman_corr")))}
    if not np.isfinite(list(values.values())).all():
        raise ValueError(f"Nonfinite test metrics: {path}")
    return values, path


def animal_root(task: str, method: str) -> Path:
    if task == "crayfish_b":
        base = HERE / "crayfish_b/results"
        if method == "NT + graph":
            return base / "nt_selected_graph/gcn2_qv/crayfish/expression/hgnt"
        if method in ML_NAMES:
            return base / "ml" / ML_NAMES[method]
        if method == "DeepCRE":
            return base / "deepcre/deepcre"
        if method == "Basenji2":
            return base / "basenji2/basenji2"
        if method == "DeepCBA":
            return base / "deepcba"
    if task == "crayfish_a":
        base = ALL / "new_crayfish"
        if method == "NT + graph":
            return ALL / "encoder_baselines/Results_Crayfish_SinglePPI_Graph_Grid/gcn2_qv/crayfish/expression/hgnt"
        if method in ML_NAMES or method == "DeepCRE":
            model = ML_NAMES.get(method, "deepcre")
            return base / "Results_RefSeq_ProteinCoding_Harmonized" / model
        if method == "Basenji2":
            return base / "Results_RefSeq_ProteinCoding_Basenji2/basenji2"
        if method == "DeepCBA":
            return base / "Results_RefSeq_ProteinCoding_DeepCBA_STRING_PPI"
    if task in ("human_primary", "mouse_primary"):
        species = task.split("_")[0]
        if method == "NT + graph":
            return ALL / "encoder_baselines/Results_Backbone_Comparison_Zscore_FixedInit/reference" / species / "expression/hgnt"
        base = ALL / "new_human_mouse/UpdatedBaselines/results"
        if method in ML_NAMES:
            return base / "ml" / species / ML_NAMES[method]
        if method in DEEP_NAMES and method != "DeepCBA":
            return base / "sequence_models" / species / DEEP_NAMES[method]
        if method == "DeepCBA":
            return base / "deepcba" / species / "deepcba"
        if method == "Enformer":
            return base / "enformer" / species / "enformer"
    if task in ("human_hpa", "mouse_ebi"):
        species = "human" if task == "human_hpa" else "mouse"
        base = HERE / ("human_hpa_trial" if species == "human" else "mouse_alt_expression")
        if method == "NT + graph":
            return base / "results_nt/nt" / species / "expression/hgnt"
        if method in ML_NAMES:
            return base / "results_ml_baselines" / ML_NAMES[method]
        if method in DEEP_NAMES:
            return base / "results_deep_baselines" / species / DEEP_NAMES[method]
        if method == "Enformer":
            sub = "results_enformer_original_minibatch" if species == "human" else "results_enformer"
            return base / sub / species / "enformer"
    if task in ("fish_stage18", "fish_bgee8"):
        if task == "fish_stage18":
            base = ALL / "new_zebrafish"
            nt = base / "Results_Fish_Backbone_Graph/reference/gcn2_qv"
            ml = base / "Results_Fish_Comparators/ml"
            deep = base / "Results_Fish_Comparators/sequence"
        else:
            base = HERE / "zebrafish_bgee_trial"
            nt = base / "results_backbones/reference/gcn2_qv"
            ml = base / "results_baselines/ml"
            deep = base / "results_baselines/sequence"
        if method == "NT + graph":
            return nt
        if method in ML_NAMES:
            return ml / ML_NAMES[method]
        if method in DEEP_NAMES:
            name = "plantcre_basenji2" if method == "Basenji2" else DEEP_NAMES[method]
            return deep / name
    raise KeyError(f"Unmapped animal result: {task}/{method}")


def plant_root(task: str, method: str, main: bool) -> Path | None:
    species, tissue, label = task.split("_")
    if method == "AgroNT + graph":
        if species == "rice":
            return ALL / "new_rice/Results_Rice_Universal_Graph/reference" / tissue
        if main:
            matched = pd.read_csv(HERE / "selected_graph_controls/by_seed.csv")
            matched = matched[matched.task.eq(task) & matched["mode"].eq("hgnt")]
            if len(matched) != 3:
                raise ValueError(f"Missing selected graph: {task}")
            return Path(matched.iloc[0].source).parent.parent
        return HERE / "plant_original_backbone_results/reference" / species / tissue / "hgnt"
    if species == "rice":
        category = "ml" if method in ML_NAMES else "sequence"
        name = ML_NAMES.get(method, DEEP_NAMES.get(method))
        return ALL / "new_rice/Results_Rice_Comparators" / category / name / tissue
    return None


def plant_baseline_csv(task: str, method: str) -> tuple[dict[int, dict], str]:
    species, tissue, label = task.split("_")
    source = "original" if label == "a" else "external"
    frame = PLANT_BY_SEED[source]
    frame = frame[frame.model.eq(method) & frame.species.eq(species) &
                  frame.tissue.eq(tissue)].set_index("seed")
    if set(frame.index) != set(SEEDS):
        raise ValueError(f"Missing corrected plant baseline: {task}/{method}")
    path = HERE / f"plant_{source}_corrected_summary/performance_by_seed.csv"
    return ({seed: {metric: float(frame.loc[seed, metric]) for metric in METRICS}
             for seed in SEEDS}, str(path))


def prediction_audit(ref_path: Path, base_path: Path) -> str:
    suffix = ".tsv" if ("new_zebrafish" in str(ref_path) or
                        "zebrafish_bgee_trial" in str(ref_path)) else ".csv"
    left = ref_path.with_name("test_predictions" + suffix)
    right = base_path.with_name("test_predictions" + suffix)
    if not left.is_file() or not right.is_file():
        return "seed_metrics_only_no_prediction_file"
    sep = "\t" if suffix == ".tsv" else ","
    a, b = (pd.read_csv(path, sep=sep).set_index("gene_id", verify_integrity=True)
            for path in (left, right))
    if set(a.index) != set(b.index):
        return "different_test_gene_sets"
    keys = [key for key in a if key == "label" or key.startswith("true__")]
    if keys != [key for key in b if key == "label" or key.startswith("true__")]:
        return "different_label_columns"
    if not np.allclose(a[keys].to_numpy(), b.loc[a.index, keys].to_numpy(),
                       rtol=0, atol=2e-5):
        return "different_test_labels"
    return "matched_test_genes_and_labels"


def source_rows(task: str, method: str, family: str, main: bool) -> tuple[dict[int, dict], dict[int, Path | None]]:
    if family == "animal":
        root = animal_root(task, method)
    else:
        root = plant_root(task, method, main)
    if root is None:
        values, path = plant_baseline_csv(task, method)
        return values, {seed: Path(path) for seed in SEEDS}
    results = {seed: run(root, seed) for seed in SEEDS}
    return ({seed: results[seed][0] for seed in SEEDS},
            {seed: results[seed][1] for seed in SEEDS})


def compare_published(row: pd.Series, values: dict[int, dict], task: str, method: str) -> None:
    for metric in METRICS:
        vector = np.array([values[seed][metric] for seed in SEEDS])
        expected = [float(row[f"{metric}_mean"]), float(row[f"{metric}_std"])]
        observed = [float(vector.mean()), float(vector.std(ddof=1))]
        if not np.allclose(observed, expected, atol=2e-5, rtol=0):
            raise ValueError(f"Published results mismatch: {task}/{method}/{metric}: {observed} != {expected}")


def exact_p(differences: np.ndarray) -> float:
    observed = abs(float(differences.mean()))
    null = [abs(float(np.mean(differences * signs)))
            for signs in itertools.product((-1, 1), repeat=len(differences))]
    return sum(value >= observed - 1e-12 for value in null) / len(null)


def holm(values: pd.Series) -> pd.Series:
    result = pd.Series(index=values.index, dtype=float)
    previous = 0.0
    for rank, index in enumerate(values.sort_values().index):
        previous = max(previous, min(1.0, (len(values) - rank) * values[index]))
        result[index] = previous
    return result


def build_task(task: str, frame: pd.DataFrame, family: str, main: bool,
               summary: list[dict], by_seed: list[dict], audit: list[dict]) -> None:
    reference = "NT + graph" if family == "animal" else "AgroNT + graph"
    rows = frame[frame.task.eq(task)]
    selected = rows[rows.method.eq(reference)]
    if len(selected) != 1:
        raise ValueError(f"Missing selected graph model: {task}")
    ref_values, ref_paths = source_rows(task, reference, family, main)
    compare_published(selected.iloc[0], ref_values, task, reference)
    for row in rows.itertuples(index=False):
        if row.method == reference:
            continue
        if row.status == "not_run":
            audit.append({"task": task, "comparison": row.method, "status": "not_run"})
            continue
        baseline = row.method
        values, paths = source_rows(task, baseline, family, main)
        compare_published(rows[rows.method.eq(baseline)].iloc[0], values, task, baseline)
        checks = []
        for seed in SEEDS:
            check = prediction_audit(ref_paths[seed], paths[seed])
            checks.append(check)
            for metric in METRICS:
                by_seed.append({"task": task, "set": "main" if main else "supplement",
                                "baseline": baseline, "metric": metric, "seed": seed,
                                "reference": ref_values[seed][metric],
                                "baseline_value": values[seed][metric],
                                "difference": ref_values[seed][metric] - values[seed][metric],
                                "reference_source": str(ref_paths[seed]),
                                "baseline_source": str(paths[seed])})
        check_set = set(checks)
        if check_set & {"different_test_gene_sets", "different_label_columns", "different_test_labels"}:
            raise ValueError(f"Unmatched task baseline: {task}/{baseline}: {checks}")
        audit.append({"task": task, "comparison": baseline,
                      "status": ";".join(sorted(check_set))})
        for metric in METRICS:
            diffs = np.array([ref_values[seed][metric] - values[seed][metric]
                              for seed in SEEDS])
            mean, sd = float(diffs.mean()), float(diffs.std(ddof=1))
            se = sd / np.sqrt(len(SEEDS))
            p = float(stats.ttest_1samp(diffs, 0).pvalue) if sd else (0.0 if mean else 1.0)
            critical = float(stats.t.ppf(0.975, len(SEEDS) - 1))
            summary.append({"task": task, "family": family,
                            "set": "main" if main else "supplement",
                            "reference": reference, "baseline": baseline, "metric": metric,
                            "n_seeds": len(SEEDS),
                            "reference_mean": float(np.mean([ref_values[s][metric] for s in SEEDS])),
                            "baseline_mean": float(np.mean([values[s][metric] for s in SEEDS])),
                            "mean_paired_difference": mean, "sd_paired_difference": sd,
                            "t_95ci_low": mean - critical * se,
                            "t_95ci_high": mean + critical * se,
                            "paired_t_p_two_sided": p,
                            "exact_sign_flip_p_two_sided": exact_p(diffs),
                            "reference_higher_all_seeds": bool(np.all(diffs > 0)),
                            "audit": ";".join(sorted(check_set))})


def main() -> None:
    coverage = pd.read_csv(HERE / "plant_corrected_ml_coverage.csv")
    if not coverage.same_gene_ids.all() or not coverage.same_count.all():
        raise ValueError("Corrected plant ML coverage audit failed")
    summary, by_seed, audit = [], [], []
    for task in ANIMAL.task.unique():
        build_task(task, ANIMAL, "animal", True, summary, by_seed, audit)
    for task in PLANT_MAIN.task.unique():
        build_task(task, PLANT_MAIN, "plant", True, summary, by_seed, audit)
    for task in PLANT_SUPP.task.unique():
        build_task(task, PLANT_SUPP, "plant", False, summary, by_seed, audit)
    result = pd.DataFrame(summary)
    for (_, _), indices in result.groupby(["task", "metric"]).groups.items():
        idx = list(indices)
        result.loc[idx, "holm_p_t_within_task_metric"] = holm(
            result.loc[idx, "paired_t_p_two_sided"]).to_numpy()
        result.loc[idx, "holm_p_exact_within_task_metric"] = holm(
            result.loc[idx, "exact_sign_flip_p_two_sided"]).to_numpy()
    if result.task.nunique() != 26:
        raise ValueError(f"Expected 26 separate tasks, got {result.task.nunique()}")
    OUT.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT / "all_comparisons.csv", index=False)
    pd.DataFrame(by_seed).to_csv(OUT / "paired_by_seed.csv", index=False)
    pd.DataFrame(audit).to_csv(OUT / "source_and_pairing_audit.csv", index=False)
    for family in ("animal", "plant"):
        result[result.family.eq(family)].to_csv(OUT / f"{family}_comparisons.csv", index=False)
    print(f"Tasks={result.task.nunique()}, comparisons={len(result)//3}, metrics={len(result)}")
    print(pd.DataFrame(audit).groupby("status").size().to_string())
    print(result.groupby(["family", "set"]).agg(tasks=("task", "nunique"),
                                                 metric_rows=("metric", "size")).to_string())


if __name__ == "__main__":
    main()
