"""Audit test predictions and export backbone, graph and edge-coverage tables."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from protocol import SEEDS, TASKS, matches_protocol


METRICS = ("r2", "pearson", "spearman")
KEYS = ("task", "model", "condition", "architecture")
CONTROLS = ("sequence_only", "graph_no_edges", "randomized_graph", "ppi_only",
            "tf_only", "unified_graph")


def read_predictions(path):
    table = pd.read_csv(path, sep="\t" if path.suffix == ".tsv" else ",", dtype={"gene_id": str})
    table = table.set_index("gene_id", verify_integrity=True).sort_index()
    if {"label", "prediction"} <= set(table.columns):
        return table.index, table[["label"]].to_numpy(), table[["prediction"]].to_numpy()
    observed = [col for col in table if col.startswith("true__")]
    predicted = [col.replace("true__", "pred__", 1) for col in observed]
    if not observed or set(predicted) != {col for col in table if col.startswith("pred__")}:
        raise ValueError(f"Inconsistent multi-output columns: {path}")
    return table.index, table[observed].to_numpy(), table[predicted].to_numpy()


def metrics(y, prediction):
    values = {key: np.nan for key in METRICS}
    if len(y) < 3:
        return values
    ss_total = np.square(y - y.mean(0)).sum(0)
    if np.all(ss_total > 0):
        values["r2"] = float(np.mean(1 - np.square(y - prediction).sum(0) / ss_total))
    if np.all(np.std(y, axis=0) > 0) and np.all(np.std(prediction, axis=0) > 0):
        pairs = list(zip(y.T, prediction.T, strict=True))
        values["pearson"] = float(np.mean([stats.pearsonr(a, b).statistic for a, b in pairs]))
        values["spearman"] = float(np.mean([stats.spearmanr(a, b).statistic for a, b in pairs]))
    return values


def result_metrics(result):
    raw = result.get("macro_metrics", result.get("metrics"))
    return {key: raw[key] if key in raw else raw[f"{key}_corr"] for key in METRICS}


def paired_test(values):
    x = np.asarray(values)
    if len(x) != len(SEEDS) or not np.isfinite(x).all():
        return {"paired_t_p": np.nan, "ci_low": np.nan, "ci_high": np.nan, "sign_flip_p": np.nan}
    mean = x.mean()
    scale = stats.sem(x)
    flips = np.asarray(list(itertools.product((-1, 1), repeat=len(x))))
    p_exact = np.mean(np.abs((flips * x).mean(axis=1)) >= abs(mean) - 1e-12)
    if scale <= 0:
        return {"paired_t_p": np.nan, "ci_low": np.nan, "ci_high": np.nan, "sign_flip_p": p_exact}
    low, high = stats.t.interval(0.95, len(x) - 1, loc=mean, scale=scale)
    return {"paired_t_p": float(stats.ttest_1samp(x, 0).pvalue), "ci_low": low, "ci_high": high,
            "sign_flip_p": p_exact}


def summarize(root):
    by_seed, deltas, edge_rows = [], [], []
    buckets = {}
    matrix = root / "experiment_matrix.json"
    expected = pd.DataFrame(json.loads(matrix.read_text())) if matrix.is_file() else None
    plan_keys = (*KEYS, "seed")
    planned = set(expected[list(plan_keys)].itertuples(index=False, name=None)) if expected is not None else None
    for path in sorted(root.glob("runs/*/*/*/seed_*/run_record.json")):
        record = json.loads(path.read_text())
        if not matches_protocol(record):
            continue
        if planned is not None and tuple(record[key] for key in plan_keys) not in planned:
            continue
        result = json.loads((root / record["result"]).read_text())
        predictions = root / record["predictions"]
        ids, y, yhat = read_predictions(predictions)
        if not (np.isfinite(y).all() and np.isfinite(yhat).all()):
            raise ValueError(f"Nonfinite values in {predictions}")
        scores = result_metrics(result)
        recomputed = metrics(y, yhat)
        if any(not np.isclose(value, recomputed[metric], atol=2e-5, rtol=0) for metric, value in scores.items()):
            raise ValueError(f"Saved scores do not match predictions: {predictions}")
        row = {key: record[key] for key in (*KEYS, "seed")}
        by_seed.append({**row, **scores, "n_test": len(ids), "n_outputs": y.shape[1],
                        "best_val_mse": result["best_val_mse"], "predictions": record["predictions"],
                        "epoch_limit": result.get("configuration", {}).get("epochs", 300),
                        "train_seconds": result.get("total_seconds", result.get("seconds")),
                        "head_parameters": result.get("n_parameters"),
                        "train_peak_gpu_gib": result.get("peak_gpu_allocated_gib")})
        key = (record["task"], record["model"], record["seed"])
        condition = (record["condition"], record["architecture"])
        experiments = buckets.setdefault(key, {})
        if condition in experiments:
            raise ValueError(f"Duplicate run record: {path}")
        experiments[condition] = (ids, y, yhat, scores)
    if not by_seed:
        raise ValueError(f"No complete runs under {root / 'runs'}")
    for (task, model, seed), experiments in sorted(buckets.items()):
        split = json.loads((root / "splits" / task / f"seed_{seed}/audit.json").read_text())
        graph = pd.DataFrame.from_dict(split["test_edges"], orient="index")
        first_ids, first_y, *_ = next(iter(experiments.values()))
        if set(first_ids) != set(graph.index):
            raise ValueError(f"Predictions do not cover the frozen test targets: {task}/{model}/{seed}")
        for mode, (ids, y, _, _) in experiments.items():
            if not first_ids.equals(ids) or not np.array_equal(first_y, y):
                raise ValueError(f"Unpaired genes or labels: {task}/{model}/{seed}/{mode}")
        primary = TASKS[task].graph_variant
        degree = graph.reindex(first_ids).sum(axis=1).to_numpy()
        heads_with_controls = {architecture for mode, architecture in experiments
                               if mode in CONTROLS and mode != "sequence_only"}
        for architecture in sorted(heads_with_controls | {primary}):
            reference = experiments.get(("hgnt", architecture),
                                        experiments.get((architecture, architecture)))
            if reference is None:
                continue
            _, y, real, real_scores = reference
            for control in CONTROLS:
                base_key = (control, "none" if control == "sequence_only" else architecture)
                if base_key not in experiments:
                    continue
                _, _, base, base_scores = experiments[base_key]
                key = {"task": task, "model": model, "architecture": architecture,
                       "seed": seed, "control": control}
                deltas.append({**key, **{metric: real_scores[metric] - base_scores[metric] for metric in METRICS}})
                if control not in ("sequence_only", "graph_no_edges"):
                    continue
                for group, mask in (("has_edge", degree > 0), ("no_edge", degree == 0)):
                    left, right = metrics(y[mask], real[mask]), metrics(y[mask], base[mask])
                    edge_rows.append({**key, "group": group, "n": int(mask.sum()),
                                      **{metric: left[metric] - right[metric] for metric in METRICS}})

    output = root / "tables"
    output.mkdir(exist_ok=True)
    seed_table = pd.DataFrame(by_seed)
    seed_table.to_csv(output / "performance_by_seed.csv", index=False)
    summary = seed_table.groupby(list(KEYS), sort=False).agg(
        n_seeds=("seed", "nunique"), best_val_mse=("best_val_mse", "mean"),
        epoch_limit=("epoch_limit", "first"),
        **{f"{name}_{stat}": (name, stat) for name in METRICS for stat in ("mean", "std")},
    ).reset_index()
    summary["complete"] = summary.n_seeds.eq(len(SEEDS))
    summary.to_csv(output / "performance_mean_std.csv", index=False)
    reference_mask = summary.condition.eq("hgnt") | summary.condition.eq(summary.architecture)
    ranking = summary.loc[reference_mask & summary.complete].sort_values("best_val_mse")
    ranking["rank_by_validation"] = ranking.groupby(["task", "model", "epoch_limit"]).cumcount() + 1
    ranking.to_csv(output / "architecture_validation.csv", index=False)
    if deltas:
        paired = pd.DataFrame(deltas)
        paired.to_csv(output / "paired_by_seed.csv", index=False)
        comparison = []
        for (task, model, architecture, control), frame in paired.groupby(["task", "model", "architecture", "control"]):
            for metric in METRICS:
                values = frame[metric]
                comparison.append({"task": task, "model": model, "architecture": architecture,
                                   "control": control, "metric": metric,
                                   "n_seeds": len(frame), "delta_mean": values.mean(), "delta_sd": values.std(),
                                   **paired_test(values)})
        tests = pd.DataFrame(comparison)
        tests["paired_t_p_holm"] = np.nan
        for _, group in tests.groupby(["task", "model", "architecture", "metric"]):
            p = group.paired_t_p.dropna().sort_values()
            tests.loc[p.index, "paired_t_p_holm"] = np.minimum(
                1.0, np.maximum.accumulate(p.to_numpy() * np.arange(len(p), 0, -1)))
        tests.to_csv(output / "paired_summary.csv", index=False)
    if edge_rows:
        edge = pd.DataFrame(edge_rows)
        edge.to_csv(output / "edge_groups_by_seed.csv", index=False)
        edge.groupby(["task", "model", "architecture", "control", "group"]).agg(
            n_mean=("n", "mean"), n_seeds=("seed", "nunique"),
            **{f"{name}_{stat}": (name, stat) for name in METRICS for stat in ("mean", "std")},
            **{f"{name}_n_valid": (name, "count") for name in METRICS},
        ).reset_index().to_csv(output / "edge_groups_summary.csv", index=False)
    if expected is not None:
        completed = seed_table[list(KEYS) + ["seed"]].assign(completed=True)
        expected.merge(completed, how="left", on=list(KEYS) + ["seed"], validate="one_to_one").assign(
            complete=lambda frame: frame.completed.eq(True)
        ).drop(columns="completed").to_csv(output / "completion.csv", index=False)
    print(f"Wrote checks and summaries for {len(seed_table)} seed-level runs to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    summarize(parser.parse_args().output)
