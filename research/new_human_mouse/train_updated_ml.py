#!/usr/bin/env python3
"""Five ML baselines on the same protein-coding targets and seeded chromosome splits as HGNT."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from train_HGNT_new_graphs import HERE


BASELINE = HERE / "Results_NT_Frozen_MLP_ProteinCoding_ThreeSeed_ChrSplit"
INPUT = HERE / "UpdatedBaselines" / "inputs"
OUTPUT = HERE / "UpdatedBaselines" / "results" / "ml"
MODELS = ("random_forest", "svm", "ridge", "lightgbm", "xgboost")


def make_model(name, seed):
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=4, max_features="sqrt")
    if name == "svm":
        return SVR(kernel="rbf", C=1.0, epsilon=0.1, gamma="scale")
    if name == "ridge":
        return Ridge(alpha=1.0)
    if name == "lightgbm":
        return lgb.LGBMRegressor(n_estimators=100, learning_rate=0.1, random_state=seed, n_jobs=4, verbose=-1)
    if name == "xgboost":
        return xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=seed, n_jobs=4, verbosity=0)
    raise ValueError(name)


def measures(truth, prediction):
    return {
        "r2": float(r2_score(truth, prediction)),
        "pearson": float(pearsonr(truth, prediction).statistic),
        "spearman": float(spearmanr(truth, prediction).statistic),
        "n": int(len(truth)),
    }


def run_one(species, seed, name, feature_frame, feature_columns, output_root):
    manifest_path = BASELINE / species / "sequence_only" / f"seed_{seed}" / "target_manifest.csv"
    manifest = pd.read_csv(manifest_path, dtype={"gene_id": str, "chromosome": str, "split": str})
    reference_split = HERE / "Results_HGNT_TwoGraph_FullGraph_ThreeSeed_ChrSplit" / species / "strict_hgnt" / f"seed_{seed}" / f"chromosome_split_seed_{seed}.csv"
    reference = pd.read_csv(reference_split, dtype=str)[["gene_id", "chromosome", "split"]]
    if not manifest[["gene_id", "chromosome", "split"]].equals(reference):
        raise ValueError(f"{species} seed={seed}: target/chromosome split differs from HGNT")
    data = manifest.merge(feature_frame, on="gene_id", how="left", validate="one_to_one")
    if len(data) != len(manifest) or data[feature_columns].isna().any().any():
        raise ValueError(f"{species}: incomplete ML feature coverage")
    X = data[feature_columns].to_numpy(dtype=np.float32)
    y = data["label"].to_numpy(dtype=np.float64)
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite ML data")
    phase = {part: np.flatnonzero(data["split"].to_numpy() == part) for part in ("train", "val", "test")}
    if any(len(index) < 2 for index in phase.values()):
        raise ValueError("Empty chromosome phase")
    path = output_root / species / name / f"seed_{seed}"
    path.mkdir(parents=True, exist_ok=True)
    result_path = path / "result.json"
    if result_path.exists():
        result = json.loads(result_path.read_text())
        if result["seed"] != seed or result["model"] != name:
            raise ValueError(f"Stale result: {result_path}")
        return result
    random.seed(seed)
    np.random.seed(seed)
    scaler = StandardScaler()
    train_x = scaler.fit_transform(X[phase["train"]])
    model = make_model(name, seed)
    print(f"Training {species}/{name}/seed={seed}: n_train={len(train_x):,}", flush=True)
    model.fit(train_x, y[phase["train"]])
    predictions = {}
    for part in ("val", "test"):
        index = phase[part]
        predicted = model.predict(scaler.transform(X[index]))
        predictions[part] = measures(y[index], predicted)
        pd.DataFrame({
            "gene_id": data.loc[index, "gene_id"].to_numpy(),
            "chromosome": data.loc[index, "chromosome"].to_numpy(),
            "label": y[index], "prediction": predicted,
        }).to_csv(path / f"{part}_predictions.csv", index=False)
    result = {
        "species": species, "seed": seed, "model": name,
        "metrics": predictions["test"], "val_metrics": predictions["val"],
        "target_count": len(data), "split_counts": {part: len(index) for part, index in phase.items()},
        "feature_columns": feature_columns, "feature_source": str(INPUT / f"{species}_ml_features.csv"),
        "target_manifest": str(manifest_path), "model_params": model.get_params(),
        "scaler_fitted_on": "train chromosome targets only", "data_augmentation": False,
    }
    joblib.dump({"model": model, "scaler": scaler, "feature_columns": feature_columns}, path / "model.joblib", compress=3)
    result_path.write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(f"Completed {species}/{name}/seed={seed}: test_R2={predictions['test']['r2']:.4f}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", choices=("human", "mouse", "all"), default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 456, 1024])
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--output_dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    species_list = ("human", "mouse") if args.species == "all" else (args.species,)
    results = []
    for species in species_list:
        source = INPUT / f"{species}_ml_features.csv"
        if not source.exists():
            raise FileNotFoundError(f"Run prepare_updated_baseline_inputs.py first: {source}")
        features = pd.read_csv(source, dtype={"gene_id": str, "Chromosome": str})
        if features["gene_id"].duplicated().any():
            raise ValueError(f"Duplicate feature IDs: {source}")
        columns = [column for column in features if column not in ("gene_id", "Chromosome", "Strand")]
        for seed in args.seeds:
            for name in args.models:
                result = run_one(species, seed, name, features, columns, args.output_dir)
                results.append({"species": species, "seed": seed, "model": name, **result["metrics"]})
                pd.DataFrame(results).to_csv(args.output_dir / "performance_by_seed.csv", index=False)
    summary = pd.DataFrame(results).groupby(["species", "model"], sort=False).agg(
        seeds_completed=("seed", "count"),
        r2_mean=("r2", "mean"), r2_sd=("r2", "std"),
        pearson_mean=("pearson", "mean"), pearson_sd=("pearson", "std"),
        spearman_mean=("spearman", "mean"), spearman_sd=("spearman", "std"),
    ).reset_index()
    summary.to_csv(args.output_dir / "performance_mean_std.csv", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
