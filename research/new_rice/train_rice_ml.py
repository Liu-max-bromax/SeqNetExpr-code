"""Five historical plant ML baselines on the rice chromosome splits."""

import argparse
import csv
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from build_rice_ml_features import FIELDS
from train_rice_hgnt import HERE, evaluate_regression, load_target_data


METHODS = ("random_forest", "svm", "ridge", "lightgbm", "xgboost")


def make_model(method, seed, jobs):
    if method == "random_forest":
        return RandomForestRegressor(n_estimators=100, random_state=seed,
                                     n_jobs=jobs, max_features="sqrt")
    if method == "svm":
        return SVR(kernel="rbf", C=1.0, epsilon=0.1, gamma="scale")
    if method == "ridge":
        return Ridge(alpha=1.0, random_state=seed)
    if method == "lightgbm":
        return lgb.LGBMRegressor(n_estimators=100, learning_rate=0.1,
                                 random_state=seed, n_jobs=jobs, verbose=-1)
    if method == "xgboost":
        return xgb.XGBRegressor(n_estimators=100, learning_rate=0.1,
                                random_state=seed, n_jobs=jobs, verbosity=0)
    raise ValueError(method)


def save_predictions(path, genes, indices, truth, prediction):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("gene_id", "label", "prediction"))
        writer.writerows((genes[i], float(y), float(p))
                         for i, y, p in zip(indices, truth, prediction))


def train_one(method, tissue, seed, genes, features, args):
    output = args.output_dir / method / tissue / f"seed_{seed}"
    result_file = output / "result.json"
    if result_file.exists() and not args.overwrite:
        print(f"Skip completed: {result_file}", flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    labels, splits, chroms = load_target_data(
        tissue, seed, {gene: i for i, gene in enumerate(genes)})
    train, val, test = (splits[key].numpy() for key in ("train", "val", "test"))
    scaler = StandardScaler()
    x_train = scaler.fit_transform(features[train])
    x_val = scaler.transform(features[val])
    x_test = scaler.transform(features[test])
    model = make_model(method, seed, args.jobs)
    started = time.perf_counter()
    model.fit(x_train, labels[train].numpy())
    val_pred = model.predict(x_val)
    test_pred = model.predict(x_test)
    val_metrics = evaluate_regression(labels[val].numpy(), val_pred)
    test_metrics = evaluate_regression(labels[test].numpy(), test_pred)
    save_predictions(output / "val_predictions.csv", genes, val,
                     labels[val].numpy(), val_pred)
    save_predictions(output / "test_predictions.csv", genes, test,
                     labels[test].numpy(), test_pred)
    result = {"model": method, "tissue": tissue, "seed": seed,
              "val_metrics": val_metrics, "metrics": test_metrics,
              "seconds": time.perf_counter() - started,
              "n_features": len(FIELDS), "feature_names": list(FIELDS),
              "feature_source": str(HERE / "prepared/ml_features.tsv"),
              "target_counts": {key: len(value) for key, value in splits.items()},
              "chromosomes": {key: sorted(value, key=int) for key, value in chroms.items()},
              "configuration": {"feature_scaler": "train-only StandardScaler",
                                "labels": "log2(mean TPM + 1)",
                                "split": "shared chromosome split",
                                "model_parameters": model.get_params()}}
    temp = result_file.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, default=str))
    temp.replace(result_file)
    print(f"DONE {method}/{tissue}/seed={seed}: R2={test_metrics['r2']:.4f} "
          f"PCC={test_metrics['pearson_corr']:.4f} "
          f"SCC={test_metrics['spearman_corr']:.4f} "
          f"seconds={result['seconds']:.1f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--tissues", nargs="+", choices=("leaf", "root"),
                        default=["leaf", "root"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 456, 1024])
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--output-dir", type=Path,
                        default=HERE / "Results_Rice_Comparators/ml")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("jobs must be positive")
    frame = pd.read_csv(HERE / "prepared/ml_features.tsv", sep="\t")
    if frame["gene_id"].duplicated().any() or frame[list(FIELDS)].isna().any().any():
        raise ValueError("Missing or duplicate rice ML features")
    genes = frame["gene_id"].tolist()
    features = frame[list(FIELDS)].to_numpy(dtype=np.float32)
    if not np.isfinite(features).all():
        raise ValueError("Non-finite rice ML features")
    for method in args.methods:
        for tissue in args.tissues:
            for seed in args.seeds:
                train_one(method, tissue, seed, genes, features, args)


if __name__ == "__main__":
    main()
