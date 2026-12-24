"""Five multi-output ML baselines on a fish expression task."""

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
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from build_fish_ml_features import FIELDS
from train_multistage import HERE, load_data, evaluate_regression


METHODS = ("random_forest", "svm", "ridge", "lightgbm", "xgboost")


def make_model(method, seed, jobs):
    if method == "random_forest":
        return RandomForestRegressor(n_estimators=100, random_state=seed,
                                     n_jobs=jobs, max_features="sqrt")
    if method == "svm":
        return MultiOutputRegressor(
            SVR(kernel="rbf", C=1.0, epsilon=0.1, gamma="scale"), n_jobs=1)
    if method == "ridge":
        return Ridge(alpha=1.0, random_state=seed)
    if method == "lightgbm":
        return MultiOutputRegressor(
            lgb.LGBMRegressor(n_estimators=100, learning_rate=0.1,
                              random_state=seed, n_jobs=jobs, verbose=-1), n_jobs=1)
    if method == "xgboost":
        return MultiOutputRegressor(
            xgb.XGBRegressor(n_estimators=100, learning_rate=0.1,
                             random_state=seed, n_jobs=jobs, verbosity=0), n_jobs=1)
    raise ValueError(method)


def stage_scores(truth, prediction, stage_cols):
    metrics = {col.removeprefix("log2_mean_tpm_plus_1__"):
               evaluate_regression(truth[:, j], prediction[:, j])
               for j, col in enumerate(stage_cols)}
    keys = ("r2", "pearson_corr", "spearman_corr")
    macro = {key: float(np.mean([row[key] for row in metrics.values()]))
             for key in keys}
    return metrics, macro


def train_one(method, seed, genes, features, args):
    output = args.output_dir / method / f"seed_{seed}"
    result_path = output / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    labels, stage_cols, splits, chroms = load_data(seed, genes, args.labels_file)
    train, val, test = (splits[key].numpy() for key in ("train", "val", "test"))
    scaler = StandardScaler()
    x_train = scaler.fit_transform(features[train])
    x_val = scaler.transform(features[val])
    x_test = scaler.transform(features[test])
    y = labels.numpy()
    model = make_model(method, seed, args.jobs)
    started = time.perf_counter()
    model.fit(x_train, y[train])
    val_pred = np.asarray(model.predict(x_val))
    test_pred = np.asarray(model.predict(x_test))
    n_outputs = len(stage_cols)
    if val_pred.shape != (len(val), n_outputs) or test_pred.shape != (len(test), n_outputs):
        raise ValueError(f"Expected {n_outputs} outputs per fish target")
    val_stage, val_macro = stage_scores(y[val], val_pred, stage_cols)
    test_stage, test_macro = stage_scores(y[test], test_pred, stage_cols)
    output.mkdir(parents=True, exist_ok=True)
    for phase, positions, predictions in (("val", val, val_pred),
                                          ("test", test, test_pred)):
        with (output / f"{phase}_predictions.tsv").open("w", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(["gene_id"] + [f"true__{s}" for s in test_stage] +
                            [f"pred__{s}" for s in test_stage])
            for i, position in enumerate(positions):
                writer.writerow([genes[position]] + y[position].tolist() +
                                predictions[i].tolist())
    result = {"method": method, "seed": seed, "macro_metrics": test_macro,
              "stage_metrics": test_stage, "val_macro_metrics": val_macro,
              "val_stage_metrics": val_stage,
              "seconds": time.perf_counter() - started,
              "target_counts": {key: len(value) for key, value in splits.items()},
              "chromosomes": {key: sorted(value, key=int) for key, value in chroms.items()},
              "configuration": {"n_features": len(FIELDS), "features": list(FIELDS),
                                "feature_source": str(HERE / "prepared/ml_features.tsv"),
                                "feature_scaler": "train-only StandardScaler",
                                "labels_file": str(args.labels_file or HERE / "prepared/candidate_labels.tsv"),
                                "n_outputs": n_outputs,
                                "split": "shared chromosome split",
                                "model_parameters": model.get_params()}}
    temp = result_path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, default=str))
    temp.replace(result_path)
    print(f"DONE {method}/seed={seed}: macro R2={test_macro['r2']:.4f} "
          f"seconds={result['seconds']:.1f}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 456, 1024])
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--labels-file", type=Path)
    parser.add_argument("--output-dir", type=Path,
                        default=HERE / "Results_Fish_Comparators/ml")
    args = parser.parse_args()
    frame = pd.read_csv(HERE / "prepared/ml_features.tsv", sep="\t")
    if frame["gene_id"].duplicated().any() or frame[list(FIELDS)].isna().any().any():
        raise ValueError("Missing or duplicated fish ML features")
    genes = frame["gene_id"].tolist()
    features = frame[list(FIELDS)].to_numpy(dtype=np.float32)
    if not np.isfinite(features).all():
        raise ValueError("Non-finite fish ML features")
    for method in args.methods:
        for seed in args.seeds:
            train_one(method, seed, genes, features, args)


if __name__ == "__main__":
    main()
