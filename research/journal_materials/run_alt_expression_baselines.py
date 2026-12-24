#!/usr/bin/env python3
"""Re-run ML and sequence baselines on HPA-human and EBI-mouse labels."""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
HM = HERE.parent / "new_human_mouse"
TASKS = {
    "human_hpa": ("human", HERE / "human_hpa_trial/results_enformer_original_minibatch"),
    "mouse_ebi": ("mouse", HERE / "mouse_alt_expression/results_enformer"),
}
sys.path.insert(0, str(HM))
import train_updated_ml as ml  # noqa: E402
import train_updated_sequence_models as seq  # noqa: E402


def manifest_split(task, species, seed):
    expected, folder = TASKS[task]
    if species != expected:
        raise ValueError(f"Species mismatch: {task}/{species}")
    path = folder / f"target_manifest_seed_{seed}.csv"
    data = pd.read_csv(path, dtype={"gene_id": str, "chromosome": str, "split": str})
    original = seq.load_split_original(species, seed)[0]
    reference = original[["gene_id", "chromosome", "split"]].set_index("gene_id")
    observed = data[["gene_id", "chromosome", "split"]].set_index("gene_id")
    if not observed.equals(reference.loc[observed.index]):
        raise ValueError(f"Chromosome split mismatch: {task}/{seed}")
    phases = {phase: np.flatnonzero(data["split"].to_numpy() == phase)
              for phase in ("train", "val", "test")}
    labels = data["label"].to_numpy(dtype=np.float32)
    if not np.isfinite(labels).all():
        raise ValueError("Nonfinite label")
    mean = float(labels[phases["train"]].mean())
    std = float(labels[phases["train"]].std())
    return data, phases, labels, (labels - mean) / std, mean, std, path


def summarize(rows, output):
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "performance_by_seed.csv", index=False)
    summary = frame.groupby(["task", "species", "model"]).agg(
        n_seeds=("seed", "count"),
        **{f"{metric}_{stat}": (metric, stat)
           for metric in ("r2", "pearson", "spearman") for stat in ("mean", "std")},
    ).reset_index()
    summary.to_csv(output / "performance_mean_std.csv", index=False)


def run_ml(task, species, seeds, models, output):
    source = ml.INPUT / f"{species}_ml_features.csv"
    features = pd.read_csv(source, dtype={"gene_id": str, "Chromosome": str})
    if features.gene_id.duplicated().any():
        raise ValueError(f"Duplicate ML feature IDs: {source}")
    columns = [name for name in features if name not in ("gene_id", "Chromosome", "Strand")]
    rows = []
    for seed in seeds:
        manifest, phases, labels, _, _, _, manifest_path = manifest_split(task, species, seed)
        data = manifest.merge(features, on="gene_id", how="left", validate="one_to_one")
        x = data[columns].to_numpy(dtype=np.float32)
        if len(data) != len(manifest) or not np.isfinite(x).all():
            raise ValueError(f"Incomplete ML features: {task}/{seed}")
        for name in models:
            path = output / name / f"seed_{seed}"
            path.mkdir(parents=True, exist_ok=True)
            result_path = path / "result.json"
            if result_path.exists():
                result = json.loads(result_path.read_text())
            else:
                scaler = StandardScaler()
                model = ml.make_model(name, seed)
                model.fit(scaler.fit_transform(x[phases["train"]]), labels[phases["train"]])
                scores = {}
                for phase in ("val", "test"):
                    idx = phases[phase]
                    pred = model.predict(scaler.transform(x[idx]))
                    scores[phase] = ml.measures(labels[idx], pred)
                    pd.DataFrame({"gene_id": data.iloc[idx].gene_id.to_numpy(),
                                  "label": labels[idx], "prediction": pred}).to_csv(
                                      path / f"{phase}_predictions.csv", index=False)
                joblib.dump({"model": model, "scaler": scaler, "feature_columns": columns},
                            path / "model.joblib", compress=3)
                result = {"task": task, "species": species, "model": name, "seed": seed,
                          "metrics": scores["test"], "val_metrics": scores["val"],
                          "target_manifest": str(manifest_path), "feature_source": str(source),
                          "feature_columns": columns, "scaler_fit": "train chromosome targets only"}
                result_path.write_text(json.dumps(result, indent=2) + "\n")
            rows.append({"task": task, "species": species, "model": name,
                         "seed": seed, **result["metrics"]})
            print(f"{task}/{name}/seed_{seed}: R2={result['metrics']['r2']:.4f}", flush=True)
            summarize(rows, output)


def run_deep(task, species, seeds, models, output):
    seq.load_split = lambda sp, seed: manifest_split(task, sp, seed)
    manifest = manifest_split(task, species, seeds[0])[0]
    args = argparse.Namespace(output_dir=output, epochs=100, batch_size=256,
                              learning_rate=1e-4, weight_decay=1e-4,
                              patience=15, channels_num=720, cpu=False)
    rows = []
    for name in models:
        matrix, _ = seq.load_sequences(species, manifest.gene_id.tolist(), name)
        for seed in seeds:
            result = seq.train_one(species, seed, name, args, matrix)
            result["task"] = task
            path = output / species / name / f"seed_{seed}/result.json"
            path.write_text(json.dumps(result, indent=2) + "\n")
            rows.append({"task": task, "species": species, "model": name,
                         "seed": seed, **result["metrics"]})
            summarize(rows, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple(TASKS), required=True)
    parser.add_argument("--stage", choices=("ml", "deep"), required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 456, 1024])
    parser.add_argument("--models", nargs="+", default=None)
    args = parser.parse_args()
    if set(args.seeds) - {42, 456, 1024}:
        parser.error("Only established chromosome seeds are supported")
    species = TASKS[args.task][0]
    output = HERE / ("human_hpa_trial" if args.task == "human_hpa" else "mouse_alt_expression") / f"results_{args.stage}_baselines"
    output.mkdir(parents=True, exist_ok=True)
    seq.load_split_original = seq.load_split
    if args.stage == "ml":
        models = args.models or list(ml.MODELS)
        if set(models) - set(ml.MODELS):
            parser.error("Unknown ML model")
        run_ml(args.task, species, args.seeds, models, output)
    else:
        models = args.models or ["deepcre", "basenji2", "deepcba"]
        if set(models) - {"deepcre", "basenji2", "deepcba"}:
            parser.error("Unknown sequence model")
        run_deep(args.task, species, args.seeds, models, output)


if __name__ == "__main__":
    main()
