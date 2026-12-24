#!/usr/bin/env python3
"""Frozen backbone controls on the fixed alternate-expression target manifests."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


HERE = Path(__file__).resolve().parent
ENCODERS = HERE.parent / "encoder_baselines"
sys.path.insert(0, str(ENCODERS))
from train_backbone_comparison import build_task, load_windows, summarize, train_run  # noqa: E402

TASKS = {
    "human_hpa": ("human", HERE / "human_hpa_trial/results_enformer_original_minibatch"),
    "mouse_ebi": ("mouse", HERE / "mouse_alt_expression/results_enformer"),
}
MODELS = ("reference", "dnabert2", "gena", "hyenadna")
MODES = ("sequence_only", "hgnt", "graph_no_edges", "randomized_graph")


def apply_manifest(task, task_name, species, seed):
    manifest_path = TASKS[task_name][1] / f"target_manifest_seed_{seed}.csv"
    manifest = pd.read_csv(manifest_path, dtype={"gene_id": str, "chromosome": str, "split": str})
    count = task["audit"]["target_count"]
    if manifest.gene_id.duplicated().any() or len(manifest) > count:
        raise ValueError(f"Invalid target manifest: {manifest_path}")
    original_ids = task["genes"][:count]
    id_to_index = {gene: i for i, gene in enumerate(original_ids)}
    if len(id_to_index) != count or set(manifest.gene_id) - set(id_to_index):
        raise ValueError(f"Manifest genes differ from graph task: {manifest_path}")
    labels = torch.zeros(len(task["genes"]), dtype=torch.float32)
    target_indices = torch.tensor([id_to_index[gene] for gene in manifest.gene_id], dtype=torch.long)
    values = manifest.label.to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite alternate expression label")
    labels[target_indices] = torch.from_numpy(values)
    new_indices = {}
    for phase in ("train", "val", "test"):
        selected = target_indices[manifest.split.eq(phase).to_numpy()]
        original = task["indices"][phase]
        if set(selected.tolist()) != set(original.tolist()) & set(target_indices.tolist()):
            raise ValueError(f"Chromosome split mismatch: {task_name}/{seed}/{phase}")
        new_indices[phase] = selected
    task["labels_raw"] = labels
    task["indices"] = new_indices
    task["audit"] = {**task["audit"], "alternate_task": task_name,
                     "label_manifest": str(manifest_path), "matched_targets": len(manifest)}
    return len(manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=tuple(TASKS))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 456, 1024])
    parser.add_argument("--epochs", type=int, default=300)
    args = parser.parse_args()
    if set(args.seeds) - {42, 456, 1024}:
        parser.error("Only established chromosome seeds are supported")
    torch.set_num_threads(4)
    species = TASKS[args.task][0]
    output = HERE / ("human_hpa_trial" if species == "human" else "mouse_alt_expression") / "results_backbones"
    output.mkdir(parents=True, exist_ok=True)
    run_args = argparse.Namespace(output_dir=output,
                                  device="cuda" if torch.cuda.is_available() else "cpu",
                                  epochs=args.epochs, learning_rate=1e-4, weight_decay=1e-3,
                                  dropout=0.3, patience=15, lr_patience=5, min_lr=1e-6,
                                  feature_normalization="train_zscore",
                                  plant_expression_source="external")
    (output / "run_config.json").write_text(json.dumps({
        "task": args.task, "species": species, "models": args.models,
        "modes": args.modes, "seeds": args.seeds,
        "training": vars(run_args) | {"output_dir": str(output)},
        "note": "Frozen features; fixed chromosome manifest; graph context nodes retained",
    }, indent=2) + "\n")
    for seed in args.seeds:
        task = build_task(species, seed, output / "splits" / f"seed_{seed}")
        n = apply_manifest(task, args.task, species, seed)
        print(f"{args.task}/seed_{seed}: {n} matched targets, {len(task['genes'])} graph nodes", flush=True)
        for model in args.models:
            cache = load_windows(model, species, task["genes"], task["reference"],
                                 ENCODERS / "features_masked_unk_v2")
            for mode in args.modes:
                result = train_run(run_args, model, species, "expression", seed, mode,
                                   task, cache, experiment_config={"alternate_task": args.task,
                                                                    "label_manifest": task["audit"]["label_manifest"]})
                print(f"{model}/{mode}/seed_{seed}: R2={result['metrics']['r2']:.4f}", flush=True)
                summarize(output)


if __name__ == "__main__":
    main()
