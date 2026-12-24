#!/usr/bin/env python3
"""Retrain the original mini-batch Enformer MLP on HPA-only labels."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_hpa_trial import HERE, hpa_labels


HM = HERE.parent.parent / "new_human_mouse"
sys.path.insert(0, str(HM))
sys.modules.pop("train_DeepCBA", None)
import train_updated_enformer as original  # noqa: E402
from train_updated_sequence_models import load_split as original_split  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 456, 1024])
    parser.add_argument("--epochs", type=int, default=300)
    args = parser.parse_args()
    if set(args.seeds) - {42, 456, 1024}:
        parser.error("Only established chromosome seeds are supported")
    label_map = hpa_labels()
    output = HERE / "results_enformer_original_minibatch"
    output.mkdir(exist_ok=True)

    def hpa_split(species, seed):
        if species != "human":
            raise ValueError("HPA trial is human-only")
        manifest, _, _, _, _, _, _ = original_split(species, seed)
        genes = manifest["gene_id"].astype(str).str.split(".").str[0]
        values = genes.map(label_map)
        manifest = manifest.loc[values.notna()].copy().reset_index(drop=True)
        manifest["label"] = values[values.notna()].to_numpy(dtype=np.float32)
        if len(manifest) != 18382:
            raise ValueError("HPA target coverage changed")
        path = output / f"target_manifest_seed_{seed}.csv"
        manifest.to_csv(path, index=False)
        phases = {phase: np.flatnonzero(manifest["split"].to_numpy() == phase)
                  for phase in ("train", "val", "test")}
        labels = manifest["label"].to_numpy(dtype=np.float32)
        mean = float(labels[phases["train"]].mean())
        std = float(labels[phases["train"]].std())
        return manifest, phases, labels, (labels - mean) / std, mean, std, path

    original.load_split = hpa_split
    cache = torch.load(HM / "UpdatedBaselines/enformer_features_cache/human_enformer_features.pt",
                       map_location="cpu", weights_only=False)
    all_ids = [str(g).split(".")[0] for g in cache["gene_ids"]]
    all_features = np.asarray(cache["features"], dtype=np.float32)
    results = []
    config = argparse.Namespace(output_dir=output, epochs=args.epochs, batch_size=256,
                                learning_rate=1e-3, weight_decay=1e-4, patience=15,
                                dropout=0.1, cpu=False)
    for seed in args.seeds:
        manifest, _, _, _, _, _, _ = hpa_split("human", seed)
        kept = set(manifest["gene_id"])
        indices = [i for i, gene in enumerate(all_ids) if gene in kept]
        if len(indices) != len(manifest):
            raise ValueError("Enformer feature/manifest gene mismatch")
        result = original.run("human", seed, config, all_features[indices],
                              [all_ids[i] for i in indices])
        results.append({"seed": seed, **result["metrics"]})
        pd.DataFrame(results).to_csv(output / "performance_by_seed.csv", index=False)
    frame = pd.DataFrame(results)
    summary = {f"{metric}_{stat}": float(getattr(frame[metric], stat)())
               for metric in ("r2", "pearson", "spearman") for stat in ("mean", "std")}
    summary["n_seeds"] = len(frame)
    (output / "performance_mean_std.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
