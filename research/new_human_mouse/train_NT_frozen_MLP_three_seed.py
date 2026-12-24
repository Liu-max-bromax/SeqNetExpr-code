#!/usr/bin/env python3
"""Frozen NT embedding + MLP baseline matched to the two-graph experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from train_HGNT_new_graphs import HERE, V2, load_task, training


REFERENCE = HERE / "Results_HGNT_TwoGraph_FullGraph_ThreeSeed_ChrSplit"
DEFAULT_OUTPUT = HERE / "Results_NT_Frozen_MLP_ProteinCoding_ThreeSeed_ChrSplit"


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", choices=("human", "mouse", "all"), default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 456, 1024])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr_patience", type=int, default=5)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or not args.seeds:
        parser.error("seeds must be nonempty and distinct")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    args.save_checkpoints = True
    torch.set_num_threads(4)

    config = {
        "species": args.species, "seeds": args.seeds, "epochs": args.epochs,
        "learning_rate": args.learning_rate, "weight_decay": args.weight_decay,
        "dropout": args.dropout, "hidden_dim": args.hidden_dim,
        "patience": args.patience, "lr_patience": args.lr_patience,
        "min_lr": args.min_lr, "device": args.device,
        "model": "sequence_only", "nt": "frozen_precomputed_embeddings",
        "target_scope": "nuclear protein_coding", "split_seed_equals_model_seed": True,
        "reference": str(REFERENCE), "model_implementation": str(V2 / "train_strict_baselines.py"),
        "label_normalization": "training_targets_only", "data_augmentation": False,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_path = args.output_dir / "run_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(f"{config_path}: existing run has different configuration")
    config_path.write_text(json.dumps(config, indent=2) + "\n")

    rows = []
    species_list = ("human", "mouse") if args.species == "all" else (args.species,)
    for species in species_list:
        for seed in args.seeds:
            output = args.output_dir / species / "sequence_only" / f"seed_{seed}"
            result_path = output / f"seed_{seed}.json"
            if result_path.exists():
                result = json.loads(result_path.read_text())
                if result.get("seed") != seed or result.get("split_seed") != seed:
                    raise ValueError(f"{result_path}: completed result does not match its seed")
                print(f"Reusing completed result: {result_path}", flush=True)
            else:
                data, audit = load_task(species, output, context_mode="target_only", split_seed=seed)
                reference_split = REFERENCE / species / "strict_hgnt" / f"seed_{seed}" / f"chromosome_split_seed_{seed}.csv"
                if not reference_split.exists():
                    raise FileNotFoundError(f"Cannot verify matched split: {reference_split}")
                columns = ["gene_id", "chromosome", "split"]
                dtypes = {column: str for column in columns}
                actual = pd.read_csv(output / reference_split.name, dtype=dtypes)[columns]
                expected = pd.read_csv(reference_split, dtype=dtypes)[columns]
                if not actual.equals(expected):
                    raise ValueError(f"Target genes or chromosome splits differ for {species} seed={seed}")
                if args.device.startswith("cuda"):
                    torch.cuda.reset_peak_memory_stats(args.device)
                result = training.train_one(data, "sequence_only", seed, args, output)
                result.update({
                    "data_audit": audit, "split_seed": seed, "target_scope": "nuclear protein_coding",
                    "matched_reference_split": str(reference_split), "nt_frozen": True,
                })
                result["training"]["data_augmentation"] = False
                if args.device.startswith("cuda"):
                    result["peak_gpu_allocated_gib"] = torch.cuda.max_memory_allocated(args.device) / 1024 ** 3
                result_path.write_text(json.dumps(result, indent=2) + "\n")

            row = {
                "species": species, "seed": seed, **result["metrics"],
                "best_epoch": result["best_epoch"], "epochs_ran": result["epochs_ran"],
                "target_genes": result["data_audit"]["target_count"],
                "train_genes": result["data_audit"]["split_counts"]["train"],
                "val_genes": result["data_audit"]["split_counts"]["val"],
                "test_genes": result["data_audit"]["split_counts"]["test"],
                "peak_gpu_allocated_gib": result.get("peak_gpu_allocated_gib"),
            }
            rows.append(row)
            pd.DataFrame(rows).to_csv(args.output_dir / "performance_by_seed.csv", index=False)
            print(
                f"Completed {species} seed={seed}: R2={row['r2']:.4f}, "
                f"Pearson={row['pearson']:.4f}, Spearman={row['spearman']:.4f}",
                flush=True,
            )
    if rows:
        summary = pd.DataFrame(rows).groupby("species", sort=False).agg(
            seeds_completed=("seed", "count"),
            r2_mean=("r2", "mean"), r2_sd=("r2", "std"),
            pearson_mean=("pearson", "mean"), pearson_sd=("pearson", "std"),
            spearman_mean=("spearman", "mean"), spearman_sd=("spearman", "std"),
        ).reset_index()
        summary.to_csv(args.output_dir / "performance_mean_std.csv", index=False)
        print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
