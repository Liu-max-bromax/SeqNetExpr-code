#!/usr/bin/env python3
"""Retrain the complete human/mouse fusion-depth grid using MSE."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from train_HGNT_fusion_depth_grid import ALL_MODEL_SPECS, FusionDepthRegressor, RELATIONS
from train_HGNT_new_graphs import HERE, load_task, training


SEEDS = (42, 456, 1024)
SPECIES = ("human", "mouse")


def smoke_test():
    torch.manual_seed(13)
    embeddings = torch.randn(6, 32)
    graphs = {
        "ppi": (torch.tensor([[0, 1, 2], [1, 2, 0]]), torch.ones(3)),
        "tf": (torch.tensor([[1, 3, 4], [3, 4, 5]]), torch.ones(3)),
    }
    target = torch.randn(4)
    for model_name in ALL_MODEL_SPECS:
        model = FusionDepthRegressor(32, 32, 0.0, model_name)
        prediction = model(embeddings, graphs)
        assert prediction.shape == (6,) and torch.isfinite(prediction).all(), model_name
        loss = nn.functional.mse_loss(prediction[:4], target)
        loss.backward()
        assert model.seq_proj[0].weight.grad is not None, model_name
        assert all(any(parameter.grad is not None for parameter in model.convs[rel].parameters())
                   for rel in RELATIONS), model_name
    print(f"MSE forward/backward smoke test passed for {len(ALL_MODEL_SPECS)} models", flush=True)


def train_one(data, audit, species, model_name, seed, args):
    training.set_seed(seed)
    device = torch.device(args.device)
    embeddings = data.embeddings.to(device)
    labels = data.labels_normalized.to(device)
    indices = {phase: value.to(device) for phase, value in data.indices.items()}
    graphs = {relation: (edge_index.to(device), edge_weight.to(device))
              for relation, (edge_index, edge_weight) in data.graph_views["train"].items()}
    model = FusionDepthRegressor(
        embeddings.shape[1], args.hidden_dim, args.dropout, model_name
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay,
        betas=(0.9, 0.999),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=args.lr_patience, min_lr=args.min_lr,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    best_val = float("inf")
    best_epoch = 0
    best_state = None
    stale = 0
    history = []
    started = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            predictions = model(embeddings, graphs)
            train_loss = nn.functional.mse_loss(
                predictions[indices["train"]].float(), labels[indices["train"]].float()
            )
        scaler.scale(train_loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        model.eval()
        with torch.no_grad(), torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
        ):
            val_predictions = model(embeddings, graphs)
            val_loss = nn.functional.mse_loss(
                val_predictions[indices["val"]].float(), labels[indices["val"]].float()
            )
        val_value = float(val_loss)
        scheduler.step(val_value)
        history.append({
            "epoch": epoch, "train_mse": float(train_loss.detach()),
            "val_mse": val_value, "learning_rate": optimizer.param_groups[0]["lr"],
        })
        if val_value < best_val:
            best_val = val_value
            best_epoch = epoch
            stale = 0
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
        else:
            stale += 1
        if epoch == 1 or epoch % 25 == 0:
            print(f"{species}/{model_name}/seed={seed} epoch={epoch} "
                  f"train_mse={float(train_loss):.5f} val_mse={val_value:.5f}", flush=True)
        if stale >= args.patience:
            break

    if best_state is None:
        raise RuntimeError("No valid checkpoint was produced")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad(), torch.autocast(
        device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
    ):
        test_predictions = model(embeddings, graphs)[indices["test"]].float().cpu().numpy()
    test_index = data.indices["test"].numpy()
    mean = data.normalization["train_mean"]
    std = data.normalization["train_std"]
    predictions_raw = test_predictions * std + mean
    labels_raw = data.labels_raw[test_index].numpy()
    metrics = training.metrics(labels_raw, predictions_raw)
    backbone, fusion = ALL_MODEL_SPECS[model_name]
    output = args.output_dir / species / model_name / f"seed_{seed}"
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(output / "history.csv", index=False)
    pd.DataFrame({
        "gene_id": [data.gene_ids[index] for index in test_index],
        "label": labels_raw, "prediction": predictions_raw,
    }).to_csv(output / "test_predictions.csv", index=False)
    result = {
        "species": species, "model": model_name, "backbone": backbone, "fusion": fusion,
        "graph_layers": 2 if backbone.endswith("2") else 1, "seed": seed,
        "metrics": metrics, "best_epoch": best_epoch, "epochs_ran": len(history),
        "best_val_mse_normalized": best_val,
        "total_seconds": time.perf_counter() - started,
        "n_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "peak_gpu_allocated_gib": (
            torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else None
        ),
        "data_audit": audit,
        "training": {
            "loss": "MSE on training-set-standardized labels",
            "selection": "validation MSE of the main prediction",
            "epochs": args.epochs, "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay, "dropout": args.dropout,
            "hidden_dim": args.hidden_dim, "patience": args.patience,
            "lr_patience": args.lr_patience, "min_lr": args.min_lr,
            "full_batch": True, "mixed_precision": device.type == "cuda",
            "nt_embeddings": "frozen", "context_mode": "all_graph_neighbors",
            "graph_visibility": "full_graph_same_in_train_val_test",
            "edge_weights": "unit", "coexpression": False,
        },
    }
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    if args.save_checkpoints:
        torch.save({
            "state_dict": best_state, "species": species, "model": model_name,
            "seed": seed, "input_dim": embeddings.shape[1], "hidden_dim": args.hidden_dim,
        }, output / "best.pt")
    print(f"{species}/{model_name}/seed={seed}: "
          f"R2={metrics['r2']:.4f} Pearson={metrics['pearson']:.4f} "
          f"Spearman={metrics['spearman']:.4f}", flush=True)
    return result


def summarize(rows, output_dir):
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "performance_by_seed.csv", index=False)
    metrics = ("r2", "pearson", "spearman")
    summary = frame.groupby(["species", "backbone", "fusion"], sort=False).agg(
        n_seeds=("seed", "count"),
        **{f"{metric}_{stat}": (metric, stat)
           for metric in metrics for stat in ("mean", "std")},
    ).reset_index()
    summary.to_csv(output_dir / "performance_mean_std.csv", index=False)
    return summary


def compare_previous(summary, output_dir):
    previous_path = HERE / "Results_HGNT_Fusion_Depth_Grid" / "full_performance_mean_std.csv"
    previous = pd.read_csv(previous_path)
    columns = ["species", "backbone", "fusion", "r2_mean", "pearson_mean", "spearman_mean"]
    merged = summary.merge(previous[columns], on=columns[:3], suffixes=("_mse200", "_huber100"),
                           validate="one_to_one")
    if len(merged) != len(summary):
        raise ValueError("Previous Huber grid is incomplete for this comparison")
    for metric in ("r2", "pearson", "spearman"):
        merged[f"{metric}_delta"] = (
            merged[f"{metric}_mean_mse200"] - merged[f"{metric}_mean_huber100"]
        )
    merged.to_csv(output_dir / "comparison_to_huber_100epochs.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", nargs="+", choices=SPECIES, default=list(SPECIES))
    parser.add_argument("--models", nargs="+", choices=ALL_MODEL_SPECS,
                        default=list(ALL_MODEL_SPECS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr_patience", type=int, default=5)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output_dir", type=Path,
                        default=HERE / "Results_HGNT_Fusion_Depth_MSE_200Epoch")
    parser.add_argument("--no_checkpoints", dest="save_checkpoints", action="store_false")
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()
    smoke_test()
    if args.smoke_test:
        return
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.models)) != len(args.models):
        parser.error("Seeds and models must be unique")
    torch.set_num_threads(4)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items()}
    config.update({"objective": "MSE", "target_scope": "autosomal protein-coding",
                   "context_mode": "all_graph_neighbors", "graph_visibility": "full_graph",
                   "model_specs": ALL_MODEL_SPECS})
    config_path = args.output_dir / "run_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(f"Configuration differs from existing experiment: {config_path}")
    config_path.write_text(json.dumps(config, indent=2) + "\n")

    rows = []
    for species in args.species:
        for seed in args.seeds:
            data = None
            audit = None
            data_dir = args.output_dir / species / f"seed_{seed}" / "data"
            for model_name in args.models:
                output = args.output_dir / species / model_name / f"seed_{seed}"
                result_path = output / "result.json"
                if result_path.exists():
                    result = json.loads(result_path.read_text())
                    print(f"Reusing {result_path}", flush=True)
                else:
                    if data is None:
                        data, audit = load_task(
                            species, data_dir, context_mode="all_graph_neighbors",
                            split_seed=seed,
                        )
                    result = train_one(data, audit, species, model_name, seed, args)
                rows.append({
                    "species": species, "backbone": result["backbone"],
                    "fusion": result["fusion"], "model": model_name, "seed": seed,
                    **result["metrics"], "best_epoch": result["best_epoch"],
                    "epochs_ran": result["epochs_ran"],
                    "total_seconds": result["total_seconds"],
                    "n_parameters": result["n_parameters"],
                    "peak_gpu_allocated_gib": result["peak_gpu_allocated_gib"],
                })
                summarize(rows, args.output_dir)
    expected = {(species, model, seed)
                for species in args.species for model in args.models for seed in args.seeds}
    observed = {(row["species"], row["model"], row["seed"]) for row in rows}
    if len(rows) != len(expected) or observed != expected:
        raise ValueError("Incomplete or duplicate result coverage")
    summary = summarize(rows, args.output_dir)
    if (set(args.species) == set(SPECIES) and set(args.models) == set(ALL_MODEL_SPECS)
            and set(args.seeds) == set(SEEDS)):
        compare_previous(summary, args.output_dir)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
