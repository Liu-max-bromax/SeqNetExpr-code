"""Matched no-graph frozen-encoder controls for rice leaf and root."""

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from train_rice_hgnt import (HERE, evaluate_regression, load_inputs,
                             load_target_data, save_predictions, set_seed)

sys.path.insert(0, str(HERE.parent / "encoder_baselines"))
from train_backbone_comparison import BackboneRegressor, load_windows  # noqa: E402


FEATURES = HERE / "prepared/backbone_windows"
MODELS = ("reference", "dnabert2", "gena", "hyenadna", "plantcad2")


def train_one(model_name, tissue, seed, genes, reference, cache, args):
    output = args.output_dir / model_name / tissue / f"seed_{seed}"
    result_file = output / "result.json"
    if result_file.exists() and not args.overwrite:
        print(f"Skip completed: {result_file}", flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    labels_cpu, splits_cpu, chroms = load_target_data(
        tissue, seed, {gene: i for i, gene in enumerate(genes)})
    train_values = labels_cpu[splits_cpu["train"]]
    mean, std = train_values.mean().item(), train_values.std(unbiased=False).item()
    if not np.isfinite(std) or std <= 0:
        raise ValueError("Invalid train-label standard deviation")
    device = torch.device(args.device)
    windows = {key: value.to(device) if isinstance(value, torch.Tensor) else value
               for key, value in cache.items() if key != "source"}
    windows["n_genes"] = len(genes)
    splits = {key: value.to(device) for key, value in splits_cpu.items()}
    train_nodes = torch.zeros(len(genes), dtype=torch.bool, device=device)
    train_nodes[splits["train"]] = True
    train_windows = windows["x"][train_nodes[windows["gene_index"]]]
    feature_mean = train_windows.mean(0)
    feature_std = train_windows.std(0, unbiased=False).clamp_min(1e-4)
    if not torch.isfinite(feature_mean).all() or not torch.isfinite(feature_std).all():
        raise ValueError("Invalid frozen window features")
    windows["x"] = (windows["x"] - feature_mean) / feature_std
    labels = ((labels_cpu - mean) / std).to(device)
    model = BackboneRegressor(windows["x"].shape[1], "sequence_only",
                              args.dropout, seed).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=args.lr_patience,
        min_lr=args.min_lr)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_val, best_epoch, stale, best_state = float("inf"), 0, 0, None
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            prediction = model(windows, {})
            train_loss = F.mse_loss(prediction[splits["train"]].float(),
                                    labels[splits["train"]])
        scaler.scale(train_loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        model.eval()
        with torch.no_grad(), torch.autocast(device_type=device.type,
                                             dtype=torch.float16,
                                             enabled=device.type == "cuda"):
            val = float(F.mse_loss(model(windows, {})[splits["val"]].float(),
                                   labels[splits["val"]]))
        scheduler.step(val)
        history.append({"epoch": epoch, "train_mse": float(train_loss.detach()),
                        "val_mse": val, "lr": optimizer.param_groups[0]["lr"]})
        if val < best_val:
            best_val, best_epoch, stale = val, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if epoch == 1 or epoch % 25 == 0:
            print(f"{model_name}/{tissue}/seed={seed} epoch={epoch} "
                  f"train={float(train_loss):.5f} val={val:.5f}", flush=True)
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad(), torch.autocast(device_type=device.type,
                                         dtype=torch.float16,
                                         enabled=device.type == "cuda"):
        prediction = model(windows, {})[splits["test"]].float().cpu().numpy()
    prediction = prediction * std + mean
    truth = labels_cpu[splits_cpu["test"]].numpy()
    metrics = evaluate_regression(truth, prediction)
    save_predictions(output / "test_predictions.csv", genes,
                     splits_cpu["test"].tolist(), truth, prediction)
    with (output / "history.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=history[0])
        writer.writeheader()
        writer.writerows(history)
    result = {"model": model_name, "mode": "sequence_only", "tissue": tissue,
              "seed": seed, "metrics": metrics, "best_epoch": best_epoch,
              "epochs_ran": len(history), "best_val_mse": best_val,
              "seconds": time.perf_counter() - started,
              "n_parameters": sum(p.numel() for p in model.parameters()),
              "feature_source": cache["source"], "feature_dim": windows["x"].shape[1],
              "n_windows": windows["x"].shape[0],
              "target_counts": {key: len(value) for key, value in splits.items()},
              "chromosomes": {key: sorted(value, key=int) for key, value in chroms.items()},
              "configuration": {"encoder_frozen": True,
                                "head": "region-aware window attention + 512-256-128-1 MLP",
                                "graph": "none", "feature_normalization": "train-window zscore",
                                "label_normalization": "train-target zscore",
                                "loss": "MSE", "epochs": args.epochs,
                                "learning_rate": args.learning_rate,
                                "weight_decay": args.weight_decay,
                                "dropout": args.dropout, "patience": args.patience}}
    torch.save(best_state, output / "best_model.pt")
    temp = result_file.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2))
    temp.replace(result_file)
    print(f"DONE {model_name}/{tissue}/seed={seed}: R2={metrics['r2']:.4f} "
          f"PCC={metrics['pearson_corr']:.4f} "
          f"SCC={metrics['spearman_corr']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--tissues", nargs="+", choices=("leaf", "root"),
                        default=["leaf", "root"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 456, 1024])
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr-patience", type=int, default=5)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--features-dir", type=Path, default=FEATURES)
    parser.add_argument("--output-dir", type=Path,
                        default=HERE / "Results_Rice_Backbone_NoGraph")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    genes, reference = load_inputs(HERE / "prepared/embeddings/rice_agro_embeddings.pt")
    for model_name in args.models:
        cache = load_windows(model_name, "rice", genes, reference, args.features_dir)
        for tissue in args.tissues:
            for seed in args.seeds:
                train_one(model_name, tissue, seed, genes, reference, cache, args)


if __name__ == "__main__":
    main()
