#!/usr/bin/env python3
"""DeepCRE and Basenji2 on complete protein-coding human/mouse chromosome splits."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import r2_score
from torch import nn
from torch.utils.data import DataLoader

from train_DeepCBA import DeepCBAExactReproduction
from train_DeepCRE_PlantCRE import Conv1DRegression, PlantCREBasenji2
from train_HGNT_new_graphs import HERE


BASELINE = HERE / "Results_NT_Frozen_MLP_ProteinCoding_ThreeSeed_ChrSplit"
HUMAN_CACHE = HERE / "UpdatedBaselines" / "inputs" / "human_3kb_targets.pt"
MOUSE_CACHE = HERE / "precomputed_sequences" / "mouse_sequences.pt"
CBA_CACHE = HERE / "UpdatedBaselines" / "inputs"
OUTPUT = HERE / "UpdatedBaselines" / "results" / "sequence_models"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_sequences(species, gene_ids, model_name):
    path = CBA_CACHE / f"{species}_deepcba_pairs.pt" if model_name == "deepcba" else (HUMAN_CACHE if species == "human" else MOUSE_CACHE)
    data = torch.load(path, map_location="cpu", weights_only=False)
    raw_ids = [str(gene).split(".")[0] for gene in data["target_genes"]]
    index = {gene: i for i, gene in enumerate(raw_ids)}
    if len(index) != len(raw_ids) or set(gene_ids) - set(index):
        raise ValueError(f"{species}: 3kb cache has missing or duplicate gene IDs")
    matrix = data["sequences"][[index[gene] for gene in gene_ids]].contiguous()
    expected_length = 6000 if model_name == "deepcba" else 3000
    if matrix.shape != (len(gene_ids), 4, expected_length):
        raise ValueError(f"Unexpected {model_name} cache shape: {matrix.shape}")
    return matrix, path


def load_split(species, seed):
    path = BASELINE / species / "sequence_only" / f"seed_{seed}" / "target_manifest.csv"
    manifest = pd.read_csv(path, dtype={"gene_id": str, "chromosome": str, "split": str})
    reference = HERE / "Results_HGNT_TwoGraph_FullGraph_ThreeSeed_ChrSplit" / species / "strict_hgnt" / f"seed_{seed}" / f"chromosome_split_seed_{seed}.csv"
    expected = pd.read_csv(reference, dtype=str)[["gene_id", "chromosome", "split"]]
    if manifest["gene_id"].duplicated().any() or not manifest[["gene_id", "chromosome", "split"]].equals(expected):
        raise ValueError(f"{species} seed={seed}: target/split mismatch")
    phases = {phase: np.flatnonzero(manifest["split"].to_numpy() == phase) for phase in ("train", "val", "test")}
    if any(len(index) < 2 for index in phases.values()):
        raise ValueError("Empty chromosome split")
    labels = manifest["label"].to_numpy(dtype=np.float32)
    mean, std = float(labels[phases["train"]].mean()), float(labels[phases["train"]].std())
    if not np.isfinite(std) or std <= 0:
        raise ValueError("Invalid training label standard deviation")
    return manifest, phases, labels, (labels - mean) / std, mean, std, path


def score(truth, prediction):
    return {
        "r2": float(r2_score(truth, prediction)),
        "pearson": float(pearsonr(truth, prediction).statistic),
        "spearman": float(spearmanr(truth, prediction).statistic),
        "n": int(len(truth)),
    }


def evaluate(model, sequences, normalized, indices, batch_size, device):
    model.eval()
    predictions = []
    loss_sum = 0.0
    loss_function = nn.MSELoss(reduction="sum")
    with torch.inference_mode():
        for batch_index in DataLoader(indices, batch_size=batch_size * 2, shuffle=False):
            batch = batch_index.numpy()
            x = sequences[batch].to(device=device, dtype=torch.float32)
            y = torch.as_tensor(normalized[batch], device=device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                predicted = model(x).view(-1)
            loss_sum += float(loss_function(predicted.float(), y.float()))
            predictions.append(predicted.float().cpu())
    return loss_sum / len(indices), torch.cat(predictions).numpy()


def train_one(species, seed, model_name, args, sequences):
    set_seed(seed)
    manifest, phases, raw, normalized, mean, std, manifest_path = load_split(species, seed)
    if sequences.shape[0] != len(manifest):
        raise ValueError("Sequence/target count mismatch")
    output = args.output_dir / species / model_name / f"seed_{seed}"
    output.mkdir(parents=True, exist_ok=True)
    result_path = output / "result.json"
    if result_path.exists():
        result = json.loads(result_path.read_text())
        if result["seed"] != seed or result["model"] != model_name:
            raise ValueError(f"Stale result: {result_path}")
        print(f"Reusing {result_path}", flush=True)
        return result
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if model_name == "deepcre":
        model = Conv1DRegression(4, 3000)
    elif model_name == "basenji2":
        model = PlantCREBasenji2(4, 3000, channels_num=args.channels_num)
    else:
        model = DeepCBAExactReproduction()
    model = model.to(device)
    weight_decay = 1e-3 if model_name == "deepcba" else args.weight_decay
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=weight_decay, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    criterion = nn.MSELoss()
    train_loader = DataLoader(phases["train"], batch_size=args.batch_size, shuffle=True, drop_last=False)
    best_loss, best_epoch, stale = float("inf"), -1, 0
    history = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    print(f"Training {species}/{model_name}/seed={seed}: train={len(phases['train'])}, val={len(phases['val'])}, test={len(phases['test'])}", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_sum = 0.0
        epoch_started = time.perf_counter()
        for batch_index in train_loader:
            batch = batch_index.numpy()
            x = sequences[batch].to(device=device, dtype=torch.float32)
            y = torch.as_tensor(normalized[batch], device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                prediction = model(x).view(-1)
                loss = criterion(prediction.float(), y.float())
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite training loss: {species}/{model_name}/seed={seed}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            train_sum += float(loss) * len(batch)
        val_loss, _ = evaluate(model, sequences, normalized, phases["val"], args.batch_size, device)
        scheduler.step(val_loss)
        record = {"epoch": epoch, "train_loss": train_sum / len(phases["train"]), "val_loss": val_loss,
                  "learning_rate": optimizer.param_groups[0]["lr"], "seconds": time.perf_counter() - epoch_started}
        history.append(record)
        print(f"{species}/{model_name}/seed={seed} epoch={epoch}: train={record['train_loss']:.5f} val={val_loss:.5f} time={record['seconds']:.1f}s", flush=True)
        if val_loss < best_loss:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            torch.save({"state_dict": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
                        "model": model_name, "seed": seed, "best_epoch": epoch}, output / "best.pt")
        else:
            stale += 1
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        if stale >= args.patience:
            break
    saved = torch.load(output / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(saved["state_dict"])
    _, predicted_norm = evaluate(model, sequences, normalized, phases["test"], args.batch_size, device)
    predictions = predicted_norm * std + mean
    truth = raw[phases["test"]]
    pd.DataFrame({"gene_id": manifest.loc[phases["test"], "gene_id"].to_numpy(),
                  "chromosome": manifest.loc[phases["test"], "chromosome"].to_numpy(),
                  "label": truth, "prediction": predictions}).to_csv(output / "test_predictions.csv", index=False)
    result = {
        "species": species, "seed": seed, "model": model_name, "metrics": score(truth, predictions),
        "best_epoch": best_epoch, "epochs_ran": len(history), "best_val_loss": best_loss,
        "target_count": len(manifest), "split_counts": {phase: len(index) for phase, index in phases.items()},
        "manifest": str(manifest_path), "label_train_mean": mean, "label_train_std": std,
        "sequence_source": str(CBA_CACHE / f"{species}_deepcba_pairs.pt" if model_name == "deepcba" else (HUMAN_CACHE if species == "human" else MOUSE_CACHE)),
        "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "training": {"epochs": args.epochs, "batch_size": args.batch_size,
                     "learning_rate": args.learning_rate, "weight_decay": weight_decay,
                     "patience": args.patience, "channels_num": args.channels_num if model_name == "basenji2" else None,
                     "data_augmentation": False, "loss": "MSE on train-standardized labels"},
        "total_seconds": time.perf_counter() - started,
        "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else None,
    }
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Completed {species}/{model_name}/seed={seed}: test_R2={result['metrics']['r2']:.4f}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", choices=("human", "mouse", "all"), default="all")
    parser.add_argument("--models", nargs="+", choices=("deepcre", "basenji2", "deepcba"), default=["deepcre", "basenji2"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 456, 1024])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--channels_num", type=int, default=720)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--output_dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    species_list = ("human", "mouse") if args.species == "all" else (args.species,)
    rows = []
    for species in species_list:
        manifest, _, _, _, _, _, _ = load_split(species, args.seeds[0])
        for model_name in args.models:
            sequences, _ = load_sequences(species, manifest["gene_id"].tolist(), model_name)
            for seed in args.seeds:
                result = train_one(species, seed, model_name, args, sequences)
                rows.append({"species": species, "model": model_name, "seed": seed, **result["metrics"]})
                args.output_dir.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(rows).to_csv(args.output_dir / "performance_by_seed.csv", index=False)
    summary = pd.DataFrame(rows).groupby(["species", "model"], sort=False).agg(
        seeds_completed=("seed", "count"),
        r2_mean=("r2", "mean"), r2_sd=("r2", "std"),
        pearson_mean=("pearson", "mean"), pearson_sd=("pearson", "std"),
        spearman_mean=("spearman", "mean"), spearman_sd=("spearman", "std"),
    ).reset_index()
    summary.to_csv(args.output_dir / "performance_mean_std.csv", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
