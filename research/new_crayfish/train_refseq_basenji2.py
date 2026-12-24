#!/usr/bin/env python3
"""Train the existing Basenji2-3K architecture on harmonized RefSeq targets."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from train_DeepCRE_PlantCRE import PlantCREBasenji2
from train_refseq_protein_coding_baselines import (
    HERE, SequenceRows, chromosome_split, load_sequence_dataset, load_targets,
    run_epoch, scores,
)


def run(args, targets, sequences, labels, rows, seed):
    result_dir = args.output_dir / "basenji2" / f"seed_{seed}"
    result_path = result_dir / "result.json"
    if result_path.exists():
        print(f"Verified completed basenji2/seed_{seed}", flush=True)
        return json.loads(result_path.read_text())
    split, chromosomes = chromosome_split(targets, seed)
    base_split = HERE / "Results_RefSeq_ProteinCoding_Harmonized" / f"split_seed_{seed}.csv"
    if base_split.exists():
        previous = pd.read_csv(base_split, dtype={"gene_id": str})
        assigned = ["" for _ in range(len(targets))]
        for phase, indices in split.items():
            for index in indices:
                assigned[index] = phase
        if previous.gene_id.tolist() != targets.gene_id.tolist() or previous.split.tolist() != assigned:
            raise ValueError(f"Basenji2 split disagrees with previous baselines: {base_split}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    model = PlantCREBasenji2(channels_num=args.channels_num).to(device)
    loaders = {}
    for phase in ("train", "val", "test"):
        dataset = SequenceRows(sequences, labels, rows[split[phase]], augment=phase == "train")
        loaders[phase] = DataLoader(
            dataset, batch_size=args.batch_size if phase == "train" else args.batch_size * 2,
            shuffle=phase == "train", num_workers=0, pin_memory=device.type == "cuda",
            drop_last=phase == "train", generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=5, min_lr=1e-6)
    best_loss, best_epoch, stale, best_state = float("inf"), 0, 0, None
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        train_loss, _, _ = run_epoch(model, loaders["train"], device, optimizer)
        val_loss, _, _ = run_epoch(model, loaders["val"], device)
        scheduler.step(val_loss)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "learning_rate": optimizer.param_groups[0]["lr"]})
        if val_loss < best_loss:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        print(f"basenji2/seed_{seed} epoch={epoch} train={train_loss:.5f} val={val_loss:.5f} "
              f"best={best_epoch}", flush=True)
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    _, prediction, truth = run_epoch(model, loaders["test"], device)
    metrics = scores(truth, prediction)
    result_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(result_dir / "history.csv", index=False)
    pd.DataFrame({"gene_id": targets.iloc[split["test"]].gene_id.to_numpy(),
                  "label": truth, "prediction": prediction}).to_csv(
                      result_dir / "test_predictions.csv", index=False)
    result = {"method": "basenji2", "seed": seed, "metrics": metrics,
              "best_epoch": best_epoch, "epochs_ran": len(history),
              "batch_size": args.batch_size, "channels_num": args.channels_num,
              "learning_rate": args.learning_rate, "weight_decay": args.weight_decay,
              "patience": args.patience,
              "train_size": len(split["train"]), "val_size": len(split["val"]),
              "test_size": len(split["test"]), "chromosomes": chromosomes,
              "seconds": time.perf_counter()-started,
              "parameters": sum(parameter.numel() for parameter in model.parameters()),
              "label": "mean(log2(TPM+1))", "sequence": "RefSeq 3kb TSS+TTS",
              "augmentation": "random reverse complement, probability 0.5"}
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"basenji2/seed_{seed}: {metrics}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 456, 1024])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--channels_num", type=int, default=720)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output_dir", type=Path,
                        default=HERE / "Results_RefSeq_ProteinCoding_Basenji2")
    args = parser.parse_args()
    torch.set_num_threads(4)
    targets = load_targets()
    sequences, labels, rows = load_sequence_dataset(targets)
    results = [run(args, targets, sequences, labels, rows, seed) for seed in args.seeds]
    frame = pd.DataFrame([{"seed": result["seed"], **result["metrics"]} for result in results])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_dir / "performance_by_seed.csv", index=False)
    frame[["r2", "pearson", "spearman"]].agg(["mean", "std"]).to_csv(
        args.output_dir / "performance_mean_std.csv")


if __name__ == "__main__":
    main()
