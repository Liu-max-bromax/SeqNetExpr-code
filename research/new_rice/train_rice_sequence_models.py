"""Train DeepCRE, PlantCRE/Basenji2, and DeepCBA on audited rice splits."""

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from train_rice_hgnt import (HERE, evaluate_regression, load_target_data,
                             save_predictions, set_seed)

sys.path.insert(0, str(HERE.parent / "new_plant"))
from train_DeepCRE import Conv1DRegression  # noqa: E402
from train_PlantCRE import PlantCREBasenji2  # noqa: E402
from train_DeepCBA import DeepCBAExactReproduction  # noqa: E402


METHODS = ("deepcre", "plantcre_basenji2", "deepcba")
PARAMETERS = {
    "deepcre": {"epochs": 100, "patience": 15, "batch_size": 256,
                "learning_rate": 1e-4, "weight_decay": 1e-3},
    "plantcre_basenji2": {"epochs": 50, "patience": 3, "batch_size": 256,
                           "learning_rate": 1e-3, "weight_decay": 1e-4},
    "deepcba": {"epochs": 100, "patience": 15, "batch_size": 32,
                "learning_rate": 1e-4, "weight_decay": 1e-3},
}


class SequenceDataset(Dataset):
    def __init__(self, sequences, labels, indices, partners=None):
        self.sequences = sequences
        self.labels = labels
        self.indices = indices.tolist()
        self.partners = partners

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        i = self.indices[position]
        target = self.sequences[i]
        if self.partners is not None:
            target = torch.cat((target, self.sequences[int(self.partners[i])]), dim=-1)
        return target.float(), self.labels[i], i


def ppi_partners(genes):
    index = {gene: i for i, gene in enumerate(genes)}
    partner = torch.arange(len(genes), dtype=torch.long)
    path = HERE / "prepared/string700_gene_edges.tsv"
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames != ["gene_a", "gene_b"]:
            raise ValueError("Unexpected PPI edge schema")
        for row in reader:
            a, b = index[row["gene_a"]], index[row["gene_b"]]
            if a != b:
                if partner[a] == a:
                    partner[a] = b
                if partner[b] == b:
                    partner[b] = a
    return partner


def make_model(method):
    if method == "deepcre":
        return Conv1DRegression(input_channels=4, seq_length=3000)
    if method == "plantcre_basenji2":
        return PlantCREBasenji2(input_channels=4, seq_length=3000,
                                channels_num=720)
    if method == "deepcba":
        return DeepCBAExactReproduction()
    raise ValueError(method)


def data_loader(sequences, labels, indices, partners, batch_size, train, seed, workers):
    dataset = SequenceDataset(sequences, labels, indices, partners)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=train,
                      drop_last=train, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), generator=generator,
                      persistent_workers=workers > 0)


def evaluate(model, loader, device, return_values=False):
    model.eval()
    squared, count = 0.0, 0
    predictions, truths, indices = [], [], []
    with torch.no_grad():
        for x, y, idx in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=device.type == "cuda"):
                pred = model(x).reshape(-1).float()
            squared += float(((pred - y) ** 2).sum())
            count += len(y)
            if return_values:
                predictions.extend(pred.cpu().tolist())
                truths.extend(y.cpu().tolist())
                indices.extend(idx.tolist())
    if not count:
        raise ValueError("Empty validation/test loader")
    return squared / count, predictions, truths, indices


def train_one(method, tissue, seed, genes, sequences, partners, args):
    output = args.output_dir / method / tissue / f"seed_{seed}"
    result_file = output / "result.json"
    if result_file.exists() and not args.overwrite:
        print(f"Skip completed: {result_file}", flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    labels, splits, chroms = load_target_data(tissue, seed,
                                              {gene: i for i, gene in enumerate(genes)})
    config = dict(PARAMETERS[method])
    if args.epochs is not None:
        config["epochs"] = args.epochs
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    use_partners = partners if method == "deepcba" else None
    loaders = {name: data_loader(sequences, labels, indices, use_partners,
                                 config["batch_size"], name == "train", seed,
                                 args.workers)
               for name, indices in splits.items()}
    device = torch.device(args.device)
    model = make_model(method).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    if method == "plantcre_basenji2":
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[3], gamma=0.01)
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=0.5, patience=5, min_lr=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_val, best_epoch, stale, best_state = float("inf"), 0, 0, None
    history = []
    started = time.perf_counter()
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        total, count = 0.0, 0
        for x, y, _ in loaders["train"]:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=device.type == "cuda"):
                prediction = model(x).reshape(-1)
                loss = nn.functional.mse_loss(prediction.float(), y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.detach()) * len(y)
            count += len(y)
        val, _, _, _ = evaluate(model, loaders["val"], device)
        if method == "plantcre_basenji2":
            scheduler.step()
        else:
            scheduler.step(val)
        history.append({"epoch": epoch, "train_mse": total / count,
                        "val_mse": val, "lr": optimizer.param_groups[0]["lr"]})
        if val < best_val:
            best_val, best_epoch, stale = val, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0:
            print(f"{method}/{tissue}/seed={seed} epoch={epoch} "
                  f"train={total/count:.5f} val={val:.5f}", flush=True)
        if stale >= config["patience"]:
            break
    model.load_state_dict(best_state)
    _, prediction, truth, indices = evaluate(model, loaders["test"], device, True)
    metrics = evaluate_regression(np.asarray(truth), np.asarray(prediction))
    save_predictions(output / "test_predictions.csv", genes, indices, truth, prediction)
    with (output / "history.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=history[0])
        writer.writeheader()
        writer.writerows(history)
    result = {"model": method, "tissue": tissue, "seed": seed,
              "metrics": metrics, "best_epoch": best_epoch,
              "epochs_ran": len(history), "best_val_mse": best_val,
              "seconds": time.perf_counter() - started,
              "n_parameters": sum(p.numel() for p in model.parameters()),
              "sequence_source": str(HERE / "prepared/rice_3kb_atgc_onehot.pt"),
              "n_ppi_partners": int((partners != torch.arange(len(genes))).sum())
              if method == "deepcba" else None,
              "target_counts": {name: len(index) for name, index in splits.items()},
              "chromosomes": {name: sorted(value, key=int) for name, value in chroms.items()},
              "configuration": {**config, "no_augmentation": True,
                                "loss": "MSE on log2(mean TPM + 1)",
                                "split": "shared chromosome split",
                                "mixed_precision": device.type == "cuda"}}
    torch.save(best_state, output / "best_model.pt")
    temp = result_file.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2))
    temp.replace(result_file)
    print(f"DONE {method}/{tissue}/seed={seed}: R2={metrics['r2']:.4f} "
          f"PCC={metrics['pearson_corr']:.4f} "
          f"SCC={metrics['spearman_corr']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--tissues", nargs="+", choices=("leaf", "root"),
                        default=["leaf", "root"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 456, 1024])
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", type=Path,
                        default=HERE / "Results_Rice_Comparators/sequence")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    cache = torch.load(HERE / "prepared/rice_3kb_atgc_onehot.pt",
                       map_location="cpu", weights_only=False)
    genes, sequences = cache["gene_ids"], cache["sequences"]
    if cache["channel_order"] != "ATGC" or sequences.shape != (len(genes), 4, 3000):
        raise ValueError("Invalid rice 3kb one-hot cache")
    partners = ppi_partners(genes)
    print(f"DeepCBA partner coverage: {(partners != torch.arange(len(genes))).sum().item()}"
          f"/{len(genes)}", flush=True)
    for method in args.methods:
        for tissue in args.tissues:
            for seed in args.seeds:
                train_one(method, tissue, seed, genes, sequences, partners, args)


if __name__ == "__main__":
    main()
