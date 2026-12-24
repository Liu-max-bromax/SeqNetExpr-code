"""Train three matched fish CNN baselines on audited 3 kb DNA."""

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
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from train_multistage import HERE, evaluate_regression, load_data, set_seed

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
        sequence = self.sequences[i]
        if self.partners is not None:
            sequence = torch.cat((sequence, self.sequences[int(self.partners[i])]), dim=-1)
        return sequence.float(), self.labels[i], i


def ppi_partners(genes):
    index = {gene: i for i, gene in enumerate(genes)}
    partner = torch.arange(len(genes), dtype=torch.long)
    with (HERE / "prepared/string700_gene_edges.tsv").open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames != ["gene_a", "gene_b"]:
            raise ValueError("Unexpected fish PPI edge columns")
        for row in reader:
            a, b = index[row["gene_a"]], index[row["gene_b"]]
            if a != b:
                if partner[a] == a:
                    partner[a] = b
                if partner[b] == b:
                    partner[b] = a
    return partner


def make_model(method, n_outputs):
    if method == "deepcre":
        model = Conv1DRegression(input_channels=4, seq_length=3000)
        model.fc[-1] = nn.Linear(64, n_outputs)
    elif method == "plantcre_basenji2":
        model = PlantCREBasenji2(input_channels=4, seq_length=3000,
                                  channels_num=720)
        model.fc[-1] = nn.Linear(model.fc[-1].in_features, n_outputs)
    elif method == "deepcba":
        model = DeepCBAExactReproduction()
        model.dense2 = nn.Linear(64, n_outputs)
    else:
        raise ValueError(method)
    return model


def make_loader(sequences, labels, indices, partners, batch_size, shuffle, seed, workers):
    dataset = SequenceDataset(sequences, labels, indices, partners)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      drop_last=False, num_workers=workers,
                      pin_memory=torch.cuda.is_available(),
                      generator=torch.Generator().manual_seed(seed),
                      persistent_workers=workers > 0)


def evaluate(model, loader, device, n_outputs, collect=False):
    model.eval()
    squared, count = 0.0, 0
    predictions, positions = [], []
    with torch.no_grad():
        for x, y, index in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=device.type == "cuda"):
                pred = model(x).reshape(-1, n_outputs).float()
            squared += float(F.mse_loss(pred, y, reduction="sum"))
            count += len(y)
            if collect:
                predictions.append(pred.cpu())
                positions.extend(index.tolist())
    if not count:
        raise ValueError("Empty validation/test loader")
    return squared / (count * n_outputs), torch.cat(predictions) if collect else None, positions


def train_one(method, seed, genes, sequences, partners, args):
    output = args.output_dir / method / f"seed_{seed}"
    result_path = output / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    set_seed(seed)
    labels_cpu, stage_cols, splits, chroms = load_data(seed, genes, args.labels_file)
    n_outputs = len(stage_cols)
    train_labels = labels_cpu[splits["train"]]
    mean = train_labels.mean(0)
    std = train_labels.std(0, unbiased=False)
    if not torch.isfinite(std).all() or (std <= 0).any():
        raise ValueError("Invalid stage label variance")
    labels = (labels_cpu - mean) / std
    config = dict(PARAMETERS[method])
    if args.epochs is not None:
        config["epochs"] = args.epochs
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    partner_index = partners if method == "deepcba" else None
    loaders = {name: make_loader(sequences, labels, indices, partner_index,
                                 config["batch_size"], name == "train", seed,
                                 args.workers)
               for name, indices in splits.items()}
    device = torch.device(args.device)
    model = make_model(method, n_outputs).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    scheduler = (torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[3], gamma=0.01)
                 if method == "plantcre_basenji2" else
                 torch.optim.lr_scheduler.ReduceLROnPlateau(
                     optimizer, factor=0.5, patience=5, min_lr=1e-6))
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
                pred = model(x).reshape(-1, n_outputs)
                loss = F.mse_loss(pred.float(), y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.detach()) * len(y)
            count += len(y)
        val, _, _ = evaluate(model, loaders["val"], device, n_outputs)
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
            print(f"{method}/seed={seed} epoch={epoch} val={val:.5f}", flush=True)
        if stale >= config["patience"]:
            break
    if best_state is None:
        raise RuntimeError("No finite validation checkpoint")
    model.load_state_dict(best_state)
    _, pred_norm, positions = evaluate(model, loaders["test"], device, n_outputs, True)
    pred = pred_norm * std + mean
    truth = labels_cpu[positions]
    stage_metrics = {col.removeprefix("log2_mean_tpm_plus_1__"):
                     evaluate_regression(truth[:, j].numpy(), pred[:, j].numpy())
                     for j, col in enumerate(stage_cols)}
    keys = ("r2", "pearson_corr", "spearman_corr")
    macro = {key: float(np.mean([row[key] for row in stage_metrics.values()]))
             for key in keys}
    output.mkdir(parents=True, exist_ok=True)
    with (output / "test_predictions.tsv").open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["gene_id"] + [f"true__{s}" for s in stage_metrics] +
                        [f"pred__{s}" for s in stage_metrics])
        for i, position in enumerate(positions):
            writer.writerow([genes[position]] + truth[i].tolist() + pred[i].tolist())
    with (output / "history.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=history[0])
        writer.writeheader()
        writer.writerows(history)
    result = {"method": method, "seed": seed, "macro_metrics": macro,
              "stage_metrics": stage_metrics, "best_epoch": best_epoch,
              "epochs_ran": len(history), "best_val_mse": best_val,
              "seconds": time.perf_counter() - started,
              "n_parameters": sum(p.numel() for p in model.parameters()),
              "n_ppi_partners": int((partners != torch.arange(len(genes))).sum())
              if method == "deepcba" else None,
              "target_counts": {key: len(value) for key, value in splits.items()},
              "chromosomes": {key: sorted(value, key=int) for key, value in chroms.items()},
              "configuration": {**config, "no_augmentation": True,
                                "sequence_source": str(HERE / "prepared/fish_3kb_atgc_onehot.pt"),
                                "loss": f"equal-weight {n_outputs}-output train-standardized MSE",
                                "labels_file": str(args.labels_file or HERE / "prepared/candidate_labels.tsv"),
                                "split": "shared chromosome split"}}
    torch.save(best_state, output / "best_model.pt")
    temp = result_path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2))
    temp.replace(result_path)
    print(f"DONE {method}/seed={seed}: macro R2={macro['r2']:.4f}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 456, 1024])
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--labels-file", type=Path)
    parser.add_argument("--output-dir", type=Path,
                        default=HERE / "Results_Fish_Comparators/sequence")
    args = parser.parse_args()
    torch.set_num_threads(4)
    cache = torch.load(HERE / "prepared/fish_3kb_atgc_onehot.pt",
                       map_location="cpu", weights_only=False)
    genes, sequences = cache["gene_ids"], cache["sequences"]
    if sequences.shape != (len(genes), 4, 3000):
        raise ValueError("Invalid fish one-hot sequence shape")
    partners = ppi_partners(genes)
    for method in args.methods:
        for seed in args.seeds:
            train_one(method, seed, genes, sequences, partners, args)


if __name__ == "__main__":
    main()
