#!/usr/bin/env python3
"""Rerun crayfish ML, DeepCRE and single-sequence DeepCBA on RefSeq genes."""

from __future__ import annotations

import argparse
import os
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pyfaidx import Fasta
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

import train_ml as legacy_ml
from extract_refseq_dual_sequences import extract_interval, reverse_complement
from train_DeepCBA import DeepCBA_SingleSequence
from train_DeepCRE_PlantCRE import Conv1DRegression


HERE = Path(__file__).resolve().parent
V2 = HERE.parent / "cross_species_v2"
COORDINATES = V2 / "reports/crayfish_refseq_audit/matched_task_gene_coordinates.tsv"
LABELS = V2 / "labels/crayfish.csv"
SEQUENCES = HERE / "refseq_sequence_cache/processed_sequence/crayfish_sequences.pt"
FASTA = V2 / "network_sources/raw/crayfish_refseq/GCF_040958095.1_FALCON_Pclarkii_2.0_genomic.fna"
FEATURE_COLUMNS = legacy_ml.FEATURE_COLS
METHODS = ("random_forest", "ridge", "lightgbm", "xgboost", "svm", "deepcre", "deepcba")


def load_targets():
    coordinates = pd.read_csv(COORDINATES, sep="\t", dtype={"gene_id": str, "chromosome": str})
    labels = pd.read_csv(os.environ.get("CRAYFISH_LABELS_FILE", LABELS), dtype={"gene_id": str})
    if coordinates.gene_id.duplicated().any() or labels.gene_id.duplicated().any():
        raise ValueError("Duplicate gene IDs in coordinates or labels")
    targets = coordinates.loc[coordinates.biotype.eq("protein_coding")].merge(
        labels, on="gene_id", how="inner", validate="one_to_one"
    )
    if len(targets) != 36167 or not np.isfinite(targets.label).all():
        raise ValueError(f"Unexpected protein-coding target set: {len(targets)}")
    if not targets.chromosome.str.fullmatch(r"\d+").all():
        raise ValueError("Non-numeric chromosome in target set")
    return targets.reset_index(drop=True)


def chromosome_split(frame, seed):
    groups = [(chrom, indices.tolist()) for chrom, indices in frame.groupby("chromosome", sort=False).indices.items()]
    random.Random(seed).shuffle(groups)
    target_sizes = {"train": len(frame) * .70, "val": len(frame) * .15, "test": len(frame) * .15}
    assigned = {part: [] for part in target_sizes}
    chromosomes = {part: [] for part in target_sizes}
    for chromosome, indices in groups:
        part = max(target_sizes, key=lambda name: target_sizes[name] - len(assigned[name]))
        assigned[part].extend(indices)
        chromosomes[part].append(chromosome)
    for part in assigned:
        assigned[part].sort()
        if not assigned[part]:
            raise ValueError(f"Empty {part} split")
    if len(set().union(*(set(v) for v in chromosomes.values()))) != 94:
        raise ValueError("Chromosome assignment incomplete")
    return assigned, chromosomes


def gc_and_cpg(sequence):
    sequence = sequence.upper()
    return ((sequence.count("G") + sequence.count("C")) / len(sequence),
            sequence.count("CG") * 100 / len(sequence))


def prepare_ml_features(targets, path):
    if path.exists():
        cached = pd.read_csv(path, dtype={"gene_id": str})
        if cached.gene_id.tolist() != targets.gene_id.tolist():
            raise ValueError(f"Feature cache gene order mismatch: {path}")
        return cached
    genome = Fasta(str(FASTA), as_raw=True, sequence_always_upper=True, rebuild=False)
    rows = []
    for index, row in enumerate(targets.itertuples(index=False), start=1):
        start, end = int(row.start), int(row.end)
        if row.strand == "+":
            promoter, _ = extract_interval(genome, row.refseq_accession, start - 1 - 2000, start - 1)
            terminator, _ = extract_interval(genome, row.refseq_accession, end, end + 500)
        else:
            promoter_raw, _ = extract_interval(genome, row.refseq_accession, end, end + 2000)
            terminator_raw, _ = extract_interval(genome, row.refseq_accession, start - 1 - 500, start - 1)
            promoter, terminator = reverse_complement(promoter_raw), reverse_complement(terminator_raw)
        promoter_gc, promoter_cpg = gc_and_cpg(promoter)
        terminator_gc, terminator_cpg = gc_and_cpg(terminator)
        rows.append((row.gene_id, promoter_gc, promoter_cpg, terminator_gc,
                     terminator_cpg, np.log10(end - start + 1)))
        if index % 10000 == 0:
            print(f"ML features: {index}/{len(targets)}", flush=True)
    features = pd.DataFrame(rows, columns=["gene_id", *FEATURE_COLUMNS])
    features.to_csv(path, index=False)
    return features


def scores(truth, predicted):
    truth = np.asarray(truth).reshape(-1)
    predicted = np.asarray(predicted).reshape(-1)
    return {"r2": float(r2_score(truth, predicted)),
            "pearson": float(pearsonr(truth, predicted).statistic),
            "spearman": float(spearmanr(truth, predicted).statistic),
            "rmse": float(np.sqrt(mean_squared_error(truth, predicted))),
            "mae": float(mean_absolute_error(truth, predicted))}


def run_ml(targets, features, splits, seed, methods, output):
    x = features[FEATURE_COLUMNS].to_numpy(np.float32)
    y = targets.label.to_numpy(np.float32)
    for method in methods:
        result_dir = output / method / f"seed_{seed}"
        result_dir.mkdir(parents=True, exist_ok=True)
        result_path = result_dir / "result.json"
        if result_path.exists():
            print(f"Skip completed {method}/seed{seed}", flush=True)
            continue
        start = time.perf_counter()
        fit = legacy_ml.train_regression_model(
            x[splits["train"]], y[splits["train"]], x[splits["test"]], y[splits["test"]],
            model_type=method, use_linear_svm=False, n_estimators=100,
        )
        prediction = fit["model"].predict(fit["scaler"].transform(x[splits["test"]]))
        metrics = scores(y[splits["test"]], prediction)
        pd.DataFrame({"gene_id": targets.iloc[splits["test"]].gene_id.to_numpy(),
                      "label": y[splits["test"]], "prediction": prediction}).to_csv(
            result_dir / "test_predictions.csv", index=False
        )
        result_path.write_text(json.dumps({"method": method, "seed": seed, "metrics": metrics,
                                           "train_size": len(splits["train"]), "val_size": len(splits["val"]),
                                           "test_size": len(splits["test"]), "seconds": time.perf_counter()-start,
                                           "svm_kernel": "rbf" if method == "svm" else None}, indent=2) + "\n")
        print(f"{method}/seed{seed}: R2={metrics['r2']:.4f}, {time.perf_counter()-start:.1f}s", flush=True)


class SequenceRows(Dataset):
    def __init__(self, sequences, labels, rows, augment=False):
        self.sequences, self.labels, self.rows, self.augment = sequences, labels, rows, augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        sequence = self.sequences[row]
        if self.augment and torch.rand(()) < 0.5:
            sequence = torch.flip(sequence, dims=(-1,))[[3, 2, 1, 0]]
        return sequence, self.labels[row]


def load_sequence_dataset(targets):
    cache = torch.load(SEQUENCES, map_location="cpu", weights_only=False)
    if cache.get("assembly") != "GCF_040958095.1" or cache["sequences"].shape[1:] != (4, 3000):
        raise ValueError("Wrong RefSeq sequence cache")
    gene_to_row = {gene: row for row, gene in enumerate(cache["target_genes"])}
    if len(gene_to_row) != len(cache["target_genes"]):
        raise ValueError("Duplicate sequence gene ID")
    missing = set(targets.gene_id) - set(gene_to_row)
    if missing:
        raise ValueError(f"Missing sequences for {len(missing)} protein-coding targets")
    rows = np.asarray([gene_to_row[gene] for gene in targets.gene_id], dtype=np.int64)
    labels = torch.zeros(len(cache["target_genes"]), dtype=torch.float32)
    labels[rows] = torch.tensor(targets.label.to_numpy(float), dtype=torch.float32)
    return cache["sequences"], labels, rows


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total, predictions, targets = 0.0, [], []
    with torch.enable_grad() if training else torch.no_grad():
        for sequence, label in loader:
            sequence, label = sequence.to(device), label.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            predicted = model(sequence).reshape(-1)
            loss = nn.functional.mse_loss(predicted, label)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total += loss.item() * len(label)
            if not training:
                predictions.append(predicted.detach().cpu())
                targets.append(label.detach().cpu())
    return (total / len(loader.dataset),
            torch.cat(predictions).numpy() if predictions else None,
            torch.cat(targets).numpy() if targets else None)


def run_deep(method, targets, sequences, labels, sequence_rows, splits, seed, args):
    result_dir = args.output_dir / method / f"seed_{seed}"
    result_dir.mkdir(parents=True, exist_ok=True)
    result_path = result_dir / "result.json"
    if result_path.exists():
        print(f"Skip completed {method}/seed{seed}", flush=True)
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = (Conv1DRegression() if method == "deepcre" else DeepCBA_SingleSequence()).to(args.device)
    loaders = {}
    for phase in ("train", "val", "test"):
        dataset = SequenceRows(sequences, labels, sequence_rows[splits[phase]], augment=phase == "train")
        loaders[phase] = DataLoader(dataset, batch_size=args.batch_size if phase == "train" else args.batch_size * 2,
                                    shuffle=phase == "train", num_workers=0, pin_memory=args.device.startswith("cuda"),
                                    drop_last=phase == "train", generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=5, min_lr=1e-6)
    best_loss, best_epoch, stale, history = float("inf"), 0, 0, []
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        train_loss, _, _ = run_epoch(model, loaders["train"], args.device, optimizer)
        val_loss, _, _ = run_epoch(model, loaders["val"], args.device)
        scheduler.step(val_loss)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "learning_rate": optimizer.param_groups[0]["lr"]})
        if val_loss < best_loss:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            torch.save({key: value.detach().cpu().clone() for key, value in model.state_dict().items()}, result_dir / "best.pt")
        else:
            stale += 1
        print(f"{method}/seed{seed} epoch={epoch} train={train_loss:.5f} val={val_loss:.5f} best={best_epoch}", flush=True)
        if stale >= args.patience:
            break
    model.load_state_dict(torch.load(result_dir / "best.pt", map_location=args.device, weights_only=True))
    _, prediction, truth = run_epoch(model, loaders["test"], args.device)
    metrics = scores(truth, prediction)
    pd.DataFrame(history).to_csv(result_dir / "history.csv", index=False)
    pd.DataFrame({"gene_id": targets.iloc[splits["test"]].gene_id.to_numpy(),
                  "label": truth, "prediction": prediction}).to_csv(result_dir / "test_predictions.csv", index=False)
    result_path.write_text(json.dumps({"method": method, "seed": seed, "metrics": metrics,
                                       "best_epoch": best_epoch, "epochs_ran": len(history),
                                       "train_size": len(splits["train"]), "val_size": len(splits["val"]),
                                       "test_size": len(splits["test"]), "seconds": time.perf_counter()-start,
                                       "parameters": sum(p.numel() for p in model.parameters())}, indent=2) + "\n")
    print(f"Completed {method}/seed{seed}: R2={metrics['r2']:.4f}", flush=True)


def summarize(output, methods, seeds):
    rows = []
    for method in methods:
        for seed in seeds:
            path = output / method / f"seed_{seed}" / "result.json"
            if path.exists():
                result = json.loads(path.read_text())
                rows.append({"method": method, "seed": seed, **result["metrics"]})
    if not rows:
        return
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "performance_by_seed.csv", index=False)
    summary = frame.groupby("method").agg(
        seeds=("seed", "count"), r2_mean=("r2", "mean"), r2_sd=("r2", "std"),
        pearson_mean=("pearson", "mean"), pearson_sd=("pearson", "std"),
        spearman_mean=("spearman", "mean"), spearman_sd=("spearman", "std"),
    ).reset_index()
    summary.to_csv(output / "performance_mean_std.csv", index=False)
    print(summary.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 456, 1024])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--audit_only", action="store_true")
    parser.add_argument("--output_dir", type=Path, default=HERE / "Results_RefSeq_ProteinCoding_Harmonized")
    args = parser.parse_args()
    if len(set(args.methods)) != len(args.methods) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Methods and seeds must be unique")
    if min(args.epochs, args.batch_size, args.patience) < 1:
        parser.error("Epochs, batch size and patience must be positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    torch.set_num_threads(4)
    targets = load_targets()
    print(f"RefSeq protein-coding targets with harmonized labels: {len(targets)}", flush=True)
    splits = {}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        assigned, chromosomes = chromosome_split(targets, seed)
        splits[seed] = assigned
        frame = targets[["gene_id", "chromosome", "label"]].copy()
        frame["split"] = ""
        for phase, indices in assigned.items():
            frame.loc[indices, "split"] = phase
        manifest = args.output_dir / f"split_seed_{seed}.csv"
        if manifest.exists():
            previous = pd.read_csv(manifest, dtype={"gene_id": str, "chromosome": str})
            same_split = previous.gene_id.tolist() == frame.gene_id.tolist() and previous.split.tolist() == frame.split.tolist()
            if not same_split and any((args.output_dir / method / f"seed_{seed}" / "result.json").exists() for method in METHODS):
                raise ValueError(f"Cannot change a split after training: {manifest}")
            if not same_split:
                frame.to_csv(manifest, index=False)
        else:
            frame.to_csv(manifest, index=False)
        print(f"seed{seed}: " + ", ".join(f"{phase}={len(assigned[phase])} genes/{len(chromosomes[phase])} chr" for phase in assigned), flush=True)
    config = {"assembly": "GCF_040958095.1", "biotype": "protein_coding", "target_count": len(targets),
              "label_formula": "mean(log2(TPM+1))", "label_source": str(os.environ.get("CRAYFISH_LABELS_FILE", LABELS)),
              "coordinates": str(COORDINATES), "sequence_cache": str(SEQUENCES), "ml_fasta": str(FASTA),
              "ml_features": FEATURE_COLUMNS, "ml_promoter_upstream": 2000, "ml_terminator_downstream": 500,
              "dl_augmentation": "random reverse complement, probability 0.5", "seeds": args.seeds,
              "methods": args.methods, "epochs": args.epochs, "batch_size": args.batch_size,
              "learning_rate": args.learning_rate, "weight_decay": args.weight_decay, "patience": args.patience}
    config_path = args.output_dir / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(f"Existing experiment configuration differs: {config_path}")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    if args.audit_only:
        return
    ml_methods = [method for method in args.methods if method not in ("deepcre", "deepcba")]
    if ml_methods:
        if "lightgbm" in ml_methods and not legacy_ml.LIGHTGBM_AVAILABLE:
            raise ImportError("lightgbm unavailable")
        if "xgboost" in ml_methods and not legacy_ml.XGBOOST_AVAILABLE:
            raise ImportError("xgboost unavailable")
        features = prepare_ml_features(targets, args.output_dir / "ml_features.csv")
        for seed in args.seeds:
            run_ml(targets, features, splits[seed], seed, ml_methods, args.output_dir)
            summarize(args.output_dir, args.methods, args.seeds)
    deep_methods = [method for method in args.methods if method in ("deepcre", "deepcba")]
    if deep_methods:
        sequences, labels, sequence_rows = load_sequence_dataset(targets)
        for method in deep_methods:
            for seed in args.seeds:
                run_deep(method, targets, sequences, labels, sequence_rows, splits[seed], seed, args)
                summarize(args.output_dir, args.methods, args.seeds)


if __name__ == "__main__":
    main()
