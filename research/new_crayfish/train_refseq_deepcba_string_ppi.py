#!/usr/bin/env python3
"""Train paired-sequence DeepCBA using one top-scoring STRING PPI neighbor."""

from __future__ import annotations

import argparse
import csv
import gzip
import importlib.util
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from extract_refseq_dual_sequences import one_hot_legacy
from train_refseq_protein_coding_baselines import (
    HERE, SEQUENCES, chromosome_split, load_targets, run_epoch, scores,
)


NETWORK = HERE / "Results_STRING_PPI_Only/network"
NEIGHBORS = HERE / "refseq_sequence_cache/string_ppi_neighbor_sequences_6000.tsv.gz"


def deepcba_model():
    source = HERE.parent / "new_human_mouse/train_DeepCBA.py"
    sys.path.insert(0, str(source.parent))
    spec = importlib.util.spec_from_file_location("human_mouse_paired_deepcba", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.DeepCBAExactReproduction()


class PairedRows(Dataset):
    def __init__(self, sequences, labels, target_rows, neighbor_rows, augment=False):
        self.sequences = sequences
        self.labels = labels
        self.target_rows = target_rows
        self.neighbor_rows = neighbor_rows
        self.augment = augment

    def __len__(self):
        return len(self.target_rows)

    def __getitem__(self, index):
        a = self.sequences[self.target_rows[index]]
        b = self.sequences[self.neighbor_rows[index]]
        if self.augment and torch.rand(()) < 0.5:
            a = torch.flip(a, dims=(-1,))[[3, 2, 1, 0]]
            b = torch.flip(b, dims=(-1,))[[3, 2, 1, 0]]
        return torch.cat((a, b), dim=-1), self.labels[self.target_rows[index]]


def load_pairs(targets):
    cache = torch.load(SEQUENCES, map_location="cpu", weights_only=False)
    if cache.get("assembly") != "GCF_040958095.1" or cache["sequences"].shape[1:] != (4, 3000):
        raise ValueError("Wrong 3kb RefSeq sequence cache")
    ids = list(cache["target_genes"])
    lookup = {gene: row for row, gene in enumerate(ids)}
    if len(lookup) != len(ids):
        raise ValueError("Duplicate gene in 3kb cache")
    with NEIGHBORS.open("rb") as binary:
        with gzip.open(binary, "rt") as handle:
            extras = list(csv.DictReader(handle, delimiter="\t"))
    if extras:
        rows = []
        for record in extras:
            sequence = record["sequence"]
            if len(sequence) != 6000 or record["gene_id"] in lookup:
                raise ValueError("Bad external neighbor sequence")
            three_kb = sequence[1000:2500] + sequence[3500:5000]
            lookup[record["gene_id"]] = len(ids) + len(rows)
            rows.append(one_hot_legacy(three_kb))
        all_sequences = torch.cat((cache["sequences"], torch.stack(rows)), dim=0)
    else:
        all_sequences = cache["sequences"]
    with (NETWORK / "graph_node_manifest.csv").open(newline="") as handle:
        genes = [row["gene_id"] for row in csv.DictReader(handle)]
    with (NETWORK / "ppi_edges.tsv").open(newline="") as handle:
        edges = list(csv.DictReader(handle, delimiter="\t"))
    best = {}
    for edge in edges:
        a, b, score = genes[int(edge["source"])], genes[int(edge["target"])], int(edge["score"])
        for gene, neighbor in ((a, b), (b, a)):
            candidate = (score, neighbor)
            current = best.get(gene)
            if current is None or score > current[0] or (score == current[0] and neighbor < current[1]):
                best[gene] = candidate
    target_ids = targets.gene_id.tolist()
    if set(target_ids) - lookup.keys() or any(best[g][1] not in lookup for g in target_ids if g in best):
        raise ValueError("Missing target or selected neighbor sequence")
    target_rows = np.asarray([lookup[gene] for gene in target_ids], dtype=np.int64)
    neighbor_rows = np.asarray([lookup[best[gene][1]] if gene in best else lookup[gene]
                                for gene in target_ids], dtype=np.int64)
    labels = torch.zeros(len(all_sequences), dtype=torch.float32)
    labels[target_rows] = torch.tensor(targets.label.to_numpy(np.float32))
    audit = {"targets": len(target_ids), "targets_with_ppi_partner": sum(gene in best for gene in target_ids),
             "self_copied_targets": sum(gene not in best for gene in target_ids),
             "extra_neighbor_sequences": len(extras), "selection": "highest combined_score, lexical tie-break",
             "graph": str(NETWORK / "ppi_edges.tsv"), "score_threshold": 700,
             "pair_length": 6000}
    return all_sequences, labels, target_rows, neighbor_rows, audit


def train_seed(args, targets, sequences, labels, target_rows, neighbor_rows, audit, seed):
    output = args.output_dir / f"seed_{seed}"
    result_path = output / "result.json"
    if result_path.exists():
        print(f"Verified completed paired DeepCBA seed={seed}", flush=True)
        return json.loads(result_path.read_text())
    split, chromosomes = chromosome_split(targets, seed)
    old_split = HERE / "Results_RefSeq_ProteinCoding_Harmonized" / f"split_seed_{seed}.csv"
    if old_split.exists():
        previous = pd.read_csv(old_split, dtype={"gene_id": str})
        assigned = ["" for _ in range(len(targets))]
        for phase, indices in split.items():
            for index in indices:
                assigned[index] = phase
        if previous.gene_id.tolist() != targets.gene_id.tolist() or previous.split.tolist() != assigned:
            raise ValueError("Split differs from other RefSeq baselines")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    model = deepcba_model().to(device)
    loaders = {}
    for phase in ("train", "val", "test"):
        indices = split[phase]
        dataset = PairedRows(sequences, labels, target_rows[indices], neighbor_rows[indices],
                             augment=phase == "train")
        loaders[phase] = DataLoader(
            dataset, batch_size=args.batch_size if phase == "train" else args.batch_size * 2,
            shuffle=phase == "train", num_workers=0, pin_memory=device.type == "cuda",
            drop_last=phase == "train", generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=5, min_lr=1e-6)
    best_loss, best_epoch, stale, best_state, history = float("inf"), 0, 0, None, []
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
        print(f"DeepCBA/STRING-PPI/seed_{seed} epoch={epoch} train={train_loss:.5f} "
              f"val={val_loss:.5f} best={best_epoch}", flush=True)
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    _, prediction, truth = run_epoch(model, loaders["test"], device)
    result_metrics = scores(truth, prediction)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(output / "history.csv", index=False)
    pd.DataFrame({"gene_id": targets.iloc[split["test"]].gene_id.to_numpy(),
                  "label": truth, "prediction": prediction}).to_csv(
                      output / "test_predictions.csv", index=False)
    result = {"method": "deepcba_string_ppi", "seed": seed, "metrics": result_metrics,
              "best_epoch": best_epoch, "epochs_ran": len(history),
              "train_size": len(split["train"]), "val_size": len(split["val"]),
              "test_size": len(split["test"]), "chromosomes": chromosomes,
              "seconds": time.perf_counter() - started,
              "parameters": sum(parameter.numel() for parameter in model.parameters()),
              "pair_audit": audit, "label": "mean(log2(TPM+1))",
              "augmentation": "random reverse complement, probability 0.5"}
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"DeepCBA/STRING-PPI/seed_{seed}: {result_metrics}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 456, 1024])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output_dir", type=Path,
                        default=HERE / "Results_RefSeq_ProteinCoding_DeepCBA_STRING_PPI")
    parser.add_argument("--audit_only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    targets = load_targets()
    sequences, labels, target_rows, neighbor_rows, audit = load_pairs(targets)
    print(json.dumps(audit, indent=2), flush=True)
    if args.audit_only:
        return
    results = [train_seed(args, targets, sequences, labels, target_rows, neighbor_rows,
                          audit, seed) for seed in args.seeds]
    frame = pd.DataFrame([{"seed": result["seed"], **result["metrics"]} for result in results])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_dir / "performance_by_seed.csv", index=False)
    frame[["r2", "pearson", "spearman"]].agg(["mean", "std"]).to_csv(
        args.output_dir / "performance_mean_std.csv")


if __name__ == "__main__":
    main()
