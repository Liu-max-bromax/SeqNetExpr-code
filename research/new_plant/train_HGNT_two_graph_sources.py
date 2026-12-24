#!/usr/bin/env python3
"""Compare old and audited PPI/TF sources in a two-graph AgroNT HGNT."""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.utils import coalesce

from chromosome_split import (
    is_nuclear_chromosome, normalize_chromosome, parse_gtf_gene_chromosomes,
    split_chromosomes,
)
from plant_paths import data_path
from train_HGNT import (
    DeepRegressor, EMBEDDING_DIR, SPECIES_GTF_MAP, evaluate_regression,
    load_expression_data, set_seed,
)


HERE = Path(__file__).resolve().parent
AUDITED_GRAPHS = HERE.parent / "cross_species_v2" / "network_sources" / "processed" / "graphs"
SPECIES = ("zea", "sol", "ara", "sor")
TISSUES = ("leaf", "root")
SOURCES = ("old", "new")


class TwoGraphHGNT(nn.Module):
    def __init__(self, input_dim, hidden_dim=512, dropout=0.3):
        super().__init__()
        self.seq_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
        )
        self.ppi_conv = GCNConv(hidden_dim, hidden_dim, add_self_loops=True, normalize=True)
        self.tf_conv = GCNConv(hidden_dim, hidden_dim, add_self_loops=True, normalize=True)
        self.fusion_logits = nn.Parameter(torch.zeros(2))
        self.regressor = DeepRegressor(hidden_dim, dropout)

    def forward(self, x, graphs):
        sequence = self.seq_proj(x)
        ppi = F.elu(self.ppi_conv(sequence, graphs["ppi"]))
        tf = F.elu(self.tf_conv(sequence, graphs["tf"]))
        weights = F.softmax(self.fusion_logits, dim=0)
        fused = sequence + weights[0] * ppi + weights[1] * tf
        return self.regressor(fused).reshape(-1)


def load_species(species):
    path = Path(data_path(f"{EMBEDDING_DIR}/{species}_agro_embeddings.pt"))
    cache = torch.load(path, map_location="cpu", weights_only=False)
    if cache.get("embedding_type") != "AgroNT":
        raise ValueError(f"{path}: not an AgroNT embedding cache")
    genes = [str(gene) for gene in cache["gene_ids"]]
    features = cache["x"].float().contiguous()
    if features.ndim != 2 or len(genes) != features.shape[0] or len(set(genes)) != len(genes):
        raise ValueError(f"{path}: invalid embedding IDs or dimensions")
    if not torch.isfinite(features).all():
        raise ValueError(f"{path}: nonfinite embeddings")
    gene_to_chrom = parse_gtf_gene_chromosomes(data_path(SPECIES_GTF_MAP[species]))
    chromosomes = []
    for gene in genes:
        chrom = gene_to_chrom.get(gene, gene_to_chrom.get(gene.split(".")[0]))
        normalized = normalize_chromosome(chrom)
        chromosomes.append(normalized if is_nuclear_chromosome(normalized, species) else None)
    return {"features": features, "genes": genes, "chromosomes": chromosomes,
            "feature_path": str(path)}


def load_graphs(species, source, genes):
    graphs, audit = {}, {}
    for relation in ("ppi", "tf"):
        path = (AUDITED_GRAPHS / f"{species}_{relation}_strict.pt"
                if source == "new" else
                Path(data_path(f"processed_{relation}/{species}_{relation}_aligned.pt")))
        cache = torch.load(path, map_location="cpu", weights_only=False)
        if list(cache["gene_ids"]) != genes:
            raise ValueError(f"{path}: graph node order does not match AgroNT")
        if source == "new" and (cache.get("contains_expression_derived_edges", True)
                                or cache.get("contains_coexpression_edges", True)):
            raise ValueError(f"{path}: expression-derived edges are not allowed")
        edge_index = cache["edge_index"].long()
        if edge_index.ndim != 2 or edge_index.shape[0] != 2 or (
            edge_index.numel() and (edge_index.min() < 0 or edge_index.max() >= len(genes))
        ):
            raise ValueError(f"{path}: invalid edge indices")
        original_edges = edge_index.shape[1]
        edge_index = edge_index[:, edge_index[0] != edge_index[1]]
        if relation == "ppi":
            edge_index = torch.cat((edge_index, edge_index.flip(0)), dim=1)
        edge_index = coalesce(edge_index, num_nodes=len(genes))
        if edge_index.shape[1] == 0:
            raise ValueError(f"{path}: empty graph")
        graphs[relation] = edge_index.contiguous()
        audit[relation] = {"path": str(path), "source_edges": original_edges,
                           "message_edges": edge_index.shape[1],
                           "directed": relation == "tf", "edge_weights": "unit",
                           "provenance": cache.get("provenance") if source == "new" else "legacy aligned cache"}
    return graphs, audit


def load_tissue(species, tissue, genes, chromosomes, seed):
    expression, _ = load_expression_data(species, tissue)
    if expression is None:
        raise ValueError(f"{species}/{tissue}: expression file could not be read")
    labels = np.array([expression.get(gene, float("nan")) for gene in genes], dtype=np.float32)
    eligible = [i for i, chrom in enumerate(chromosomes)
                if chrom is not None and np.isfinite(labels[i])]
    groups = split_chromosomes([chromosomes[i] for i in eligible], seed=seed)
    splits = {}
    for name, chroms in zip(("train", "val", "test"), groups):
        allowed = set(chroms)
        splits[name] = torch.tensor([i for i in eligible if chromosomes[i] in allowed],
                                    dtype=torch.long)
        if splits[name].numel() < 2:
            raise ValueError(f"{species}/{tissue}/{name}: insufficient targets")
    if sum(len(index) for index in splits.values()) != len(eligible):
        raise ValueError("Target split does not partition all eligible genes")
    audit = {"eligible_targets": len(eligible),
             "split_counts": {name: len(index) for name, index in splits.items()},
             "split_chromosomes": {name: chroms for name, chroms in
                                   zip(("train", "val", "test"), groups)}}
    return torch.from_numpy(labels), splits, audit


def train_one(species, tissue, source, seed, data, graphs_cpu, graph_audit, args):
    set_seed(seed)
    device = torch.device(args.device)
    labels_cpu, splits_cpu, split_audit = load_tissue(
        species, tissue, data["genes"], data["chromosomes"], seed,
    )
    output = args.output_dir / species / tissue / source / f"seed_{seed}"
    output.mkdir(parents=True, exist_ok=True)
    features = data["features"].to(device)
    graphs = {relation: edge_index.to(device) for relation, edge_index in graphs_cpu.items()}
    labels = labels_cpu.to(device)
    splits = {name: index.to(device) for name, index in splits_cpu.items()}
    model = TwoGraphHGNT(features.shape[1], dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=args.lr_patience, min_lr=args.min_lr,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    best_loss, best_epoch, stale, best_state = float("inf"), 0, 0, None
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            prediction = model(features, graphs)
            loss = F.huber_loss(prediction[splits["train"]].float(),
                                labels[splits["train"]].float(), delta=1.0)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        model.eval()
        with torch.no_grad(), torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
        ):
            val_prediction = model(features, graphs)
            val_loss = F.huber_loss(val_prediction[splits["val"]].float(),
                                    labels[splits["val"]].float(), delta=1.0)
        val = float(val_loss)
        scheduler.step(val)
        history.append({"epoch": epoch, "train_huber": float(loss.detach()),
                        "val_huber": val, "learning_rate": optimizer.param_groups[0]["lr"]})
        if val < best_loss:
            best_loss, best_epoch, stale = val, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0:
            print(f"{species}/{tissue}/{source}/seed={seed} epoch={epoch} "
                  f"train={float(loss):.5f} val={val:.5f}", flush=True)
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad(), torch.autocast(
        device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
    ):
        prediction = model(features, graphs)[splits["test"]].float().cpu().numpy()
    truth = labels_cpu[splits_cpu["test"]].numpy()
    metrics = evaluate_regression(truth, prediction)
    test_ids = [data["genes"][i] for i in splits_cpu["test"].tolist()]
    pd.DataFrame({"gene_id": test_ids, "label": truth,
                  "prediction": prediction}).to_csv(output / "test_predictions.csv", index=False)
    pd.DataFrame(history).to_csv(output / "history.csv", index=False)
    result = {"species": species, "tissue": tissue, "graph_source": source,
              "seed": seed, "metrics": metrics, "best_epoch": best_epoch,
              "best_val_huber": best_loss, "epochs_ran": len(history),
              "total_seconds": time.perf_counter() - started,
              "peak_gpu_allocated_gib": (
                  torch.cuda.max_memory_allocated(device) / 1024**3
                  if device.type == "cuda" else None
              ), "fusion_weights": F.softmax(model.fusion_logits.detach().cpu(), dim=0).tolist(),
              "split": split_audit, "graphs": graph_audit,
              "training": {"embedding": data["feature_path"], "loss": "Huber delta=1 on raw log2(TPM+1)-mean labels",
                           "architecture": "AgroNT 1500->512, PPI/TF one-layer GCN, 2-way softmax, sequence residual",
                           "graph_visibility": "full graph in train/val/test",
                           "optimizer": "AdamW", "learning_rate": args.learning_rate,
                           "lr_patience": args.lr_patience, "min_lr": args.min_lr,
                           "weight_decay": args.weight_decay, "dropout": args.dropout,
                           "epochs": args.epochs, "patience": args.patience,
                           "augmentation": False, "train_batching": "full graph"}}
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    if args.save_checkpoints:
        torch.save({"state_dict": best_state, "species": species, "tissue": tissue,
                    "source": source, "seed": seed}, output / "best.pt")
    print(f"{species}/{tissue}/{source}/seed={seed}: R2={metrics['r2']:.4f} "
          f"PCC={metrics['pearson_corr']:.4f} SCC={metrics['spearman_corr']:.4f} "
          f"seconds={result['total_seconds']:.1f}", flush=True)
    return result


def summarize(output_dir):
    rows = []
    for path in sorted(output_dir.glob("*/*/*/seed_*/result.json")):
        result = json.loads(path.read_text())
        rows.append({"species": result["species"], "tissue": result["tissue"],
                     "graph_source": result["graph_source"], "seed": result["seed"],
                     "r2": result["metrics"]["r2"],
                     "pearson": result["metrics"]["pearson_corr"],
                     "spearman": result["metrics"]["spearman_corr"],
                     "best_epoch": result["best_epoch"],
                     "seconds": result["total_seconds"]})
    if not rows:
        return None
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "performance_by_seed.csv", index=False)
    summary = frame.groupby(["species", "tissue", "graph_source"], sort=False).agg(
        n_seeds=("seed", "count"),
        **{f"{metric}_{stat}": (metric, stat)
           for metric in ("r2", "pearson", "spearman")
           for stat in ("mean", "std")},
    ).reset_index()
    summary.to_csv(output_dir / "performance_mean_std.csv", index=False)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", nargs="+", choices=SPECIES, default=list(SPECIES))
    parser.add_argument("--tissues", nargs="+", choices=TISSUES, default=list(TISSUES))
    parser.add_argument("--graph_sources", nargs="+", choices=SOURCES, default=list(SOURCES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 456, 1024])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--lr_patience", type=int, default=5)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output_dir", type=Path,
                        default=HERE / "Results_LabelMeanLog2" / "HGNT_TwoGraph_SourceComparison")
    parser.add_argument("--no_checkpoints", dest="save_checkpoints", action="store_false")
    args = parser.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    torch.set_num_threads(4)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items()
              if key not in ("species", "tissues", "graph_sources", "seeds")}
    config_path = args.output_dir / "run_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(f"Configuration differs from existing experiment: {config_path}")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    for species in args.species:
        data = load_species(species)
        for source in args.graph_sources:
            graphs, graph_audit = load_graphs(species, source, data["genes"])
            print(species, source, graph_audit, flush=True)
            for tissue in args.tissues:
                for seed in args.seeds:
                    path = args.output_dir / species / tissue / source / f"seed_{seed}" / "result.json"
                    if path.exists():
                        print(f"Reusing {path}", flush=True)
                    else:
                        train_one(species, tissue, source, seed, data, graphs, graph_audit, args)
                    summarize(args.output_dir)
    print(summarize(args.output_dir).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
