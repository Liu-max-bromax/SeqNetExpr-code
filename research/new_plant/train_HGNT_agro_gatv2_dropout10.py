#!/usr/bin/env python3
"""Plant AgroNT/PPI/TF HGNT with the human/mouse 10% feature-dropout design."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATv2Conv

from train_HGNT import DeepRegressor, evaluate_regression, set_seed
from train_HGNT_two_graph_sources import (
    HERE, SPECIES, TISSUES, load_graphs, load_species, load_tissue,
)


class PlantDropoutHGNT(nn.Module):
    def __init__(self, input_dim: int, head_dropout: float = 0.3,
                 fusion: str = "scalar", feature_dropout: float = 0.10,
                 hidden_dim: int = 512):
        super().__init__()
        if fusion not in ("scalar", "qv_concat"):
            raise ValueError(f"Unknown fusion: {fusion}")
        if hidden_dim <= 0 or hidden_dim % 4:
            raise ValueError("hidden_dim must be a positive multiple of 4")
        self.fusion = fusion
        self.feature_dropout = feature_dropout
        attention_dim = hidden_dim // 4
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
        )
        self.convolutions = nn.ModuleDict({
            relation: GATv2Conv(hidden_dim, attention_dim, heads=4, concat=True,
                                add_self_loops=True, dropout=0.0)
            for relation in ("ppi", "tf")
        })
        if fusion == "scalar":
            self.fusion_logits = nn.Parameter(torch.zeros(2))
        else:
            self.query = nn.Linear(hidden_dim, attention_dim)
            self.key = nn.Linear(hidden_dim, attention_dim)
            self.value = nn.Linear(hidden_dim, hidden_dim)
            self.fusion_mlp = nn.Sequential(
                nn.Linear(2 * hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
        self.attention_scale = math.sqrt(attention_dim)
        self.head = DeepRegressor(hidden_dim, head_dropout)

    def forward(self, embeddings, graphs):
        sequence = self.projection(embeddings)
        sequence = F.dropout(sequence, p=self.feature_dropout, training=self.training)
        graph_outputs, availability = [], []
        for relation in ("ppi", "tf"):
            edge_index = graphs[relation]
            present = torch.bincount(edge_index[1], minlength=sequence.shape[0]).gt(0).unsqueeze(-1)
            graph = F.elu(self.convolutions[relation](sequence, edge_index))
            graph_outputs.append(graph)
            availability.append(present)
        if self.fusion == "qv_concat":
            key = self.key(sequence)
            gated = []
            for graph, present in zip(graph_outputs, availability):
                score = (self.query(graph) * key).sum(dim=-1, keepdim=True) / self.attention_scale
                gated.append(self.value(graph) * torch.sigmoid(score) * present)
            any_graph = torch.stack(availability, dim=0).any(dim=0)
            fused = sequence + self.fusion_mlp(torch.cat(gated, dim=-1)) * any_graph
            return self.head(fused).reshape(-1)
        deltas = [(graph - sequence) * present
                  for graph, present in zip(graph_outputs, availability)]
        weights = F.softmax(self.fusion_logits, dim=0).view(1, 2, 1)
        weights = weights * torch.cat(availability, dim=1).unsqueeze(-1)
        delta = (weights * torch.stack(deltas, dim=1)).sum(dim=1)
        fused = sequence + delta / weights.sum(dim=1).clamp_min(1e-8)
        return self.head(fused).reshape(-1)


def smoke_test():
    for fusion in ("scalar", "qv_concat"):
        for hidden_dim in (256, 384, 512):
            set_seed(13)
            model = PlantDropoutHGNT(16, fusion=fusion, feature_dropout=0.0,
                                     hidden_dim=hidden_dim)
            x = torch.randn(7, 16)
            edges = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
            graphs = {"ppi": edges, "tf": edges.flip(0)}
            model.train()
            output = model(x, graphs)
            assert output.shape == (7,) and torch.isfinite(output).all()
            output.square().mean().backward()
            assert model.projection[0].weight.grad is not None
            if fusion == "qv_concat":
                assert model.query.weight.grad is not None
                assert model.key.weight.grad is not None
                assert model.value.weight.grad is not None
            model.eval()
            with torch.no_grad():
                assert torch.equal(model(x, graphs), model(x, graphs))


def train_one(species, tissue, seed, data, graphs_cpu, graph_audit, args):
    set_seed(seed)
    device = torch.device(args.device)
    labels_cpu, splits_cpu, split_audit = load_tissue(
        species, tissue, data["genes"], data["chromosomes"], seed,
    )
    train_labels = labels_cpu[splits_cpu["train"]]
    train_mean = train_labels.mean().item()
    train_std = train_labels.std(unbiased=False).item()
    if not np.isfinite(train_std) or train_std <= 0:
        raise ValueError(f"{species}/{tissue}/seed={seed}: invalid training label standard deviation")
    labels = ((labels_cpu - train_mean) / train_std).to(device)
    features = data["features"].to(device)
    graphs = {relation: edge_index.to(device) for relation, edge_index in graphs_cpu.items()}
    splits = {name: index.to(device) for name, index in splits_cpu.items()}
    model = PlantDropoutHGNT(features.shape[1], args.dropout, args.fusion,
                             args.feature_dropout, args.hidden_dim).to(device)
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
            loss = F.mse_loss(prediction[splits["train"]].float(),
                              labels[splits["train"]].float())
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
            val_loss = F.mse_loss(val_prediction[splits["val"]].float(),
                                  labels[splits["val"]].float())
        val = float(val_loss)
        scheduler.step(val)
        history.append({"epoch": epoch, "train_mse": float(loss.detach()),
                        "val_mse": val, "learning_rate": optimizer.param_groups[0]["lr"]})
        if val < best_loss:
            best_loss, best_epoch, stale = val, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if epoch == 1 or epoch % 25 == 0:
            print(f"{species}/{tissue}/seed={seed} epoch={epoch} "
                  f"train={float(loss):.5f} val={val:.5f}", flush=True)
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad(), torch.autocast(
        device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
    ):
        prediction = model(features, graphs)[splits["test"]].float().cpu().numpy()
    prediction = prediction * train_std + train_mean
    truth = labels_cpu[splits_cpu["test"]].numpy()
    metrics = evaluate_regression(truth, prediction)
    output = args.output_dir / species / tissue / f"seed_{seed}"
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(output / "history.csv", index=False)
    pd.DataFrame({"gene_id": [data["genes"][i] for i in splits_cpu["test"].tolist()],
                  "label": truth, "prediction": prediction}).to_csv(
                      output / "test_predictions.csv", index=False)
    result = {
        "species": species, "tissue": tissue, "seed": seed, "metrics": metrics,
        "best_epoch": best_epoch, "epochs_ran": len(history), "best_val_mse": best_loss,
        "total_seconds": time.perf_counter() - started,
        "n_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "peak_gpu_allocated_gib": (
            torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else None
        ),
        "fusion_weights": (F.softmax(model.fusion_logits.detach().cpu(), dim=0).tolist()
                           if args.fusion == "scalar" else None),
        "split": split_audit, "graphs": graph_audit,
        "training": {
            "embedding": data["feature_path"], "embedding_frozen": True,
            "architecture": f"AgroNT {features.shape[1]}->{args.hidden_dim}; PPI/TF one-layer 4-head GATv2; {args.fusion} fusion; {args.hidden_dim}-512-256-128 head",
            "hidden_dim": args.hidden_dim,
            "feature_dropout": args.feature_dropout,
            "feature_dropout_scope": "train forward only, all graph nodes",
            "head_dropout": args.dropout, "loss": "train-standardized expression MSE",
            "train_label_mean": train_mean, "train_label_std": train_std,
            "graph_visibility": "full graph in train/val/test",
            "learning_rate": args.learning_rate, "weight_decay": args.weight_decay,
            "epochs": args.epochs, "patience": args.patience,
            "lr_patience": args.lr_patience, "min_lr": args.min_lr,
        },
    }
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    if args.save_checkpoints:
        torch.save({"state_dict": best_state, "species": species,
                    "tissue": tissue, "seed": seed}, output / "best.pt")
    print(f"{species}/{tissue}/seed={seed}: R2={metrics['r2']:.4f} "
          f"PCC={metrics['pearson_corr']:.4f} SCC={metrics['spearman_corr']:.4f} "
          f"seconds={result['total_seconds']:.1f}", flush=True)
    return result


def summarize(output_dir):
    rows = []
    for path in sorted(output_dir.glob("*/*/seed_*/result.json")):
        result = json.loads(path.read_text())
        rows.append({"species": result["species"], "tissue": result["tissue"],
                     "seed": result["seed"], "r2": result["metrics"]["r2"],
                     "pearson": result["metrics"]["pearson_corr"],
                     "spearman": result["metrics"]["spearman_corr"],
                     "best_epoch": result["best_epoch"],
                     "seconds": result["total_seconds"]})
    if not rows:
        return None
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "performance_by_seed.csv", index=False)
    summary = frame.groupby(["species", "tissue"], sort=False).agg(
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
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 456, 1024])
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--feature_dropout", type=float, default=0.10)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--fusion", choices=("scalar", "qv_concat"), default="scalar")
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr_patience", type=int, default=5)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output_dir", type=Path,
                        default=HERE / "Results_LabelMeanLog2" / "HGNT_Agro_GATv2_Dropout10")
    parser.add_argument("--save_checkpoints", action="store_true")
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()
    smoke_test()
    if args.smoke_test:
        print("Smoke test passed", flush=True)
        return
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique")
    torch.set_num_threads(4)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items()
              if key not in ("species", "tissues", "seeds", "smoke_test")}
    config_path = args.output_dir / "run_config.json"
    if config_path.exists():
        existing = json.loads(config_path.read_text())
        comparable = dict(config)
        if "feature_dropout" not in existing and args.feature_dropout == 0.10:
            comparable.pop("feature_dropout")
        if "fusion" not in existing and args.fusion == "scalar":
            comparable.pop("fusion")
        if existing != comparable:
            raise ValueError(f"Configuration differs from existing experiment: {config_path}")
    else:
        config_path.write_text(json.dumps(config, indent=2) + "\n")
    for species in args.species:
        data = load_species(species)
        graphs, audit = load_graphs(species, "new", data["genes"])
        for tissue in args.tissues:
            for seed in args.seeds:
                result_path = args.output_dir / species / tissue / f"seed_{seed}" / "result.json"
                if result_path.exists():
                    print(f"Reusing {result_path}", flush=True)
                else:
                    train_one(species, tissue, seed, data, graphs, audit, args)
                summarize(args.output_dir)
    print(summarize(args.output_dir).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
