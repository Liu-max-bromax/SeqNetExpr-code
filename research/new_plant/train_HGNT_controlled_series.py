#!/usr/bin/env python3
"""One-factor AgroNT HGNT comparisons across augmentation, graph operator, and loss."""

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
from torch_geometric.nn import GATv2Conv, GCNConv, SAGEConv

from train_HGNT import DeepRegressor, evaluate_regression, set_seed
from train_HGNT_agro_gatv2_dropout10 import PlantDropoutHGNT
from train_HGNT_two_graph_sources import (
    HERE, SPECIES, TISSUES, load_graphs, load_species, load_tissue,
)


# Every variant changes exactly one axis relative to baseline.
VARIANTS = {
    "baseline": {"operator": "gatv2", "loss": "mse"},
    "feature_dropout_05": {"operator": "gatv2", "loss": "mse", "feature_dropout": 0.05},
    "feature_dropout_10": {"operator": "gatv2", "loss": "mse", "feature_dropout": 0.10},
    "feature_dropout_20": {"operator": "gatv2", "loss": "mse", "feature_dropout": 0.20},
    "feature_noise_05": {"operator": "gatv2", "loss": "mse", "feature_noise": 0.05},
    "feature_noise_10": {"operator": "gatv2", "loss": "mse", "feature_noise": 0.10},
    "edge_dropout_10": {"operator": "gatv2", "loss": "mse", "edge_dropout": 0.10},
    "edge_dropout_20": {"operator": "gatv2", "loss": "mse", "edge_dropout": 0.20},
    "gcn": {"operator": "gcn", "loss": "mse"},
    "sage": {"operator": "sage", "loss": "mse"},
    "huber": {"operator": "gatv2", "loss": "huber"},
    "mae": {"operator": "gatv2", "loss": "mae"},
}


class SeriesHGNT(nn.Module):
    def __init__(self, input_dim, variant, head_dropout=0.3):
        super().__init__()
        self.variant = variant
        self.spec = VARIANTS[variant]
        self.projection = nn.Sequential(
            nn.Linear(input_dim, 512), nn.LayerNorm(512), nn.GELU(),
        )
        operator = self.spec["operator"]
        self.convolutions = nn.ModuleDict()
        for relation in ("ppi", "tf"):
            if operator == "gatv2":
                convolution = GATv2Conv(512, 128, heads=4, concat=True,
                                        add_self_loops=True, dropout=0.0)
            elif operator == "gcn":
                convolution = GCNConv(512, 512, add_self_loops=True, normalize=True)
            else:
                convolution = SAGEConv(512, 512, aggr="mean", root_weight=True)
            self.convolutions[relation] = convolution
        self.fusion_logits = nn.Parameter(torch.zeros(2))
        self.head = DeepRegressor(512, head_dropout)

    def forward(self, embeddings, graphs):
        sequence = self.projection(embeddings)
        if self.training:
            if self.spec.get("feature_dropout", 0):
                sequence = F.dropout(sequence, p=self.spec["feature_dropout"], training=True)
            if self.spec.get("feature_noise", 0):
                sequence = sequence + self.spec["feature_noise"] * torch.randn_like(sequence)
        deltas, availability = [], []
        for relation in ("ppi", "tf"):
            edge_index = graphs[relation]
            if self.training and self.spec.get("edge_dropout", 0):
                keep = torch.rand(edge_index.shape[1], device=edge_index.device) >= self.spec["edge_dropout"]
                edge_index = edge_index[:, keep]
            present = torch.bincount(edge_index[1], minlength=sequence.shape[0]).gt(0).unsqueeze(-1)
            graph = F.elu(self.convolutions[relation](sequence, edge_index))
            deltas.append((graph - sequence) * present)
            availability.append(present)
        weights = F.softmax(self.fusion_logits, dim=0).view(1, 2, 1)
        weights = weights * torch.cat(availability, dim=1).unsqueeze(-1)
        delta = (weights * torch.stack(deltas, dim=1)).sum(dim=1)
        fused = sequence + delta / weights.sum(dim=1).clamp_min(1e-8)
        return self.head(fused).reshape(-1)


def smoke_test():
    set_seed(13)
    x = torch.randn(8, 16)
    edges = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    graphs = {"ppi": edges, "tf": edges.flip(0)}
    reference = PlantDropoutHGNT(16)
    replicated = SeriesHGNT(16, "feature_dropout_10")
    replicated.load_state_dict(reference.state_dict(), strict=True)
    reference.eval()
    replicated.eval()
    with torch.no_grad():
        assert torch.allclose(reference(x, graphs), replicated(x, graphs), atol=1e-6)
    for variant in VARIANTS:
        model = SeriesHGNT(16, variant)
        model.train()
        prediction = model(x, graphs)
        assert prediction.shape == (8,) and torch.isfinite(prediction).all()
        prediction.square().mean().backward()
        assert model.projection[0].weight.grad is not None
        model.eval()
        with torch.no_grad():
            assert torch.equal(model(x, graphs), model(x, graphs))
    print("Controlled-series smoke and dropout-10 parity tests passed", flush=True)


def training_loss(prediction, target, loss_name):
    if loss_name == "mse":
        return F.mse_loss(prediction, target)
    if loss_name == "huber":
        return F.huber_loss(prediction, target, delta=1.0)
    return F.l1_loss(prediction, target)


def train_one(species, tissue, seed, variant, data, graphs_cpu, graph_audit, args):
    set_seed(seed)
    labels_cpu, splits_cpu, split_audit = load_tissue(
        species, tissue, data["genes"], data["chromosomes"], seed,
    )
    train_labels = labels_cpu[splits_cpu["train"]]
    train_mean = train_labels.mean().item()
    train_std = train_labels.std(unbiased=False).item()
    if not np.isfinite(train_std) or train_std <= 0:
        raise ValueError(f"{species}/{tissue}/seed={seed}: invalid training label std")
    device = torch.device(args.device)
    labels = ((labels_cpu - train_mean) / train_std).to(device)
    features = data["features"].to(device)
    graphs = {name: edges.to(device) for name, edges in graphs_cpu.items()}
    splits = {name: index.to(device) for name, index in splits_cpu.items()}
    model = SeriesHGNT(features.shape[1], variant, args.head_dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=args.lr_patience, min_lr=args.min_lr,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    best_val, best_epoch, stale, best_state = float("inf"), 0, 0, None
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            prediction = model(features, graphs)
            loss = training_loss(prediction[splits["train"]].float(),
                                 labels[splits["train"]].float(), VARIANTS[variant]["loss"])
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
            val_mse = F.mse_loss(val_prediction[splits["val"]].float(),
                                 labels[splits["val"]].float())
        val = float(val_mse)
        scheduler.step(val)
        history.append({"epoch": epoch, "train_loss": float(loss.detach()),
                        "val_mse": val, "learning_rate": optimizer.param_groups[0]["lr"]})
        if val < best_val:
            best_val, best_epoch, stale = val, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if epoch == 1 or epoch % 100 == 0:
            print(f"{species}/{tissue}/seed={seed}/{variant} epoch={epoch} "
                  f"train={float(loss):.5f} val_mse={val:.5f}", flush=True)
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
    output = args.output_dir / variant / species / tissue / f"seed_{seed}"
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(output / "history.csv", index=False)
    pd.DataFrame({"gene_id": [data["genes"][i] for i in splits_cpu["test"].tolist()],
                  "label": truth, "prediction": prediction}).to_csv(
                      output / "test_predictions.csv", index=False)
    result = {
        "variant": variant, "settings": VARIANTS[variant], "species": species,
        "tissue": tissue, "seed": seed, "metrics": metrics,
        "best_epoch": best_epoch, "epochs_ran": len(history), "best_val_mse": best_val,
        "total_seconds": time.perf_counter() - started,
        "n_parameters": sum(p.numel() for p in model.parameters()),
        "peak_gpu_allocated_gib": (
            torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else None
        ),
        "fusion_weights": F.softmax(model.fusion_logits.detach().cpu(), dim=0).tolist(),
        "split": split_audit, "graphs": graph_audit,
        "training": {
            "embedding": data["feature_path"], "embedding_frozen": True,
            "feature_width": 512, "graph_layers": 1, "graph_context": "full graph",
            "train_label_mean": train_mean, "train_label_std": train_std,
            "selection_loss": "validation standardized MSE for every variant",
            "head_dropout": args.head_dropout, "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay, "epochs": args.epochs,
            "patience": args.patience, "lr_patience": args.lr_patience,
            "min_lr": args.min_lr,
        },
    }
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    if args.save_checkpoints:
        torch.save({"state_dict": best_state, "variant": variant, "species": species,
                    "tissue": tissue, "seed": seed}, output / "best.pt")
    print(f"{species}/{tissue}/seed={seed}/{variant}: "
          f"R2={metrics['r2']:.4f} PCC={metrics['pearson_corr']:.4f} "
          f"SCC={metrics['spearman_corr']:.4f} seconds={result['total_seconds']:.1f}",
          flush=True)
    return result


def summarize(output_dir):
    rows = []
    for path in sorted(output_dir.glob("*/*/*/seed_*/result.json")):
        result = json.loads(path.read_text())
        rows.append({"variant": result["variant"], "species": result["species"],
                     "tissue": result["tissue"], "seed": result["seed"],
                     "r2": result["metrics"]["r2"],
                     "pearson": result["metrics"]["pearson_corr"],
                     "spearman": result["metrics"]["spearman_corr"],
                     "best_epoch": result["best_epoch"],
                     "epochs_ran": result["epochs_ran"],
                     "seconds": result["total_seconds"]})
    if not rows:
        return None
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "performance_by_seed.csv", index=False)
    summary = frame.groupby(["variant", "species", "tissue"], sort=False).agg(
        n_seeds=("seed", "count"),
        **{f"{metric}_{stat}": (metric, stat)
           for metric in ("r2", "pearson", "spearman")
           for stat in ("mean", "std")},
    ).reset_index()
    summary.to_csv(output_dir / "performance_mean_std.csv", index=False)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--species", nargs="+", choices=SPECIES, default=list(SPECIES))
    parser.add_argument("--tissues", nargs="+", choices=TISSUES, default=list(TISSUES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 456, 1024])
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--head_dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr_patience", type=int, default=5)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output_dir", type=Path,
                        default=HERE / "Results_LabelMeanLog2" / "HGNT_Controlled_Series")
    parser.add_argument("--save_checkpoints", action="store_true")
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()
    smoke_test()
    if args.smoke_test:
        return
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    if any(len(set(values)) != len(values) for values in
           (args.variants, args.species, args.tissues, args.seeds)):
        parser.error("Duplicate variant, species, tissue, or seed")
    torch.set_num_threads(4)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items()
              if key not in ("variants", "species", "tissues", "seeds", "smoke_test")}
    config_path = args.output_dir / "run_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(f"Configuration differs from existing experiment: {config_path}")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    for species in args.species:
        data = load_species(species)
        graphs, graph_audit = load_graphs(species, "new", data["genes"])
        for tissue in args.tissues:
            for seed in args.seeds:
                for variant in args.variants:
                    result_path = (args.output_dir / variant / species / tissue /
                                   f"seed_{seed}" / "result.json")
                    if result_path.exists():
                        print(f"Reusing {result_path}", flush=True)
                    else:
                        train_one(species, tissue, seed, variant, data,
                                  graphs, graph_audit, args)
                    summarize(args.output_dir)
    print(summarize(args.output_dir).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
