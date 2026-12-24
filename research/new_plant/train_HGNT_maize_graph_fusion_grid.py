#!/usr/bin/env python3
"""Maize-only graph-operator, depth, and fusion grid on the tuned two-graph HGNT."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATv2Conv, GCNConv, SAGEConv

from train_HGNT import DeepRegressor, evaluate_regression, set_seed
from train_HGNT_two_graph_sources import (
    HERE, TwoGraphHGNT, load_graphs, load_species, load_tissue,
)


OPERATORS = ("gcn", "gatv2", "sage")
FUSIONS = ("global_weighted", "gene_gate", "concat_mlp", "qkv")
TISSUES = ("leaf", "root")
SEEDS = (42, 456, 1024)


def make_convolution(operator, hidden_dim):
    if operator == "gcn":
        return GCNConv(hidden_dim, hidden_dim, add_self_loops=True, normalize=True)
    if operator == "gatv2":
        return GATv2Conv(hidden_dim, hidden_dim // 4, heads=4, concat=True,
                         add_self_loops=True, dropout=0.0)
    if operator == "sage":
        return SAGEConv(hidden_dim, hidden_dim, aggr="mean", root_weight=True)
    raise ValueError(operator)


class MaizeGridHGNT(nn.Module):
    def __init__(self, input_dim, operator, depth, fusion, hidden_dim=512, dropout=0.3):
        super().__init__()
        if operator not in OPERATORS or depth not in (1, 2) or fusion not in FUSIONS:
            raise ValueError((operator, depth, fusion))
        if hidden_dim % 4:
            raise ValueError("hidden_dim must be divisible by four")
        self.operator = operator
        self.depth = depth
        self.fusion = fusion
        self.hidden_dim = hidden_dim
        self.head_dim = hidden_dim // 4
        self.seq_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
        )
        self.ppi_conv = make_convolution(operator, hidden_dim)
        self.tf_conv = make_convolution(operator, hidden_dim)
        if depth == 2:
            self.ppi_conv2 = make_convolution(operator, hidden_dim)
            self.tf_conv2 = make_convolution(operator, hidden_dim)
        if fusion == "global_weighted":
            self.fusion_logits = nn.Parameter(torch.zeros(2))
        elif fusion == "gene_gate":
            self.gate = nn.Sequential(
                nn.Linear(hidden_dim * 3, 128), nn.GELU(), nn.Linear(128, 2),
            )
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)
        elif fusion == "concat_mlp":
            self.fusion_mlp = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
        else:
            self.q_proj = nn.Linear(hidden_dim, hidden_dim)
            self.k_proj = nn.Linear(hidden_dim, hidden_dim)
            self.v_proj = nn.Linear(hidden_dim, hidden_dim)
            self.attention_out = nn.Linear(hidden_dim, hidden_dim)
        self.regressor = DeepRegressor(hidden_dim, dropout)

    def forward(self, x, graphs):
        sequence = self.seq_proj(x)
        ppi = F.elu(self.ppi_conv(sequence, graphs["ppi"]))
        tf = F.elu(self.tf_conv(sequence, graphs["tf"]))
        if self.depth == 2:
            ppi = F.elu(self.ppi_conv2(ppi, graphs["ppi"]))
            tf = F.elu(self.tf_conv2(tf, graphs["tf"]))
        if self.fusion == "global_weighted":
            weights = F.softmax(self.fusion_logits, dim=0)
            graph_features = weights[0] * ppi + weights[1] * tf
        elif self.fusion == "gene_gate":
            weights = F.softmax(self.gate(torch.cat((sequence, ppi, tf), dim=-1)), dim=-1)
            graph_features = weights[:, :1] * ppi + weights[:, 1:] * tf
        elif self.fusion == "concat_mlp":
            graph_features = self.fusion_mlp(torch.cat((ppi, tf), dim=-1))
        else:
            batch_size = sequence.shape[0]
            graph_tokens = torch.stack((ppi, tf), dim=1)
            query = self.q_proj(sequence).reshape(batch_size, 4, self.head_dim)
            keys = self.k_proj(graph_tokens).reshape(batch_size, 2, 4, self.head_dim).transpose(1, 2)
            values = self.v_proj(graph_tokens).reshape(batch_size, 2, 4, self.head_dim).transpose(1, 2)
            scores = torch.einsum("bhd,bhkd->bhk", query.float(), keys.float()) / math.sqrt(self.head_dim)
            attention = F.softmax(scores, dim=-1).to(values.dtype)
            context = (attention.unsqueeze(-1) * values).sum(dim=2).reshape(batch_size, self.hidden_dim)
            graph_features = self.attention_out(context)
        return self.regressor(sequence + graph_features).reshape(-1)


def smoke_test():
    set_seed(13)
    x = torch.randn(8, 16)
    edges = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    graphs = {"ppi": edges, "tf": edges.flip(0)}
    original = TwoGraphHGNT(16)
    baseline = MaizeGridHGNT(16, "gcn", 1, "global_weighted")
    baseline.load_state_dict(original.state_dict(), strict=True)
    original.eval()
    baseline.eval()
    with torch.no_grad():
        assert torch.allclose(original(x, graphs), baseline(x, graphs), atol=1e-6)
    for operator in OPERATORS:
        for depth in (1, 2):
            for fusion in FUSIONS:
                model = MaizeGridHGNT(16, operator, depth, fusion)
                model.train()
                output = model(x, graphs)
                assert output.shape == (8,) and torch.isfinite(output).all()
                output.square().mean().backward()
                assert model.seq_proj[0].weight.grad is not None
                model.eval()
                with torch.no_grad():
                    assert torch.equal(model(x, graphs), model(x, graphs))
    print("All grid variants and exact original-baseline parity passed", flush=True)


def train_one(species, tissue, seed, operator, depth, fusion, data, graphs_cpu, audit, args):
    set_seed(seed)
    labels_cpu, splits_cpu, split_audit = load_tissue(
        species, tissue, data["genes"], data["chromosomes"], seed,
    )
    device = torch.device(args.device)
    features = data["features"].to(device)
    graphs = {name: edges.to(device) for name, edges in graphs_cpu.items()}
    labels = labels_cpu.to(device)
    splits = {name: index.to(device) for name, index in splits_cpu.items()}
    model = MaizeGridHGNT(features.shape[1], operator, depth, fusion,
                          dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=args.lr_patience,
        min_lr=args.min_lr,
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
        if epoch == 1 or epoch % 100 == 0:
            print(f"{species}/{tissue}/seed={seed}/{operator}-{depth}-{fusion} "
                  f"epoch={epoch} train={float(loss):.5f} val={val:.5f}", flush=True)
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
    output = (args.output_dir / species / operator / f"{depth}layer" /
              fusion / tissue / f"seed_{seed}")
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(output / "history.csv", index=False)
    pd.DataFrame({"gene_id": [data["genes"][i] for i in splits_cpu["test"].tolist()],
                  "label": truth, "prediction": prediction}).to_csv(
                      output / "test_predictions.csv", index=False,
                  )
    result = {
        "species": species, "tissue": tissue, "seed": seed,
        "operator": operator, "depth": depth, "fusion": fusion,
        "metrics": metrics, "best_epoch": best_epoch, "epochs_ran": len(history),
        "best_val_huber": best_loss, "total_seconds": time.perf_counter() - started,
        "n_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "peak_gpu_allocated_gib": (
            torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else None
        ),
        "split": split_audit, "graphs": audit,
        "training": {
            "embedding": data["feature_path"], "embedding_frozen": True,
            "graph_visibility": "full graph in train/val/test",
            "fusion_residual": "sequence + graph_features",
            "loss": "Huber delta=1 on mean log2(TPM+1) labels",
            "optimizer": "AdamW", "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay, "dropout": args.dropout,
            "epochs": args.epochs, "patience": args.patience,
            "lr_patience": args.lr_patience, "min_lr": args.min_lr,
            "augmentation": False,
        },
    }
    if fusion == "global_weighted":
        result["fusion_weights"] = F.softmax(
            model.fusion_logits.detach().cpu(), dim=0,
        ).tolist()
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    if args.save_checkpoints:
        torch.save({"state_dict": best_state, "tissue": tissue, "seed": seed,
                    "operator": operator, "depth": depth, "fusion": fusion},
                   output / "best.pt")
    print(f"{species}/{tissue}/seed={seed}/{operator}-{depth}-{fusion}: "
          f"R2={metrics['r2']:.4f} PCC={metrics['pearson_corr']:.4f} "
          f"SCC={metrics['spearman_corr']:.4f} seconds={result['total_seconds']:.1f}",
          flush=True)
    return result


def summarize(output_dir):
    rows = []
    for path in sorted(output_dir.glob("*/*/*layer/*/*/seed_*/result.json")):
        result = json.loads(path.read_text())
        rows.append({
            "species": result["species"], "operator": result["operator"], "depth": result["depth"],
            "fusion": result["fusion"], "tissue": result["tissue"],
            "seed": result["seed"], "r2": result["metrics"]["r2"],
            "pearson": result["metrics"]["pearson_corr"],
            "spearman": result["metrics"]["spearman_corr"],
            "best_epoch": result["best_epoch"], "epochs_ran": result["epochs_ran"],
            "seconds": result["total_seconds"],
        })
    if not rows:
        return None
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "performance_by_seed.csv", index=False)
    summary = frame.groupby(["species", "operator", "depth", "fusion", "tissue"], sort=False).agg(
        n_seeds=("seed", "count"),
        **{f"{metric}_{stat}": (metric, stat)
           for metric in ("r2", "pearson", "spearman")
           for stat in ("mean", "std")},
    ).reset_index()
    summary.to_csv(output_dir / "performance_mean_std.csv", index=False)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", nargs="+", choices=("zea", "sol", "ara", "sor"),
                        default=["zea"])
    parser.add_argument("--operators", nargs="+", choices=OPERATORS, default=list(OPERATORS))
    parser.add_argument("--depths", nargs="+", type=int, choices=(1, 2), default=[1, 2])
    parser.add_argument("--fusions", nargs="+", choices=FUSIONS, default=list(FUSIONS))
    parser.add_argument("--tissues", nargs="+", choices=TISSUES, default=list(TISSUES))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--lr_patience", type=int, default=30)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output_dir", type=Path,
                        default=HERE / "Results_LabelMeanLog2" / "HGNT_Maize_TwoGraph_Grid")
    parser.add_argument("--save_checkpoints", action="store_true")
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()
    smoke_test()
    if args.smoke_test:
        return
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    if any(len(set(values)) != len(values) for values in
           (args.species, args.operators, args.depths, args.fusions, args.tissues, args.seeds)):
        parser.error("Duplicate operator, depth, fusion, tissue, or seed")
    torch.set_num_threads(4)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items()
              if key not in ("species", "operators", "depths", "fusions", "tissues", "seeds", "smoke_test")}
    config_path = args.output_dir / "run_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(f"Configuration differs from existing experiment: {config_path}")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    for species in args.species:
        data = load_species(species)
        graphs, audit = load_graphs(species, "new", data["genes"])
        for tissue in args.tissues:
            for seed in args.seeds:
                for operator in args.operators:
                    for depth in args.depths:
                        for fusion in args.fusions:
                            result_path = (args.output_dir / species / operator / f"{depth}layer" /
                                           fusion / tissue / f"seed_{seed}" / "result.json")
                            if result_path.exists():
                                print(f"Reusing {result_path}", flush=True)
                            else:
                                train_one(species, tissue, seed, operator, depth, fusion,
                                          data, graphs, audit, args)
                            summarize(args.output_dir)
    print(summarize(args.output_dir).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
