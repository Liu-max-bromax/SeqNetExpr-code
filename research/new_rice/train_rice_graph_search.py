"""Controlled graph-operator/depth/fusion search on the audited rice data."""

import argparse
import copy
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATv2Conv, GCNConv, SAGEConv

from train_rice_hgnt import (HERE, DeepRegressor, evaluate_regression, load_graph,
                             load_inputs, load_target_data, save_predictions, set_seed)


OPERATORS = ("gcn", "sage", "gatv2")
DEPTHS = (1, 2)
FUSIONS = ("qv", "scalar", "gate", "concat", "ntquery")
GRID_VARIANTS = {
    f"{operator}{depth}_{fusion}": (operator, depth, fusion)
    for operator in OPERATORS for depth in DEPTHS for fusion in FUSIONS
}
VARIANTS = {**GRID_VARIANTS, "gatv2_1_gate0": ("gatv2", 1, "gate0")}


def convolution(operator, width):
    if operator == "gcn":
        return GCNConv(width, width, add_self_loops=True, normalize=True)
    if operator == "sage":
        return SAGEConv(width, width, aggr="mean", root_weight=True)
    if operator == "gatv2":
        return GATv2Conv(width, width // 4, heads=4, concat=True,
                         add_self_loops=True, dropout=0.0)
    raise ValueError(operator)


class RiceGraphVariant(nn.Module):
    def __init__(self, input_dim, operator, depth, fusion, width=512, dropout=0.3):
        super().__init__()
        if width % 4:
            raise ValueError("width must be divisible by 4")
        self.depth, self.fusion, self.width = depth, fusion, width
        self.projection = nn.Sequential(nn.Linear(input_dim, width),
                                        nn.LayerNorm(width), nn.GELU())
        self.layers = nn.ModuleDict({name: nn.ModuleList(
            convolution(operator, width) for _ in range(depth))
            for name in ("ppi", "tf")})
        if fusion == "qv":
            self.query = nn.Linear(width, width // 4)
            self.key = nn.Linear(width, width // 4)
            self.value = nn.Linear(width, width)
            self.fusion_mlp = nn.Sequential(
                nn.Linear(2 * width, width), nn.LayerNorm(width), nn.GELU(),
                nn.Linear(width, width))
        elif fusion == "scalar":
            self.fusion_logits = nn.Parameter(torch.zeros(2))
        elif fusion in ("gate", "gate0"):
            self.gate = nn.Sequential(nn.Linear(3 * width, 128), nn.GELU(),
                                      nn.Linear(128, 2))
            if fusion == "gate0":
                nn.init.zeros_(self.gate[-1].weight)
                nn.init.zeros_(self.gate[-1].bias)
        elif fusion == "concat":
            self.fusion_mlp = nn.Sequential(
                nn.Linear(2 * width, width), nn.LayerNorm(width), nn.GELU(),
                nn.Linear(width, width))
        elif fusion == "ntquery":
            self.query = nn.Linear(width, width)
            self.key = nn.Linear(width, width)
            self.value = nn.Linear(width, width)
            self.out = nn.Linear(width, width)
        else:
            raise ValueError(fusion)
        self.head = DeepRegressor(width, dropout)

    def forward(self, embeddings, graphs):
        sequence = self.projection(embeddings)
        graph_outputs, available = [], []
        for name in ("ppi", "tf"):
            edges = graphs[name]
            present = torch.bincount(edges[1], minlength=sequence.shape[0]).gt(0)
            graph = sequence
            for conv in self.layers[name]:
                graph = F.elu(conv(graph, edges))
            graph_outputs.append(graph)
            available.append(present)
        ppi, tf = graph_outputs
        mask = torch.stack(available, dim=1)
        any_graph = mask.any(dim=1, keepdim=True)
        if self.fusion == "qv":
            key = self.key(sequence)
            gated = []
            for graph, present in zip(graph_outputs, available):
                score = (self.query(graph) * key).sum(-1, keepdim=True) / math.sqrt(key.shape[-1])
                gated.append(self.value(graph) * torch.sigmoid(score) * present.unsqueeze(-1))
            delta = self.fusion_mlp(torch.cat(gated, dim=-1)) * any_graph
        elif self.fusion == "scalar":
            weights = F.softmax(self.fusion_logits, dim=0).view(1, 2, 1)
            weights = weights * mask.unsqueeze(-1)
            deltas = torch.stack((ppi - sequence, tf - sequence), dim=1)
            delta = (weights * deltas).sum(1) / weights.sum(1).clamp_min(1e-8)
        elif self.fusion in ("gate", "gate0"):
            logits = self.gate(torch.cat((sequence, ppi, tf), dim=-1))
            logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
            weights = F.softmax(logits, dim=-1) * mask
            delta = (weights[:, :1] * (ppi - sequence) +
                     weights[:, 1:] * (tf - sequence))
        elif self.fusion == "concat":
            graph = torch.cat((ppi * available[0].unsqueeze(-1),
                               tf * available[1].unsqueeze(-1)), dim=-1)
            delta = self.fusion_mlp(graph) * any_graph
        else:
            tokens = torch.stack((ppi, tf), dim=1)
            query = self.query(sequence).reshape(-1, 4, self.width // 4)
            keys = self.key(tokens).reshape(-1, 2, 4, self.width // 4).transpose(1, 2)
            values = self.value(tokens).reshape(-1, 2, 4, self.width // 4).transpose(1, 2)
            scores = (query.unsqueeze(2).float() * keys.float()).sum(-1) / math.sqrt(self.width // 4)
            scores = scores.masked_fill(~mask[:, None, :], torch.finfo(scores.dtype).min)
            attention = F.softmax(scores, dim=-1).to(values.dtype) * mask[:, None, :]
            context = (attention.unsqueeze(-1) * values).sum(2).reshape(-1, self.width)
            delta = self.out(context) * any_graph
        return self.head(sequence + delta).reshape(-1)


def train_one(variant, tissue, seed, genes, x_cpu, graphs_cpu, args):
    output = args.output_dir / variant / tissue / f"seed_{seed}"
    result_file = output / "result.json"
    if result_file.exists() and not args.overwrite:
        print(f"Skip completed: {result_file}", flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    operator, depth, fusion = VARIANTS[variant]
    gene_index = {gene: i for i, gene in enumerate(genes)}
    labels_cpu, splits_cpu, chroms = load_target_data(tissue, seed, gene_index)
    train_labels = labels_cpu[splits_cpu["train"]]
    mean, std = train_labels.mean().item(), train_labels.std(unbiased=False).item()
    if not np.isfinite(std) or std <= 0:
        raise ValueError("Invalid train-label standard deviation")
    device = torch.device(args.device)
    x = x_cpu.to(device)
    graphs = {key: value.to(device) for key, value in graphs_cpu.items()}
    y = ((labels_cpu - mean) / std).to(device)
    splits = {key: value.to(device) for key, value in splits_cpu.items()}
    model = RiceGraphVariant(x.shape[1], operator, depth, fusion,
                             args.hidden_dim, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=args.lr_patience, min_lr=args.min_lr)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_loss, best_epoch, stale, best_state = float("inf"), 0, 0, None
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            prediction = model(x, graphs)
            loss = F.mse_loss(prediction[splits["train"]].float(), y[splits["train"]])
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        model.eval()
        with torch.no_grad(), torch.autocast(device_type=device.type,
                                             dtype=torch.float16, enabled=device.type == "cuda"):
            val_loss = F.mse_loss(model(x, graphs)[splits["val"]].float(),
                                  y[splits["val"]])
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
            print(f"{variant}/{tissue}/seed={seed} epoch={epoch} "
                  f"train={float(loss):.5f} val={val:.5f}", flush=True)
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad(), torch.autocast(device_type=device.type,
                                         dtype=torch.float16, enabled=device.type == "cuda"):
        prediction = model(x, graphs)[splits["test"]].float().cpu().numpy() * std + mean
    truth = labels_cpu[splits_cpu["test"]].numpy()
    metrics = evaluate_regression(truth, prediction)
    save_predictions(output / "test_predictions.csv", genes,
                     splits_cpu["test"].tolist(), truth, prediction)
    with (output / "history.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=history[0])
        writer.writeheader()
        writer.writerows(history)
    result = {"variant": variant, "tissue": tissue, "seed": seed,
              "operator": operator, "depth": depth, "fusion": fusion,
              "metrics": metrics, "best_val_mse": best_loss, "best_epoch": best_epoch,
              "epochs_ran": len(history), "seconds": time.perf_counter() - started,
              "n_parameters": sum(p.numel() for p in model.parameters()),
              "train_mean": mean, "train_std": std,
              "target_counts": {key: len(value) for key, value in splits.items()},
              "chromosomes": {key: sorted(value, key=int) for key, value in chroms.items()},
              "training": {"epochs": args.epochs, "patience": args.patience,
                           "learning_rate": args.learning_rate,
                           "weight_decay": args.weight_decay,
                           "dropout": args.dropout, "hidden_dim": args.hidden_dim,
                           "loss": "MSE on train-standardized labels",
                           "graph_visibility": "full prior graph; targets split by chromosome"}}
    temp = result_file.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2))
    temp.replace(result_file)
    print(f"DONE {variant}/{tissue}/seed={seed}: R2={metrics['r2']:.4f} "
          f"PCC={metrics['pearson_corr']:.4f} SCC={metrics['spearman_corr']:.4f} "
          f"best_val={best_loss:.5f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", choices=tuple(VARIANTS),
                        default=list(GRID_VARIANTS))
    parser.add_argument("--tissues", nargs="+", choices=("leaf", "root"),
                        default=["leaf", "root"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--lr-patience", type=int, default=5)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", type=Path, default=HERE / "Results_Rice_Graph_Search")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    genes, features = load_inputs(HERE / "prepared/embeddings/rice_agro_embeddings.pt")
    index = {gene: i for i, gene in enumerate(genes)}
    graphs = {"ppi": load_graph(HERE / "prepared/string700_gene_edges.tsv", index, True),
              "tf": load_graph(HERE / "prepared/plantregmap_tf_target_edges.tsv", index, False)}
    for variant in args.variants:
        for tissue in args.tissues:
            for seed in args.seeds:
                train_one(variant, tissue, seed, genes, features, graphs, args)


if __name__ == "__main__":
    main()
