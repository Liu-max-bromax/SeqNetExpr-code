#!/usr/bin/env python3
"""Controlled PlantCAD2 graph-operator/fusion experiments on current plant tasks."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATv2Conv, GCNConv, SAGEConv

from train_backbone_comparison import (
    HERE, BackboneRegressor, PlantStyleQV, WindowAggregator, build_task,
    initialized, load_windows, summarize, train_run, training,
)


SPECIES = ("zea", "sol", "ara", "sor")
VARIANTS = ("gatv2_qv", "gcn_qv", "gatv2_concat", "gcn_concat",
            "gatv2_softmax", "gcn_softmax", "gcn2_qv", "gatv22_qv",
            "sage_qv", "sage2_qv", "gcn2_concat", "gcn_gate",
            "gcn3_qv", "gcn2_softmax")


def graph_depth(operator):
    return int(operator[-1]) if operator[-1] in "23" and operator != "gatv2" else 1


def convolution(operator, width):
    if graph_depth(operator) > 1:
        base = operator[:-1]
        return GraphStack(base, width, graph_depth(operator))
    if operator == "gcn":
        return GCNConv(width, width, add_self_loops=True, normalize=True)
    if operator == "sage":
        return SAGEConv(width, width, aggr="mean", root_weight=True)
    if operator == "gatv2":
        return GATv2Conv(width, width // 4, heads=4, concat=True,
                         add_self_loops=True, dropout=0.0)
    raise ValueError(f"Unknown graph operator: {operator}")


class GraphStack(nn.Module):
    def __init__(self, operator, width, depth):
        super().__init__()
        self.layers = nn.ModuleList([convolution(operator, width) for _ in range(depth)])

    def forward(self, x, edge_index):
        for layer in self.layers[:-1]:
            x = F.elu(layer(x, edge_index))
        return self.layers[-1](x, edge_index)


class ConcatHead(nn.Module):
    def __init__(self, width, dropout, operator):
        super().__init__()
        self.convolutions = nn.ModuleDict({r: convolution(operator, width)
                                           for r in ("ppi", "tf")})
        self.fusion = nn.Sequential(nn.Linear(3 * width, width),
                                    nn.LayerNorm(width), nn.GELU(),
                                    nn.Linear(width, width))
        self.head = training.DeepRegressor(width, dropout)

    def forward(self, sequence, graphs, _species):
        updates, present = [], []
        for relation in ("ppi", "tf"):
            edges = graphs[relation][0]
            available = torch.bincount(edges[1], minlength=len(sequence)).gt(0).unsqueeze(-1)
            graph_x = F.elu(self.convolutions[relation](sequence, edges)) if edges.numel() else torch.zeros_like(sequence)
            updates.append((graph_x - sequence) * available)
            present.append(available)
        fused = sequence + self.fusion(torch.cat((sequence, *updates), dim=-1)) * (present[0] | present[1])
        return self.head(fused)


class SoftmaxHead(nn.Module):
    def __init__(self, width, dropout, operator):
        super().__init__()
        self.convolutions = nn.ModuleDict({r: convolution(operator, width)
                                           for r in ("ppi", "tf")})
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.output = nn.Sequential(nn.Linear(width, width), nn.LayerNorm(width),
                                    nn.GELU(), nn.Linear(width, width))
        self.head = training.DeepRegressor(width, dropout)
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, sequence, graphs, _species):
        deltas, available = [], []
        for relation in ("ppi", "tf"):
            edges = graphs[relation][0]
            present = torch.bincount(edges[1], minlength=len(sequence)).gt(0)
            graph_x = F.elu(self.convolutions[relation](sequence, edges)) if edges.numel() else torch.zeros_like(sequence)
            deltas.append((graph_x - sequence) * present.unsqueeze(-1))
            available.append(present)
        tokens = torch.stack((sequence, *deltas), dim=1)
        scores = (self.query(sequence).unsqueeze(1) * self.key(tokens)).sum(-1) / math.sqrt(sequence.shape[-1])
        mask = torch.stack((torch.ones_like(available[0]), *available), dim=1)
        weights = torch.softmax(scores.masked_fill(~mask, -1e4), dim=1)
        graph_update = torch.sum(self.value(tokens[:, 1:]) * weights[:, 1:].unsqueeze(-1), dim=1)
        fused = sequence + self.output(graph_update) * (available[0] | available[1]).unsqueeze(-1)
        return self.head(fused)


class GateHead(nn.Module):
    def __init__(self, width, dropout, operator):
        super().__init__()
        self.convolutions = nn.ModuleDict({r: convolution(operator, width)
                                           for r in ("ppi", "tf")})
        self.gates = nn.ModuleDict({r: nn.Linear(2 * width, 1)
                                    for r in ("ppi", "tf")})
        self.fusion = nn.Sequential(nn.Linear(2 * width, width), nn.LayerNorm(width),
                                    nn.GELU(), nn.Linear(width, width))
        self.head = training.DeepRegressor(width, dropout)

    def forward(self, sequence, graphs, _species):
        updates, present = [], []
        for relation in ("ppi", "tf"):
            edges = graphs[relation][0]
            available = torch.bincount(edges[1], minlength=len(sequence)).gt(0).unsqueeze(-1)
            graph_x = F.elu(self.convolutions[relation](sequence, edges)) if edges.numel() else torch.zeros_like(sequence)
            delta = (graph_x - sequence) * available
            gate = torch.sigmoid(self.gates[relation](torch.cat((sequence, delta), dim=-1)))
            updates.append(gate * delta)
            present.append(available)
        fused = sequence + self.fusion(torch.cat(updates, dim=-1)) * (present[0] | present[1])
        return self.head(fused)


class PlantCAD2Variant(nn.Module):
    def __init__(self, input_dim, mode, dropout, seed, variant):
        super().__init__()
        operator, fusion = variant.split("_")
        if (mode != "hgnt" or operator not in
                {"gcn", "gcn2", "gatv2", "gatv22", "sage", "sage2", "gcn3"}
                or fusion not in {"qv", "concat", "softmax", "gate"}):
            raise ValueError((mode, variant))
        self.aggregate = WindowAggregator(input_dim, seed=seed)
        if fusion == "qv":
            self.downstream = initialized(lambda: PlantStyleQV(512, 512, dropout), seed + 202)
            if operator != "gatv2":
                self.downstream.convolutions = nn.ModuleDict({
                    relation: initialized(lambda: convolution(operator, 512), seed + 303 + i)
                    for i, relation in enumerate(("ppi", "tf"))
                })
            self.downstream.projection = nn.Identity()
        elif fusion == "concat":
            self.downstream = initialized(lambda: ConcatHead(512, dropout, operator), seed + 202)
        elif fusion == "softmax":
            self.downstream = initialized(lambda: SoftmaxHead(512, dropout, operator), seed + 202)
        elif fusion == "gate":
            self.downstream = initialized(lambda: GateHead(512, dropout, operator), seed + 202)
        else:
            raise ValueError(f"Unknown fusion: {fusion}")

    def forward(self, windows, graphs):
        sequence = self.aggregate(windows["x"], windows["gene_index"],
                                  windows["region"], windows["n_genes"])
        return self.downstream(sequence, graphs, None).reshape(-1)


def smoke_test():
    torch.manual_seed(10)
    windows = {"x": torch.randn(8, 16), "gene_index": torch.tensor([0, 0, 1, 2, 2, 3, 4, 4]),
               "region": torch.tensor([0, 1, 0, 1, 2, 0, 0, 1]), "n_genes": 5}
    edge = torch.tensor([[0, 1, 2], [1, 2, 3]])
    graphs = {r: (edge, torch.ones(edge.shape[1])) for r in ("ppi", "tf")}
    for variant in VARIANTS:
        model = PlantCAD2Variant(16, "hgnt", 0.3, 42, variant)
        pred = model(windows, graphs)
        assert pred.shape == (5,) and torch.isfinite(pred).all(), variant
        pred.square().mean().backward()
        assert model.aggregate.score.weight.grad is not None, variant
        assert any(p.grad is not None for p in model.downstream.convolutions["ppi"].parameters()), variant
    original = BackboneRegressor(16, "hgnt", 0.3, 42)
    baseline = PlantCAD2Variant(16, "hgnt", 0.3, 42, "gatv2_qv")
    for name, value in original.state_dict().items():
        assert torch.equal(value, baseline.state_dict()[name]), name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", nargs="+", choices=SPECIES, default=list(SPECIES))
    parser.add_argument("--tissues", nargs="+", choices=("leaf", "root"), default=["leaf", "root"])
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS[1:]))
    parser.add_argument("--graph-modes", nargs="+",
                        choices=("hgnt", "graph_no_edges", "randomized_graph"),
                        default=["hgnt"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 456, 1024])
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr_patience", type=int, default=5)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--feature_normalization", choices=("train_zscore", "none"), default="train_zscore")
    parser.add_argument("--plant_expression_source", choices=("external",), default="external")
    parser.add_argument("--features_dir", type=Path, default=HERE / "features_masked_unk_v2")
    parser.add_argument("--output_dir", type=Path, default=HERE / "Results_PlantCAD2_Graph_Grid")
    parser.add_argument("--smoke_test", action="store_true")
    parser.add_argument("--repair_metadata", action="store_true")
    args = parser.parse_args()
    if args.repair_metadata:
        count = 0
        for path in args.output_dir.glob("plantcad2_*/*/*/hgnt/seed_*/result.json"):
            result = json.loads(path.read_text())
            variant = result["model"].removeprefix("plantcad2_")
            operator, fusion = variant.split("_")
            depth = graph_depth(operator)
            result["configuration"].update({"graph_operator": operator,
                                            "graph": f"audited PPI/TF {depth}-layer {operator}",
                                            "graph_fusion": fusion,
                                            "graph_depth": depth,
                                            "node_width": 512})
            path.write_text(json.dumps(result, indent=2) + "\n")
            count += 1
        print(f"Updated {count} generated result records", flush=True)
        return
    smoke_test()
    if args.smoke_test:
        print("PlantCAD2 graph-grid smoke test passed", flush=True)
        return
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Duplicate seeds")
    torch.set_num_threads(4)
    os.environ["PLANT_EXPRESSION_SOURCE"] = "external"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {"seeds": args.seeds, "epochs": args.epochs, "learning_rate": args.learning_rate,
              "weight_decay": args.weight_decay, "dropout": args.dropout,
              "patience": args.patience, "lr_patience": args.lr_patience,
              "feature_normalization": args.feature_normalization,
              "feature_dir": str(args.features_dir.resolve()),
              "note": "Same data/splits/head as current backbone comparison; only graph operator/fusion vary"}
    config_path = args.output_dir / "run_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(f"Configuration differs from existing run: {config_path}")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    for species in args.species:
        for seed in args.seeds:
            task = build_task(species, seed, args.output_dir / "splits" / species / f"seed_{seed}")
            cache = load_windows("plantcad2", species, task["genes"], task["reference"], args.features_dir)
            for tissue in args.tissues:
                for variant in args.variants:
                    operator, fusion = variant.split("_")
                    depth = graph_depth(operator)
                    for graph_mode in args.graph_modes:
                        train_run(args, f"plantcad2_{variant}", species, tissue,
                                  seed, graph_mode, task, cache,
                                  model_factory=lambda input_dim, _mode, dropout,
                                      model_seed, name=variant: PlantCAD2Variant(
                                          input_dim, "hgnt", dropout, model_seed, name),
                                  experiment_config={"graph_operator": operator,
                                                     "graph": f"audited PPI/TF {depth}-layer {operator}",
                                                     "graph_fusion": fusion,
                                                     "graph_depth": depth,
                                                     "node_width": 512})
                    summarize(args.output_dir)
    print("Finished PlantCAD2 graph grid", flush=True)


if __name__ == "__main__":
    main()
