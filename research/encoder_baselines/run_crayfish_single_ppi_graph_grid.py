#!/usr/bin/env python3
"""Compare single-PPI graph operators, depths, and fusions on crayfish."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATv2Conv, GCNConv, SAGEConv

from train_backbone_comparison import (
    HERE, BackboneRegressor, build_task, initialized, load_windows, summarize,
    train_run,
)
from single_ppi_qv import SinglePPIQV


OPERATORS = ("gcn", "sage", "gatv2")
FUSIONS = ("qv", "concat", "add")
SEEDS = (42, 456, 1024)


class SinglePPIGraphGridHead(SinglePPIQV):
    def __init__(self, input_dim, hidden_dim, dropout, operator, depth, fusion):
        super().__init__(input_dim, hidden_dim, dropout)
        self.operator, self.depth, self.fusion_type = operator, depth, fusion

        def convolution():
            if operator == "gcn":
                return GCNConv(hidden_dim, hidden_dim, add_self_loops=True)
            if operator == "sage":
                return SAGEConv(hidden_dim, hidden_dim, aggr="mean")
            return GATv2Conv(hidden_dim, hidden_dim // 4, heads=4, concat=True,
                             add_self_loops=True, dropout=0.0)

        if operator != "gatv2":
            self.convolution = initialized(convolution, 7231)
        if depth == 2:
            self.convolution2 = initialized(convolution, 7232)
        if fusion == "concat":
            self.fusion_mlp = initialized(
                lambda: nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim),
                                      nn.LayerNorm(hidden_dim), nn.GELU(),
                                      nn.Linear(hidden_dim, hidden_dim)), 7233)
        if fusion != "qv":
            del self.query
            del self.key
            del self.value

    def forward(self, embeddings, graphs, species=None):
        if (self.operator, self.depth, self.fusion_type) == ("gatv2", 1, "qv"):
            return super().forward(embeddings, graphs, species)
        sequence = self.projection(embeddings)
        edges, _ = graphs["ppi"]
        present = torch.bincount(edges[1], minlength=len(sequence)).gt(0).unsqueeze(-1)
        if edges.numel():
            graph = F.elu(self.convolution(sequence, edges))
            if self.depth == 2:
                graph = F.elu(self.convolution2(graph, edges))
        else:
            graph = torch.zeros_like(sequence)
        if self.fusion_type == "qv":
            gate = torch.sigmoid((self.query(graph) * self.key(sequence)).sum(-1, keepdim=True)
                                 / self.scale)
            fusion_input = self.value(graph) * gate * present
        elif self.fusion_type == "concat":
            fusion_input = torch.cat((sequence, graph * present), dim=-1)
        else:
            fusion_input = graph * present
        update = self.fusion_mlp(fusion_input)
        return self.head(sequence + update * present).reshape(-1)


class CrayfishGridRegressor(BackboneRegressor):
    def __init__(self, input_dim, dropout, seed, operator, depth, fusion):
        super().__init__(input_dim, "hgnt", dropout, seed, single_ppi=True)
        self.downstream = initialized(
            lambda: SinglePPIGraphGridHead(512, 512, dropout, operator, depth, fusion),
            seed + 202)
        self.downstream.projection = nn.Identity()


def smoke_test():
    x = torch.randn(6, 16)
    edge = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]])
    graph = {"ppi": (edge, torch.ones(edge.shape[1]))}
    reference = initialized(lambda: SinglePPIQV(16, 512, 0.3), 244)
    candidate = initialized(
        lambda: SinglePPIGraphGridHead(16, 512, 0.3, "gatv2", 1, "qv"), 244)
    reference.eval()
    candidate.eval()
    assert torch.allclose(reference(x, graph), candidate(x, graph))
    for operator in OPERATORS:
        for depth in (1, 2):
            for fusion in FUSIONS:
                head = SinglePPIGraphGridHead(16, 512, 0.3, operator, depth, fusion)
                result = head(x, graph)
                assert result.shape == (6,) and torch.isfinite(result).all()
                result.square().mean().backward()
                assert head.convolution is not None
                empty = {"ppi": (edge[:, :0], torch.ones(0))}
                assert torch.isfinite(head(x, empty)).all()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operators", nargs="+", choices=OPERATORS, default=OPERATORS)
    parser.add_argument("--depths", nargs="+", type=int, choices=(1, 2), default=(1, 2))
    parser.add_argument("--fusions", nargs="+", choices=FUSIONS, default=FUSIONS)
    parser.add_argument("--graph-modes", nargs="+",
                        choices=("hgnt", "graph_no_edges", "randomized_graph"),
                        default=["hgnt"])
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr_patience", type=int, default=5)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--features_dir", type=Path, default=HERE / "features_masked_unk_v2")
    parser.add_argument("--feature_normalization", choices=("train_zscore",), default="train_zscore")
    parser.add_argument("--output_dir", type=Path, default=HERE / "Results_Crayfish_SinglePPI_Graph_Grid")
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    smoke_test()
    if args.smoke_test:
        print("Crayfish single-PPI graph grid smoke test passed", flush=True)
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {key: getattr(args, key) for key in (
        "epochs", "learning_rate", "weight_decay", "dropout", "patience",
        "lr_patience", "min_lr", "feature_normalization")}
    config.update({"features_dir": str(args.features_dir.resolve()), "ppi_score": 700,
                   "target_scope": "RefSeq nuclear protein-coding genes",
                   "graph": "STRING 12.5 STRG0B06IKE single PPI, unweighted"})
    config_path = args.output_dir / "run_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(f"Training configuration differs from {config_path}")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    for seed in args.seeds:
        task = build_task("crayfish", seed, args.output_dir / "splits/crayfish" / f"seed_{seed}")
        cache = load_windows("reference", "crayfish", task["genes"], task["reference"],
                             args.features_dir)
        for operator in args.operators:
            for depth in args.depths:
                for fusion in args.fusions:
                    variant = f"{operator}{depth}_{fusion}"
                    factory = (lambda input_dim, mode, dropout, run_seed,
                               op=operator, n_layers=depth, merge=fusion:
                               CrayfishGridRegressor(input_dim, dropout, run_seed,
                                                    op, n_layers, merge))
                    for graph_mode in args.graph_modes:
                        train_run(args, variant, "crayfish", "expression", seed,
                                  graph_mode, task, cache, model_factory=factory,
                                  experiment_config={"graph": f"STRING PPI-only {operator} {depth} layer(s)",
                                                     "graph_fusion": fusion,
                                                     "single_ppi_graph_grid": True})
                        summarize(args.output_dir)
    summary = pd.read_csv(args.output_dir / "performance_mean_std.csv")
    print(summary.sort_values("r2_mean", ascending=False).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
