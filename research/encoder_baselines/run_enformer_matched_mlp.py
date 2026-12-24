#!/usr/bin/env python3
"""Paired Enformer CAGE comparison with the original species-specific MLP head."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATv2Conv

from train_backbone_comparison import HERE, build_task, initialized, summarize, train_run
from run_enformer_graph import graph_features

sys.path.insert(0, str(HERE.parent / "new_human_mouse"))
from enformer import AdaptiveMLP  # noqa: E402


class MatchedEnformerMLP(nn.Module):
    def __init__(self, input_dim, mode, dropout, seed):
        super().__init__()
        if mode not in ("sequence_only", "hgnt", "randomized_graph", "graph_no_edges"):
            raise ValueError(mode)
        self.mode = mode
        self.head = initialized(lambda: AdaptiveMLP(input_dim, dropout), seed + 201)
        attention_dim = min(128, input_dim)
        self.convolutions = nn.ModuleDict({
            name: initialized(
                lambda: GATv2Conv(input_dim, input_dim, heads=1, concat=True,
                                  add_self_loops=True, dropout=0.0), seed + 301 + i)
            for i, name in enumerate(("ppi", "tf"))
        })
        self.query = initialized(lambda: nn.Linear(input_dim, attention_dim), seed + 311)
        self.key = initialized(lambda: nn.Linear(input_dim, attention_dim), seed + 312)
        self.value = initialized(lambda: nn.Linear(input_dim, input_dim), seed + 313)
        self.fusion = initialized(
            lambda: nn.Sequential(nn.Linear(2 * input_dim, input_dim), nn.LayerNorm(input_dim),
                                  nn.GELU(), nn.Linear(input_dim, input_dim)), seed + 314)
        nn.init.zeros_(self.fusion[-1].weight)
        nn.init.zeros_(self.fusion[-1].bias)
        self.scale = math.sqrt(attention_dim)

    def forward(self, windows, graphs):
        x = windows["x"]
        if self.mode == "sequence_only":
            return self.head(x)
        key = self.key(x)
        updates, has_graph = [], []
        for name in ("ppi", "tf"):
            edges = graphs[name][0]
            present = torch.bincount(edges[1], minlength=len(x)).gt(0).unsqueeze(-1)
            graph_x = (F.elu(self.convolutions[name](x, edges))
                       if edges.numel() else torch.zeros_like(x))
            gate = torch.sigmoid((self.query(graph_x) * key).sum(-1, keepdim=True) / self.scale)
            updates.append(self.value(graph_x) * gate * present)
            has_graph.append(present)
        x = x + self.fusion(torch.cat(updates, dim=-1)) * (has_graph[0] | has_graph[1])
        return self.head(x)


def smoke_test():
    for width in (43, 485):
        windows = {"x": torch.randn(6, width)}
        edge = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
        graph = {name: (edge, torch.ones(4)) for name in ("ppi", "tf")}
        empty = {name: (torch.empty((2, 0), dtype=torch.long), torch.empty(0))
                 for name in ("ppi", "tf")}
        plain = MatchedEnformerMLP(width, "sequence_only", 0.1, 42)
        linked = MatchedEnformerMLP(width, "hgnt", 0.1, 42)
        for name, value in plain.head.state_dict().items():
            assert torch.equal(value, linked.head.state_dict()[name]), (width, name)
        plain.eval()
        linked.eval()
        assert torch.allclose(plain(windows, empty), linked(windows, empty), atol=0, rtol=0)
        linked.train()
        output = linked(windows, graph)
        assert output.shape == (6,) and torch.isfinite(output).all()
        output.square().mean().backward()
        assert linked.fusion[-1].weight.grad is not None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", nargs="+", choices=("human", "mouse"), default=["human", "mouse"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 456, 1024])
    parser.add_argument("--modes", nargs="+", choices=("sequence_only", "hgnt", "randomized_graph", "graph_no_edges"),
                        default=["sequence_only", "hgnt"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr_patience", type=int, default=5)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--feature_normalization", choices=("none", "train_zscore"), default="none")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output_dir", type=Path, default=HERE / "Results_Enformer_Matched_MLP")
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    smoke_test()
    if args.smoke_test:
        print("Matched Enformer MLP smoke test passed", flush=True)
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {key: getattr(args, key) for key in (
        "species", "seeds", "epochs", "learning_rate", "weight_decay", "dropout",
        "patience", "lr_patience", "min_lr", "feature_normalization")}
    config["comparison"] = "same original AdaptiveMLP head and optimizer, with or without graph residual"
    config_path = args.output_dir / "training_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(f"Training configuration changed: {config_path}")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    for species in args.species:
        for seed in args.seeds:
            task = build_task(species, seed, args.output_dir / "splits" / species / f"seed_{seed}")
            cache = graph_features(species, task, HERE / "Results_Enformer_CAGE_Graph")
            for mode in args.modes:
                train_run(args, "enformer_matched_mlp", species, "expression", seed, mode,
                          task, cache, model_factory=MatchedEnformerMLP,
                          experiment_config={"encoder_output": "frozen species CAGE center-bin tracks",
                                             "head": "original species-specific AdaptiveMLP",
                                             "graph": "none" if mode == "sequence_only" else
                                             "empty PPI/TF" if mode == "graph_no_edges" else
                                             "randomly relabeled PPI/TF" if mode == "randomized_graph" else
                                             "audited PPI/TF one-layer one-head GATv2 residual",
                                             "training_step": "full-batch target loss over graph nodes"})
                summarize(args.output_dir)
    print("Finished matched Enformer MLP comparison", flush=True)


if __name__ == "__main__":
    main()
