#!/usr/bin/env python3
"""Plant-style graph-Q/V, sequence-K fusion on human/mouse width grid."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATv2Conv

from train_HGNT_joint_sharing_grid import to_device_data
from train_HGNT_new_graphs import HERE, load_task, training
from train_HGNT_norm_aug import summarize, train_one


RELATIONS = ("ppi", "tf")


class PlantStyleQV(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout):
        super().__init__()
        if hidden_dim <= 0 or hidden_dim % 4:
            raise ValueError("hidden_dim must be a positive multiple of four")
        attention_dim = hidden_dim // 4
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
        )
        self.convolutions = nn.ModuleDict({
            relation: GATv2Conv(hidden_dim, attention_dim, heads=4, concat=True,
                                add_self_loops=True, dropout=0.0)
            for relation in RELATIONS
        })
        self.query = nn.Linear(hidden_dim, attention_dim)
        self.key = nn.Linear(hidden_dim, attention_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.head = training.DeepRegressor(hidden_dim, dropout)
        self.attention_scale = math.sqrt(attention_dim)

    def forward(self, embeddings, graphs, species):
        sequence = self.projection(embeddings)
        key = self.key(sequence)
        gated, availability = [], []
        for relation in RELATIONS:
            edge_index, _ = graphs[relation]
            present = torch.bincount(
                edge_index[1], minlength=sequence.shape[0]
            ).gt(0).unsqueeze(-1)
            graph = (F.elu(self.convolutions[relation](sequence, edge_index))
                     if edge_index.numel() else torch.zeros_like(sequence))
            score = (self.query(graph) * key).sum(dim=-1, keepdim=True)
            gate = torch.sigmoid(score / self.attention_scale)
            gated.append(self.value(graph) * gate * present)
            availability.append(present)
        any_graph = torch.stack(availability, dim=0).any(dim=0)
        fused = sequence + self.fusion_mlp(torch.cat(gated, dim=-1)) * any_graph
        return self.head(fused)


def smoke_test():
    x = torch.randn(6, 16)
    edge = torch.tensor([[0, 1, 2], [1, 2, 3]])
    graphs = {relation: (edge, torch.ones(edge.shape[1])) for relation in RELATIONS}
    empty = {relation: (torch.empty((2, 0), dtype=torch.long), torch.empty(0))
             for relation in RELATIONS}
    for width in (256, 384, 512):
        model = PlantStyleQV(16, width, 0.3)
        model.train()
        output = model(x, graphs, "human")
        assert output.shape == (6,) and torch.isfinite(output).all()
        output.square().mean().backward()
        assert all(layer.weight.grad is not None for layer in
                   (model.projection[0], model.query, model.key, model.value))
        model.eval()
        with torch.no_grad():
            assert torch.allclose(model(x, empty, "mouse"),
                                  model.head(model.projection(x)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", nargs="+", choices=("human", "mouse"),
                        default=["human", "mouse"])
    parser.add_argument("--widths", nargs="+", type=int, default=[512, 384, 256])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 456, 1024])
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr_patience", type=int, default=5)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output_dir", type=Path,
                        default=HERE / "Results_HGNT_PlantStyle_QV_Width")
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()
    smoke_test()
    if args.smoke_test:
        print("Plant-style Q/V width smoke test passed", flush=True)
        return
    if any(width <= 0 or width % 4 for width in args.widths):
        parser.error("Widths must be positive multiples of four")
    if len(set(args.widths)) != len(args.widths) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Widths and seeds must be unique")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    torch.set_num_threads(4)
    args.save_checkpoints = False
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items()
              if key not in ("modes", "widths", "seeds", "smoke_test", "hidden_dim")}
    config.update({"feature_dropout": 0.0, "fusion": "graph_QV_sequence_K_concat_MLP",
                   "graph": "PPI/TF one-layer GATv2", "head": "width-512-256-128-1",
                   "context_mode": "all_graph_neighbors",
                   "graph_visibility": "full_graph_same_in_train_val_test"})
    config_path = args.output_dir / "run_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(f"Configuration differs from existing experiment: {config_path}")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    rows = []
    for mode in args.modes:
        for seed in args.seeds:
            data_dir = args.output_dir / mode / f"seed_{seed}" / "data"
            dataset, audit = load_task(mode, data_dir, context_mode="all_graph_neighbors",
                                       split_seed=seed)
            datasets = {mode: dataset}
            audits = {mode: audit}
            device_data = {mode: to_device_data(dataset, args.device)}
            for width in args.widths:
                variant = f"qv_width_{width}"
                result_path = args.output_dir / mode / variant / f"seed_{seed}" / "result.json"
                if result_path.exists():
                    result = json.loads(result_path.read_text())
                else:
                    args.hidden_dim = width
                    factory = lambda input_dim, dropout, seed, _variant: PlantStyleQV(
                        input_dim, width, dropout)
                    result = train_one(mode, variant, seed, args, datasets, device_data,
                                       audits, model_factory=factory,
                                       graph_description="PPI/TF one-layer GATv2")
                    result["training"].update({
                        "hidden_dim": width, "fusion": "graph_QV_sequence_K_concat_MLP",
                        "augmentation": "none", "feature_dropout": 0.0,
                        "augmentation_scope": "no feature or edge augmentation",
                    })
                    result_path.write_text(json.dumps(result, indent=2) + "\n")
                metric = result["metrics"][mode]
                rows.append({"mode": mode, "variant": variant, "species": mode,
                             "seed": seed, **metric,
                             "best_epoch": result["best_epoch"],
                             "epochs_ran": result["epochs_ran"]})
                summarize(rows, args.output_dir)
                print(f"{mode} Q/V width={width} seed={seed}: R2={metric['r2']:.4f}",
                      flush=True)
    print(summarize(rows, args.output_dir).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
