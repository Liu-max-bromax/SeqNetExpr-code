#!/usr/bin/env python3
"""Complete the missing one-/two-layer GCN/GATv2 fusion experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATv2Conv, GCNConv

from train_HGNT_graph_fusion_experiments import GraphFusionRegressor, RELATIONS
from train_HGNT_new_graphs import HERE, load_task, training


FUSION_TO_LEGACY = {
    "global_weighted": "gatv2_global",
    "qkv_separate": "qkv_gcn",
    "qkv_graph_mean": "qkv_graph_mean",
    "scalar_gate": "scalar_gate",
    "feature_gate": "feature_gate",
    "relation_gate": "relation_gate",
    "concat_mlp": "concat_mlp",
}
BACKBONES = ("gcn1", "gcn2", "gatv2_1", "gatv2_2")
ALREADY_RUN = {
    ("gcn1", fusion) for fusion in FUSION_TO_LEGACY
} | {
    ("gatv2_1", "global_weighted"),
    ("gatv2_1", "concat_mlp"),
    ("gcn2", "concat_mlp"),
    ("gatv2_2", "concat_mlp"),
}
ALL_MODEL_SPECS = {
    f"{backbone}__{fusion}": (backbone, fusion)
    for backbone in BACKBONES
    for fusion in FUSION_TO_LEGACY
}
MODEL_SPECS = {
    name: spec for name, spec in ALL_MODEL_SPECS.items()
    if spec not in ALREADY_RUN
}


class RelationConvStack(nn.Module):
    def __init__(self, backbone, hidden_dim):
        super().__init__()
        depth = 2 if backbone.endswith("2") else 1
        self.is_gcn = backbone.startswith("gcn")
        self.layers = nn.ModuleList()
        for _ in range(depth):
            if self.is_gcn:
                layer = GCNConv(hidden_dim, hidden_dim, add_self_loops=True, normalize=True)
            else:
                layer = GATv2Conv(
                    hidden_dim, hidden_dim // 4, heads=4, concat=True,
                    add_self_loops=True, dropout=0.0,
                )
            self.layers.append(layer)

    def forward(self, features, edge_index, edge_weight=None):
        for index, layer in enumerate(self.layers):
            if self.is_gcn:
                features = layer(features, edge_index, edge_weight)
            else:
                features = layer(features, edge_index)
            if index + 1 < len(self.layers):
                features = F.elu(features)
        return features


class FusionDepthRegressor(GraphFusionRegressor):
    def __init__(self, input_dim, hidden_dim, dropout, model_name):
        backbone, fusion = ALL_MODEL_SPECS[model_name]
        super().__init__(input_dim, hidden_dim, dropout, FUSION_TO_LEGACY[fusion])
        self.convs = nn.ModuleDict({
            relation: RelationConvStack(backbone, hidden_dim) for relation in RELATIONS
        })


def synthetic_graphs():
    return {
        "ppi": (torch.tensor([[0, 1, 2], [1, 0, 2]]), torch.ones(3)),
        "tf": (torch.tensor([[0, 3], [1, 2]]), torch.ones(2)),
    }


def smoke_test():
    torch.manual_seed(7)
    embeddings = torch.randn(5, 32)
    graphs = synthetic_graphs()
    empty = (torch.empty((2, 0), dtype=torch.long), torch.empty(0))
    for model_name in MODEL_SPECS:
        model = FusionDepthRegressor(32, 32, 0.0, model_name)
        for view in (graphs, {**graphs, "tf": empty}, {relation: empty for relation in RELATIONS}):
            outputs = model(embeddings, view)
            assert outputs.shape == (5,) and torch.isfinite(outputs).all(), model_name
            outputs.sum().backward()
            assert model.seq_proj[0].weight.grad is not None
            model.zero_grad(set_to_none=True)
    # The depth wrapper must leave the already-published one-layer fusion exactly unchanged.
    parity_checks = 0
    for backbone, fusion in (("gcn1", "scalar_gate"), ("gcn1", "qkv_separate"),
                             ("gatv2_1", "global_weighted")):
        name = f"{backbone}__{fusion}"
        legacy = GraphFusionRegressor(32, 32, 0.0, FUSION_TO_LEGACY[fusion])
        wrapped = FusionDepthRegressor(32, 32, 0.0, name)
        renamed = {}
        for key, value in legacy.state_dict().items():
            for relation in RELATIONS:
                prefix = f"convs.{relation}."
                if key.startswith(prefix):
                    key = f"convs.{relation}.layers.0." + key[len(prefix):]
                    break
            renamed[key] = value
        wrapped.load_state_dict(renamed, strict=True)
        assert torch.allclose(legacy(embeddings, graphs), wrapped(embeddings, graphs), atol=1e-6)
        parity_checks += 1
    print(f"smoke tests passed: {len(MODEL_SPECS)} models; one-layer parity: {parity_checks}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", choices=("human", "mouse", "all"), default="all")
    parser.add_argument("--models", nargs="+", choices=tuple(MODEL_SPECS), default=list(MODEL_SPECS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 456, 1024])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr_patience", type=int, default=5)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output_dir", type=Path, default=HERE / "Results_HGNT_Fusion_Depth_Grid")
    parser.add_argument("--smoke_test", action="store_true")
    parser.add_argument("--no_checkpoints", action="store_true")
    args = parser.parse_args()
    smoke_test()
    if args.smoke_test:
        return
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique")
    args.save_checkpoints = not args.no_checkpoints
    torch.set_num_threads(4)
    training.StrictGraphRegressor = FusionDepthRegressor
    training.MODEL_RELATIONS.update({name: RELATIONS for name in MODEL_SPECS})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update({
        "context_mode": "all_graph_neighbors", "graph_visibility": "full_graph_same_in_train_val_test",
        "nt_embedding": "frozen", "edge_weights": "unit", "already_run": sorted(map(list, ALREADY_RUN)),
    })
    config_path = args.output_dir / "run_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(f"Existing experiment has different configuration: {config_path}")
    config_path.write_text(json.dumps(config, indent=2) + "\n")

    rows = []
    species_list = ("human", "mouse") if args.species == "all" else (args.species,)
    for species in species_list:
        for seed in args.seeds:
            pending = [name for name in args.models if not (
                args.output_dir / species / name / f"seed_{seed}" / f"seed_{seed}.json"
            ).exists()]
            if pending:
                data_dir = args.output_dir / species / f"seed_{seed}" / "data"
                data, audit = load_task(
                    species, data_dir, context_mode="all_graph_neighbors", split_seed=seed
                )
            for model_name in args.models:
                backbone, fusion = MODEL_SPECS[model_name]
                output = args.output_dir / species / model_name / f"seed_{seed}"
                result_path = output / f"seed_{seed}.json"
                if result_path.exists():
                    result = json.loads(result_path.read_text())
                    print(f"Reusing {result_path}", flush=True)
                else:
                    if args.device.startswith("cuda"):
                        torch.cuda.reset_peak_memory_stats(args.device)
                    result = training.train_one(data, model_name, seed, args, output)
                    result.update({
                        "data_audit": audit, "context_mode": "all_graph_neighbors",
                        "graph_visibility": "full_graph", "backbone": backbone, "fusion": fusion,
                        "graph_layers": 2 if backbone.endswith("2") else 1,
                    })
                    result["graph_contract"].update({
                        "edge_confidence_used": False, "model_edge_weights": "unit", "coexpression": False,
                        "non_target_gene_context": True,
                    })
                    if args.device.startswith("cuda"):
                        result["peak_gpu_allocated_gib"] = torch.cuda.max_memory_allocated(args.device) / 1024**3
                    result_path.write_text(json.dumps(result, indent=2) + "\n")
                rows.append({
                    "species": species, "backbone": backbone, "fusion": fusion, "model": model_name,
                    "seed": seed, **result["metrics"], "best_epoch": result["best_epoch"],
                    "epochs_ran": result["epochs_ran"], "total_seconds": result["total_seconds"],
                    "n_parameters": result["n_parameters"],
                    "peak_gpu_allocated_gib": result.get("peak_gpu_allocated_gib"),
                })
                pd.DataFrame(rows).to_csv(args.output_dir / "performance_by_seed.csv", index=False)
                print(f"{species} {model_name} seed={seed}: R2={result['metrics']['r2']:.4f}", flush=True)
    summary = pd.DataFrame(rows).groupby(["species", "backbone", "fusion"], sort=False).agg(
        seeds_completed=("seed", "count"),
        r2_mean=("r2", "mean"), r2_sd=("r2", "std"),
        pearson_mean=("pearson", "mean"), pearson_sd=("pearson", "std"),
        spearman_mean=("spearman", "mean"), spearman_sd=("spearman", "std"),
    ).reset_index()
    summary.to_csv(args.output_dir / "performance_mean_std.csv", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
