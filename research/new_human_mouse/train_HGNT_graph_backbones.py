#!/usr/bin/env python3
"""One-layer graph backbone comparisons on the fixed human/mouse task."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATv2Conv, GCNConv, HGTConv, RGCNConv, SAGEConv

from train_HGNT_new_graphs import HERE, load_task, training


RELATIONS = ("ppi", "tf")
DEPTH_MODELS = ("gcn_2layer_concat", "gatv2_2layer_concat")
SEPARATE_MODELS = ("graphsage_concat", "gatv2_concat") + DEPTH_MODELS
JOINT_MODELS = ("rgcn_joint", "hgt_joint")
MODELS = SEPARATE_MODELS + JOINT_MODELS
HGT_METADATA = (["gene"], [("gene", relation, "gene") for relation in RELATIONS])


class GraphBackboneRegressor(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout, model_name):
        super().__init__()
        if model_name not in MODELS:
            raise ValueError(model_name)
        if model_name in ("gatv2_concat", "gatv2_2layer_concat", "hgt_joint") and hidden_dim % 4:
            raise ValueError("hidden_dim must be divisible by four heads")
        self.model_name = model_name
        self.relations = RELATIONS
        self.seq_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU()
        )
        if model_name == "graphsage_concat":
            self.convs = nn.ModuleDict({
                relation: SAGEConv(hidden_dim, hidden_dim, aggr="mean", root_weight=True)
                for relation in RELATIONS
            })
        elif model_name == "gatv2_concat":
            self.convs = nn.ModuleDict({
                relation: GATv2Conv(
                    hidden_dim, hidden_dim // 4, heads=4, concat=True,
                    add_self_loops=True, dropout=0.0,
                )
                for relation in RELATIONS
            })
        elif model_name == "gcn_2layer_concat":
            self.convs = nn.ModuleDict({
                relation: nn.ModuleList([
                    GCNConv(hidden_dim, hidden_dim, add_self_loops=True, normalize=True)
                    for _ in range(2)
                ])
                for relation in RELATIONS
            })
        elif model_name == "gatv2_2layer_concat":
            self.convs = nn.ModuleDict({
                relation: nn.ModuleList([
                    GATv2Conv(
                        hidden_dim, hidden_dim // 4, heads=4, concat=True,
                        add_self_loops=True, dropout=0.0,
                    )
                    for _ in range(2)
                ])
                for relation in RELATIONS
            })
        elif model_name == "rgcn_joint":
            self.conv = RGCNConv(hidden_dim, hidden_dim, num_relations=2, aggr="mean")
        else:
            self.conv = HGTConv(hidden_dim, hidden_dim, metadata=HGT_METADATA, heads=4)
        fusion_input_dim = (3 if model_name in SEPARATE_MODELS else 2) * hidden_dim
        self.fusion_mlp = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.regressor = training.DeepRegressor(hidden_dim, dropout)

    def forward(self, embeddings, graphs):
        sequence = self.seq_proj(embeddings)
        availability = []
        for relation in RELATIONS:
            edge_index = graphs[relation][0]
            present = torch.bincount(
                edge_index[1], minlength=sequence.shape[0]
            ).gt(0).unsqueeze(-1)
            availability.append(present)
        any_relation = torch.stack(availability, dim=0).any(dim=0)

        if self.model_name in SEPARATE_MODELS:
            deltas = []
            for index, relation in enumerate(RELATIONS):
                edge_index = graphs[relation][0]
                if edge_index.numel():
                    if self.model_name in DEPTH_MODELS:
                        graph_features = sequence
                        for conv in self.convs[relation]:
                            graph_features = F.elu(conv(graph_features, edge_index))
                    else:
                        graph_features = F.elu(self.convs[relation](sequence, edge_index))
                else:
                    graph_features = torch.zeros_like(sequence)
                deltas.append((graph_features - sequence) * availability[index])
            joined = torch.cat((sequence, *deltas), dim=-1)
        elif self.model_name == "rgcn_joint":
            edges = [graphs[relation][0] for relation in RELATIONS]
            edge_index = torch.cat(edges, dim=1)
            edge_type = torch.cat([
                torch.full((edge.shape[1],), index, dtype=torch.long, device=edge.device)
                for index, edge in enumerate(edges)
            ])
            graph_features = F.elu(self.conv(sequence, edge_index, edge_type))
            joined = torch.cat((sequence, (graph_features - sequence) * any_relation), dim=-1)
        else:
            edge_index_dict = {
                ("gene", relation, "gene"): graphs[relation][0] for relation in RELATIONS
            }
            graph_features = self.conv({"gene": sequence}, edge_index_dict)["gene"]
            if graph_features is None:
                graph_features = sequence
            joined = torch.cat((sequence, (graph_features - sequence) * any_relation), dim=-1)

        graph_update = self.fusion_mlp(joined) * any_relation
        return self.regressor(sequence + graph_update)

    def fusion_weights(self):
        return None


def smoke_test():
    torch.manual_seed(7)
    features = torch.randn(5, 32)
    both = {
        "ppi": (torch.tensor([[0, 1, 2], [1, 0, 2]]), torch.ones(3)),
        "tf": (torch.tensor([[0, 3], [1, 2]]), torch.ones(2)),
    }
    empty_edges = (torch.empty(2, 0, dtype=torch.long), torch.empty(0))
    for model_name in MODELS:
        model = GraphBackboneRegressor(32, 32, 0.0, model_name)
        for graphs in (both, {**both, "tf": empty_edges}, {relation: empty_edges for relation in RELATIONS}):
            prediction = model(features, graphs)
            assert prediction.shape == (5,) and torch.isfinite(prediction).all(), model_name
            prediction.sum().backward()
            assert model.seq_proj[0].weight.grad is not None
            model.zero_grad(set_to_none=True)
        print(f"smoke test passed: {model_name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", choices=("human", "mouse", "all"), default="all")
    parser.add_argument("--models", nargs="+", choices=MODELS,
                        default=["graphsage_concat", "gatv2_concat", "rgcn_joint", "hgt_joint"])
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
    parser.add_argument("--output_dir", type=Path, default=HERE / "Results_HGNT_Graph_Backbones")
    parser.add_argument("--smoke_test", action="store_true")
    parser.add_argument("--no_checkpoints", action="store_true")
    args = parser.parse_args()
    smoke_test()
    if args.smoke_test:
        return
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    args.save_checkpoints = not args.no_checkpoints
    torch.set_num_threads(4)
    training.StrictGraphRegressor = GraphBackboneRegressor
    training.MODEL_RELATIONS.update({model_name: RELATIONS for model_name in MODELS})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update({
        "context_mode": "all_graph_neighbors", "graph_visibility": "full_graph_same_in_train_val_test",
        "graph_layers_by_model": {model: 2 if model in DEPTH_MODELS else 1 for model in args.models},
        "nt_embedding": "frozen", "edge_weights": "unit",
        "separate_fusion": "concat_sequence_ppi_delta_tf_delta",
        "joint_fusion": "concat_sequence_joint_graph_delta",
    })
    config_path = args.output_dir / "run_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(f"Existing experiment has different configuration: {config_path}")
    config_path.write_text(json.dumps(config, indent=2) + "\n")

    rows = []
    species_list = ("human", "mouse") if args.species == "all" else (args.species,)
    for species in species_list:
        for seed in args.seeds:
            for model_name in args.models:
                output = args.output_dir / species / model_name / f"seed_{seed}"
                result_path = output / f"seed_{seed}.json"
                if result_path.exists():
                    result = json.loads(result_path.read_text())
                    print(f"Reusing {result_path}", flush=True)
                else:
                    data, audit = load_task(species, output, context_mode="all_graph_neighbors", split_seed=seed)
                    if args.device.startswith("cuda"):
                        torch.cuda.reset_peak_memory_stats(args.device)
                    result = training.train_one(data, model_name, seed, args, output)
                    result.update({
                        "data_audit": audit, "context_mode": "all_graph_neighbors",
                        "graph_visibility": "full_graph",
                        "graph_layers": 2 if model_name in DEPTH_MODELS else 1,
                    })
                    result["graph_contract"].update({
                        "edge_confidence_used": False, "model_edge_weights": "unit",
                        "coexpression": False, "non_target_gene_context": True,
                    })
                    if args.device.startswith("cuda"):
                        result["peak_gpu_allocated_gib"] = torch.cuda.max_memory_allocated(args.device) / 1024**3
                    result_path.write_text(json.dumps(result, indent=2) + "\n")
                rows.append({
                    "species": species, "model": model_name, "seed": seed,
                    **result["metrics"], "best_epoch": result["best_epoch"],
                    "epochs_ran": result["epochs_ran"], "total_seconds": result["total_seconds"],
                    "n_parameters": result["n_parameters"],
                    "peak_gpu_allocated_gib": result.get("peak_gpu_allocated_gib"),
                })
                pd.DataFrame(rows).to_csv(args.output_dir / "performance_by_seed.csv", index=False)
                print(f"{species} {model_name} seed={seed}: R2={result['metrics']['r2']:.4f}", flush=True)
    summary = pd.DataFrame(rows).groupby(["species", "model"], sort=False).agg(
        seeds_completed=("seed", "count"),
        r2_mean=("r2", "mean"), r2_sd=("r2", "std"),
        pearson_mean=("pearson", "mean"), pearson_sd=("pearson", "std"),
        spearman_mean=("spearman", "mean"), spearman_sd=("spearman", "std"),
    ).reset_index()
    summary.to_csv(args.output_dir / "performance_mean_std.csv", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
