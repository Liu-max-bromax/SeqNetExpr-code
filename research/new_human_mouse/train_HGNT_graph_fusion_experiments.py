#!/usr/bin/env python3
"""Compare relation cross-attention and neighbor attention on the current task."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATv2Conv, GCNConv

from train_HGNT_new_graphs import HERE, load_task, training


RELATIONS = ("ppi", "tf")
MODELS = ("qkv_gcn", "qkv_mean", "qkv_graph_mean", "concat_mlp", "scalar_gate", "feature_gate", "relation_gate", "gatv2_global")


class GraphFusionRegressor(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout, model_name):
        super().__init__()
        if model_name not in MODELS:
            raise ValueError(model_name)
        if hidden_dim % 4:
            raise ValueError("hidden_dim must be divisible by four attention heads")
        self.model_name = model_name
        self.relations = RELATIONS
        self.seq_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU()
        )
        if model_name in ("qkv_gcn", "qkv_graph_mean", "concat_mlp", "scalar_gate", "feature_gate", "relation_gate"):
            self.convs = nn.ModuleDict({
                relation: GCNConv(hidden_dim, hidden_dim, add_self_loops=True, normalize=True)
                for relation in RELATIONS
            })
        elif model_name == "gatv2_global":
            self.convs = nn.ModuleDict({
                relation: GATv2Conv(
                    hidden_dim, hidden_dim // 4, heads=4, concat=True,
                    add_self_loops=True, dropout=0.0,
                )
                for relation in RELATIONS
            })
        else:
            self.convs = nn.ModuleDict()
        if model_name.startswith("qkv_"):
            self.query = nn.Linear(hidden_dim, hidden_dim)
            self.key = nn.Linear(hidden_dim, hidden_dim)
            self.value = nn.Linear(hidden_dim, hidden_dim)
            self.output = nn.Linear(hidden_dim, hidden_dim)
            self.type_embeddings = nn.Parameter(torch.zeros(len(RELATIONS), hidden_dim))
            self.graph_gate = nn.Linear(2 * hidden_dim, 1)
            nn.init.constant_(self.graph_gate.bias, -2.0)
            self.register_parameter("fusion_logits", None)
        elif model_name == "concat_mlp":
            self.fusion_mlp = nn.Sequential(
                nn.Linear(3 * hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.register_parameter("fusion_logits", None)
        elif model_name in ("scalar_gate", "feature_gate"):
            gate_dim = 1 if model_name == "scalar_gate" else hidden_dim
            self.gate_mlp = nn.Sequential(
                nn.Linear(2 * hidden_dim, 128), nn.GELU(), nn.Linear(128, gate_dim)
            )
            nn.init.constant_(self.gate_mlp[-1].bias, -2.0)
            self.register_parameter("fusion_logits", None)
        elif model_name == "relation_gate":
            self.relation_embeddings = nn.Parameter(torch.zeros(len(RELATIONS), hidden_dim))
            self.relation_score = nn.Sequential(
                nn.Linear(2 * hidden_dim, 128), nn.GELU(), nn.Linear(128, 1)
            )
            self.strength_gate = nn.Sequential(
                nn.Linear(2 * hidden_dim, 128), nn.GELU(), nn.Linear(128, 1)
            )
            nn.init.constant_(self.strength_gate[-1].bias, -2.0)
            self.register_parameter("fusion_logits", None)
        else:
            self.fusion_logits = nn.Parameter(torch.zeros(len(RELATIONS)))
        self.regressor = training.DeepRegressor(hidden_dim, dropout)

    @staticmethod
    def neighbor_mean(features, edge_index):
        src, dst = edge_index
        counts = torch.bincount(dst, minlength=features.shape[0])
        pooled = torch.zeros_like(features)
        pooled.index_add_(0, dst, features[src])
        pooled = pooled / counts.clamp_min(1).to(features.dtype).unsqueeze(-1)
        return pooled, (counts > 0).unsqueeze(-1)

    def forward(self, embeddings, graphs):
        sequence = self.seq_proj(embeddings)
        deltas, available = [], []
        for relation in RELATIONS:
            edge_index, edge_weight = graphs[relation]
            if self.model_name == "qkv_mean":
                graph_features, present = self.neighbor_mean(sequence, edge_index)
            else:
                present = torch.bincount(
                    edge_index[1], minlength=sequence.shape[0]
                ).gt(0).unsqueeze(-1)
                if edge_index.numel():
                    if self.model_name in ("qkv_gcn", "concat_mlp", "scalar_gate", "feature_gate", "relation_gate"):
                        graph_features = F.elu(self.convs[relation](sequence, edge_index, edge_weight))
                    else:
                        graph_features = F.elu(self.convs[relation](sequence, edge_index))
                else:
                    graph_features = torch.zeros_like(sequence)
            deltas.append((graph_features - sequence) * present)
            available.append(present)

        delta = torch.stack(deltas, dim=1)  # [nodes, relation, hidden]
        mask = torch.cat(available, dim=1)  # [nodes, relation]
        if self.model_name == "gatv2_global":
            weights = F.softmax(self.fusion_logits, dim=0).view(1, -1, 1) * mask.unsqueeze(-1)
            graph_delta = (weights * delta).sum(dim=1) / weights.sum(dim=1).clamp_min(1e-8)
            return self.regressor(sequence + graph_delta)
        if self.model_name == "concat_mlp":
            joined = torch.cat((sequence, delta[:, 0], delta[:, 1]), dim=-1)
            graph_update = self.fusion_mlp(joined) * mask.any(dim=1, keepdim=True)
            return self.regressor(sequence + graph_update)
        if self.model_name in ("scalar_gate", "feature_gate"):
            graph_delta = delta.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)
            gate = torch.sigmoid(self.gate_mlp(torch.cat((sequence, graph_delta), dim=-1)))
            return self.regressor(sequence + gate * graph_delta)
        if self.model_name == "relation_gate":
            relation_tokens = delta + self.relation_embeddings.unsqueeze(0)
            sequence_tokens = sequence.unsqueeze(1).expand_as(relation_tokens)
            scores = self.relation_score(
                torch.cat((sequence_tokens, relation_tokens), dim=-1)
            ).squeeze(-1)
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
            weights = F.softmax(scores, dim=1) * mask
            graph_delta = (weights.unsqueeze(-1) * delta).sum(dim=1)
            strength = torch.sigmoid(
                self.strength_gate(torch.cat((sequence, graph_delta), dim=-1))
            )
            return self.regressor(sequence + strength * graph_delta)

        if self.model_name == "qkv_graph_mean":
            # Average only available relation outputs; sequence + delta is the GCN output.
            graph_mean = sequence + delta.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)
            relation_tokens = torch.stack((sequence, graph_mean), dim=1)
            token_mask = torch.cat((torch.ones_like(mask[:, :1]), mask.any(dim=1, keepdim=True)), dim=1)
            has_relation = mask.any(dim=1, keepdim=True)
        else:
            relation_tokens = delta
            token_mask = mask
            has_relation = mask.any(dim=1, keepdim=True)

        nodes, relation_count, hidden = relation_tokens.shape
        heads, width = 4, hidden // 4
        relation_tokens = relation_tokens + self.type_embeddings.unsqueeze(0)
        query = self.query(sequence).reshape(nodes, heads, width)
        keys = self.key(relation_tokens).reshape(nodes, relation_count, heads, width)
        values = self.value(relation_tokens).reshape(nodes, relation_count, heads, width)
        scores = torch.einsum("nhd,nrhd->nhr", query, keys) / width**0.5
        scores = scores.masked_fill(~token_mask.unsqueeze(1), torch.finfo(scores.dtype).min)
        weights = F.softmax(scores, dim=-1) * token_mask.unsqueeze(1)
        context = torch.einsum("nhr,nrhd->nhd", weights, values).reshape(nodes, hidden)
        if self.model_name == "qkv_graph_mean":
            sequence_value = values[:, 0].reshape(nodes, hidden)
            context = self.output(context - sequence_value)
        else:
            context = self.output(context)
        gate = torch.sigmoid(self.graph_gate(torch.cat((sequence, context), dim=-1)))
        fused = sequence + gate * context * has_relation
        return self.regressor(fused)

    def fusion_weights(self):
        if self.fusion_logits is None:
            return None
        weights = F.softmax(self.fusion_logits.detach().cpu(), dim=0)
        return {relation: float(weights[i]) for i, relation in enumerate(RELATIONS)}


def smoke_test():
    for model_name in MODELS:
        model = GraphFusionRegressor(32, 32, 0.0, model_name)
        embeddings = torch.randn(5, 32)
        both = {
            "ppi": (torch.tensor([[0, 1, 2], [1, 0, 2]]), torch.ones(3)),
            "tf": (torch.tensor([[0, 3], [1, 2]]), torch.ones(2)),
        }
        for graph in (both, {**both, "tf": (torch.empty(2, 0, dtype=torch.long), torch.empty(0))}):
            output = model(embeddings, graph)
            assert output.shape == (5,) and torch.isfinite(output).all()
            output.sum().backward()
            assert any(p.grad is not None for p in model.parameters())
            model.zero_grad(set_to_none=True)
        if model_name in ("qkv_graph_mean", "concat_mlp", "scalar_gate", "feature_gate", "relation_gate"):
            empty = {relation: (torch.empty(2, 0, dtype=torch.long), torch.empty(0)) for relation in RELATIONS}
            expected = model.regressor(model.seq_proj(embeddings))
            assert torch.allclose(model(embeddings, empty), expected)
        print(f"smoke test passed: {model_name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", choices=("human", "mouse", "all"), default="all")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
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
    parser.add_argument("--output_dir", type=Path, default=HERE / "Results_HGNT_Graph_Fusion_Experiments")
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
    training.StrictGraphRegressor = GraphFusionRegressor
    training.MODEL_RELATIONS.update({model_name: RELATIONS for model_name in MODELS})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update({"context_mode": "all_graph_neighbors", "graph_visibility": "full_graph_same_in_train_val_test", "graph_layers": 1, "nt_embedding": "frozen", "edge_weights": "unit"})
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
                    result = training.train_one(data, model_name, seed, args, output)
                    result.update({"data_audit": audit, "context_mode": "all_graph_neighbors", "graph_visibility": "full_graph"})
                    result["graph_contract"].update({"edge_confidence_used": False, "model_edge_weights": "unit", "coexpression": False, "non_target_gene_context": True})
                    result_path.write_text(json.dumps(result, indent=2) + "\n")
                rows.append({"species": species, "model": model_name, "seed": seed, **result["metrics"], "best_epoch": result["best_epoch"], "total_seconds": result["total_seconds"], "n_parameters": result["n_parameters"]})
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
