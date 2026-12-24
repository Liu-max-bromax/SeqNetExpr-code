#!/usr/bin/env python3
"""Train HGNT with sequence-query, graph-key/value relation attention."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from train_HGNT_joint_sharing_grid import to_device_data
from train_HGNT_new_graphs import HERE, load_task
from train_HGNT_norm_aug import summarize, train_one
from train_HGNT_plant_qv_width import PlantStyleQV, RELATIONS


class SequenceQuerySoftmax(PlantStyleQV):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
        super().__init__(input_dim, hidden_dim, dropout)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def attention(self, sequence, graphs):
        query = self.query(sequence)
        keys, values, availability = [], [], []
        for relation in RELATIONS:
            edge_index, _ = graphs[relation]
            present = torch.bincount(
                edge_index[1], minlength=sequence.shape[0]
            ).gt(0)
            graph = (F.elu(self.convolutions[relation](sequence, edge_index))
                     if edge_index.numel() else torch.zeros_like(sequence))
            keys.append(self.key(graph))
            values.append(self.value(graph))
            availability.append(present)
        keys = torch.stack(keys, dim=1)
        values = torch.stack(values, dim=1)
        available = torch.stack(availability, dim=1)
        scores = (query.unsqueeze(1) * keys).sum(dim=-1).float() / self.attention_scale
        weights = torch.softmax(scores.masked_fill(~available, -1e9), dim=1)
        weights = weights * available
        context = (weights.to(values.dtype).unsqueeze(-1) * values).sum(dim=1)
        return context, weights

    def forward(self, embeddings, graphs, species):
        sequence = self.projection(embeddings)
        context, weights = self.attention(sequence, graphs)
        fused = sequence + self.fusion_mlp(context) * weights.sum(dim=1, keepdim=True)
        return self.head(fused)


def smoke_test():
    torch.manual_seed(13)
    model = SequenceQuerySoftmax(16, 512, 0.3)
    x = torch.randn(7, 16)
    edges = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    empty_edge = torch.empty((2, 0), dtype=torch.long)
    graph = {name: (edges, torch.ones(edges.shape[1])) for name in RELATIONS}
    one_graph = {"ppi": graph["ppi"], "tf": (empty_edge, torch.empty(0))}
    empty_graph = {name: (empty_edge, torch.empty(0)) for name in RELATIONS}
    model.train()
    output = model(x, graph, "human")
    assert output.shape == (7,) and torch.isfinite(output).all()
    output.square().mean().backward()
    for layer in (model.projection[0], model.query, model.key, model.value,
                  model.fusion_mlp[0]):
        assert layer.weight.grad is not None
    model.eval()
    with torch.no_grad():
        sequence = model.projection(x)
        _, both = model.attention(sequence, graph)
        _, one = model.attention(sequence, one_graph)
        context, neither = model.attention(sequence, empty_graph)
        assert torch.allclose(both[1:5].sum(dim=1), torch.ones(4))
        assert torch.equal(one[1:5, 0], torch.ones(4))
        assert torch.equal(one[:, 1], torch.zeros(7))
        assert torch.equal(neither, torch.zeros_like(neither))
        assert torch.equal(context, torch.zeros_like(context))
        assert torch.allclose(model(x, empty_graph, "mouse"), model.head(sequence))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", nargs="+", choices=("human", "mouse"),
                        default=["human", "mouse"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 456, 1024])
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr_patience", type=int, default=5)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output_dir", type=Path,
                        default=HERE / "Results_HGNT_SequenceQuery_Softmax_300Epoch")
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()
    smoke_test()
    if args.smoke_test:
        print("Sequence-query softmax smoke test passed", flush=True)
        return
    if args.hidden_dim <= 0 or args.hidden_dim % 4:
        parser.error("hidden_dim must be a positive multiple of four")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    torch.set_num_threads(4)
    args.save_checkpoints = True
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items()
              if key not in ("modes", "seeds", "smoke_test")}
    config.update({"fusion": "sequence_Q_graph_KV_two_relation_softmax",
                   "feature_dropout": 0.0, "context_mode": "all_graph_neighbors",
                   "graph_visibility": "full_graph_same_in_train_val_test"})
    config_path = args.output_dir / "run_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(f"Configuration differs from existing experiment: {config_path}")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    rows = []
    for mode in args.modes:
        for seed in args.seeds:
            variant = f"sequence_query_softmax_width_{args.hidden_dim}"
            result_path = args.output_dir / mode / variant / f"seed_{seed}" / "result.json"
            if result_path.exists():
                result = json.loads(result_path.read_text())
            else:
                data_dir = args.output_dir / mode / f"seed_{seed}" / "data"
                dataset, audit = load_task(mode, data_dir, context_mode="all_graph_neighbors",
                                           split_seed=seed)
                factory = lambda input_dim, dropout, _seed, _variant: SequenceQuerySoftmax(
                    input_dim, args.hidden_dim, dropout)
                result = train_one(mode, variant, seed, args, {mode: dataset},
                                   {mode: to_device_data(dataset, args.device)},
                                   {mode: audit}, model_factory=factory,
                                   graph_description="PPI/TF one-layer GATv2")
                result["training"].update({
                    "hidden_dim": args.hidden_dim,
                    "fusion": config["fusion"],
                    "nt_embedding": "frozen", "augmentation": "none",
                    "feature_dropout": 0.0,
                })
                result_path.write_text(json.dumps(result, indent=2) + "\n")
            metric = result["metrics"][mode]
            rows.append({"mode": mode, "variant": variant, "species": mode,
                         "seed": seed, **metric, "best_epoch": result["best_epoch"],
                         "epochs_ran": result["epochs_ran"]})
            summarize(rows, args.output_dir)
            print(f"{mode}/{variant}/seed={seed}: R2={metric['r2']:.4f} "
                  f"PCC={metric['pearson']:.4f} SCC={metric['spearman']:.4f}", flush=True)
    print(summarize(rows, args.output_dir).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
