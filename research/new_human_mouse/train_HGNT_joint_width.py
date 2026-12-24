#!/usr/bin/env python3
"""Capacity grid for the joint human/mouse two-graph HGNT baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from train_HGNT_joint_architecture import summarize, train_one
from train_HGNT_joint_sharing_grid import (
    JointSharingRegressor, RELATIONS, SEEDS, SPECIES, initialized, to_device_data,
)
from train_HGNT_new_graphs import HERE, load_task


GRID = {
    f"w{width}_{fusion}": (width, fusion)
    for width in (512, 768, 1024)
    for fusion in ("scalar", "vector")
}


class ScaledHead(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(width, width // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(width // 2, width // 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(width // 4, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class JointWidthRegressor(JointSharingRegressor):
    def __init__(self, input_dim, hidden_dim, dropout, spec, seed):
        if spec not in GRID or hidden_dim != GRID[spec][0]:
            raise ValueError(f"Invalid width specification: {spec}, {hidden_dim}")
        super().__init__(input_dim, hidden_dim, dropout,
                         "Pprivate__Gshared_shared", seed)
        self.spec = spec
        self.depth = 1
        self.fusion = GRID[spec][1]
        self.residual = "legacy"
        if hidden_dim != 512:
            self.heads = nn.ModuleDict({
                species: initialized(
                    lambda: ScaledHead(hidden_dim, dropout), seed + 300 + index
                ) for index, species in enumerate(SPECIES)
            })
        if self.fusion == "vector":
            self.shared_fusion_logits = nn.Parameter(
                torch.zeros(len(RELATIONS), hidden_dim)
            )

    def encode(self, embeddings, graphs, species):
        sequence = self.private_projections[species](embeddings)
        deltas, availability = [], []
        for relation in RELATIONS:
            edge_index, _ = graphs[relation]
            present = torch.bincount(
                edge_index[1], minlength=sequence.shape[0]
            ).gt(0).unsqueeze(-1)
            if edge_index.numel():
                graph_features = F.elu(self.shared_convolutions[relation](sequence, edge_index))
            else:
                graph_features = torch.zeros_like(sequence)
            deltas.append((graph_features - sequence) * present)
            availability.append(present)
        delta = torch.stack(deltas, dim=1)
        mask = torch.cat(availability, dim=1)
        weights = F.softmax(self.shared_fusion_logits, dim=0)
        if self.fusion == "scalar":
            weights = weights.view(1, len(RELATIONS), 1)
        else:
            weights = weights.unsqueeze(0)
        weights = weights * mask.unsqueeze(-1)
        graph_delta = (weights * delta).sum(dim=1) / weights.sum(dim=1).clamp_min(1e-8)
        return sequence + graph_delta


def smoke_test():
    torch.manual_seed(13)
    x = torch.randn(7, 32)
    graphs = {
        "ppi": (torch.tensor([[0, 1, 2], [1, 2, 0]]), torch.ones(3)),
        "tf": (torch.tensor([[1, 3, 4], [3, 4, 5]]), torch.ones(3)),
    }
    empty = (torch.empty((2, 0), dtype=torch.long), torch.empty(0))
    for width, fusion in GRID.values():
        if width == 512:
            continue
        model = JointWidthRegressor(32, width, 0.0, f"w{width}_{fusion}", 42)
        model.zero_grad(set_to_none=True)
        y = model(x, graphs, "human")
        assert y.shape == (7,) and torch.isfinite(y).all()
        y[:5].square().mean().backward()
        groups = model.parameter_groups()
        assert all(p.grad is None for p in groups["mouse"])
        assert any(p.grad is not None for p in groups["human"])
        assert any(p.grad is not None for p in groups["shared"])
    reference = JointSharingRegressor(32, 512, 0.0, "Pprivate__Gshared_shared", 42)
    scalar = JointWidthRegressor(32, 512, 0.0, "w512_scalar", 42)
    vector = JointWidthRegressor(32, 512, 0.0, "w512_vector", 42)
    scalar.load_state_dict(reference.state_dict())
    state = reference.state_dict()
    state["shared_fusion_logits"] = state["shared_fusion_logits"][:, None].expand(-1, 512).clone()
    vector.load_state_dict(state)
    reference.eval()
    scalar.eval()
    vector.eval()
    with torch.no_grad():
        for view in (graphs, {**graphs, "tf": empty}, {"ppi": empty, "tf": empty}):
            for species in SPECIES:
                expected = reference(x, view, species)
                assert torch.allclose(expected, scalar(x, view, species), atol=1e-6)
                assert torch.allclose(expected, vector(x, view, species), atol=1e-6)
    print("Joint width parity/gradient tests passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--specs", nargs="+", choices=GRID, default=list(GRID))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr_patience", type=int, default=5)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output_dir", type=Path,
                        default=HERE / "Results_HGNT_Joint_Width_300Epoch")
    parser.add_argument("--no_checkpoints", dest="save_checkpoints", action="store_false")
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()
    smoke_test()
    if args.smoke_test:
        return
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    if len(set(args.specs)) != len(args.specs) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Duplicate specification or seed")
    torch.set_num_threads(4)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items() if key not in ("specs", "hidden_dim")}
    config.update({"grid": GRID, "species": SPECIES, "fusion_formula": "masked_graph_delta"})
    config_path = args.output_dir / "run_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(f"Configuration differs from existing experiment: {config_path}")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    rows = []
    for seed in args.seeds:
        datasets, audits = {}, {}
        for species in SPECIES:
            data_dir = args.output_dir / f"seed_{seed}" / species / "data"
            datasets[species], audits[species] = load_task(
                species, data_dir, context_mode="all_graph_neighbors", split_seed=seed
            )
        device_data = {species: to_device_data(datasets[species], args.device)
                       for species in SPECIES}
        for spec in args.specs:
            width, fusion = GRID[spec]
            args.hidden_dim = width
            result_path = args.output_dir / spec / f"seed_{seed}" / "result.json"
            if result_path.exists():
                result = json.loads(result_path.read_text())
                print(f"Reusing {result_path}", flush=True)
            else:
                result = train_one(
                    datasets, device_data, audits, spec, seed, args,
                    model_factory=JointWidthRegressor,
                )
            for species in SPECIES:
                rows.append({
                    "spec": spec, "graph_depth": 1, "fusion": fusion,
                    "residual": "legacy", "species": species, "seed": seed,
                    **result["metrics"][species], "best_epoch": result["best_epoch"],
                    "epochs_ran": result["epochs_ran"],
                    "n_parameters": result["n_parameters"],
                    "peak_gpu_allocated_gib": result["peak_gpu_allocated_gib"],
                    "total_seconds": result["total_seconds"],
                })
            summarize(rows, args.output_dir)
    print(summarize(rows, args.output_dir).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
