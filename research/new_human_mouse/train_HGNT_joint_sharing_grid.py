#!/usr/bin/env python3
"""Nine-cell human/mouse joint-training grid for projection, graph, and fusion sharing."""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATv2Conv

from train_HGNT_graph_fusion_experiments import GraphFusionRegressor
from train_HGNT_new_graphs import HERE, load_task, training


SPECIES = ("human", "mouse")
RELATIONS = ("ppi", "tf")
PROJECTION_LEVELS = ("shared", "adapter", "private")
GRAPH_FUSION_LEVELS = ("shared_shared", "shared_private", "private_private")
CELLS = {
    f"P{projection}__G{graph_fusion}": (projection, graph_fusion)
    for projection in PROJECTION_LEVELS for graph_fusion in GRAPH_FUSION_LEVELS
}
SEEDS = (42, 456, 1024)


def initialized(factory, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return factory()


def projection_factory(input_dim, hidden_dim):
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU()
    )


def convolution_factory(hidden_dim):
    return nn.ModuleDict({
        relation: GATv2Conv(
            hidden_dim, hidden_dim // 4, heads=4, concat=True,
            add_self_loops=True, dropout=0.0,
        )
        for relation in RELATIONS
    })


class ResidualAdapter(nn.Module):
    def __init__(self, hidden_dim, bottleneck):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, bottleneck),
            nn.GELU(), nn.Linear(bottleneck, hidden_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features):
        return features + self.net(features)


class JointSharingRegressor(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout, cell, seed, adapter_dim=64):
        super().__init__()
        if cell not in CELLS or hidden_dim % 4:
            raise ValueError(f"Invalid cell or hidden dimension: {cell}, {hidden_dim}")
        self.cell = cell
        self.projection_level, self.graph_fusion_level = CELLS[cell]

        projection = initialized(lambda: projection_factory(input_dim, hidden_dim), seed + 100)
        if self.projection_level == "private":
            self.shared_projection = None
            self.private_projections = nn.ModuleDict({
                species: copy.deepcopy(projection) for species in SPECIES
            })
        else:
            self.shared_projection = projection
            self.private_projections = nn.ModuleDict()
        self.adapters = nn.ModuleDict()
        if self.projection_level == "adapter":
            self.adapters = nn.ModuleDict({
                species: initialized(
                    lambda: ResidualAdapter(hidden_dim, adapter_dim), seed + 110 + index
                ) for index, species in enumerate(SPECIES)
            })

        convolutions = initialized(lambda: convolution_factory(hidden_dim), seed + 200)
        if self.graph_fusion_level == "private_private":
            self.shared_convolutions = None
            self.private_convolutions = nn.ModuleDict({
                species: copy.deepcopy(convolutions) for species in SPECIES
            })
        else:
            self.shared_convolutions = convolutions
            self.private_convolutions = nn.ModuleDict()

        if self.graph_fusion_level == "shared_shared":
            self.shared_fusion_logits = nn.Parameter(torch.zeros(len(RELATIONS)))
            self.private_fusion_logits = nn.ParameterDict()
        else:
            self.register_parameter("shared_fusion_logits", None)
            self.private_fusion_logits = nn.ParameterDict({
                species: nn.Parameter(torch.zeros(len(RELATIONS))) for species in SPECIES
            })
        self.heads = nn.ModuleDict({
            species: initialized(lambda: training.DeepRegressor(hidden_dim, dropout),
                                 seed + 300 + index)
            for index, species in enumerate(SPECIES)
        })

    def parameter_groups(self):
        groups = {"shared": [], "human": [], "mouse": []}
        for name, parameter in self.named_parameters():
            if name.startswith(("shared_projection.", "shared_convolutions.")) or name == "shared_fusion_logits":
                groups["shared"].append(parameter)
            else:
                for species in SPECIES:
                    if name.startswith((f"private_projections.{species}.",
                                        f"adapters.{species}.",
                                        f"private_convolutions.{species}.",
                                        f"private_fusion_logits.{species}",
                                        f"heads.{species}.")):
                        groups[species].append(parameter)
                        break
                else:
                    raise ValueError(f"Parameter has no sharing group: {name}")
        ids = [id(parameter) for group in groups.values() for parameter in group]
        if len(ids) != len(set(ids)) or len(ids) != len(list(self.parameters())):
            raise ValueError("Sharing groups are incomplete or overlap")
        return groups

    def fusion_weights(self):
        def weights(logits):
            values = F.softmax(logits.detach().cpu(), dim=0)
            return {relation: float(values[index]) for index, relation in enumerate(RELATIONS)}
        if self.shared_fusion_logits is not None:
            return {"shared": weights(self.shared_fusion_logits)}
        return {species: weights(self.private_fusion_logits[species]) for species in SPECIES}

    def encode(self, embeddings, graphs, species):
        if species not in SPECIES:
            raise ValueError(species)
        projection = (self.shared_projection if self.shared_projection is not None
                      else self.private_projections[species])
        sequence = projection(embeddings)
        if self.projection_level == "adapter":
            sequence = self.adapters[species](sequence)
        convolutions = (self.shared_convolutions if self.shared_convolutions is not None
                        else self.private_convolutions[species])
        logits = (self.shared_fusion_logits if self.shared_fusion_logits is not None
                  else self.private_fusion_logits[species])
        deltas, availability = [], []
        for relation in RELATIONS:
            edge_index, _ = graphs[relation]
            present = torch.bincount(edge_index[1], minlength=sequence.shape[0]).gt(0).unsqueeze(-1)
            if edge_index.numel():
                graph_features = F.elu(convolutions[relation](sequence, edge_index))
            else:
                graph_features = torch.zeros_like(sequence)
            deltas.append((graph_features - sequence) * present)
            availability.append(present)
        delta = torch.stack(deltas, dim=1)
        mask = torch.cat(availability, dim=1)
        weights = F.softmax(logits, dim=0).view(1, -1, 1) * mask.unsqueeze(-1)
        graph_delta = (weights * delta).sum(dim=1) / weights.sum(dim=1).clamp_min(1e-8)
        return sequence + graph_delta

    def forward(self, embeddings, graphs, species):
        return self.heads[species](self.encode(embeddings, graphs, species))


def smoke_test():
    torch.manual_seed(13)
    features = torch.randn(7, 32)
    graphs = {
        "ppi": (torch.tensor([[0, 1, 2], [1, 2, 0]]), torch.ones(3)),
        "tf": (torch.tensor([[1, 3, 4], [3, 4, 5]]), torch.ones(3)),
    }
    targets = torch.randn(5)
    for cell in CELLS:
        model = JointSharingRegressor(32, 32, 0.0, cell, 42, adapter_dim=8)
        groups = model.parameter_groups()
        assert len(groups["shared"]) == 0 if cell == "Pprivate__Gprivate_private" else len(groups["shared"]) > 0
        for species in SPECIES:
            model.zero_grad(set_to_none=True)
            prediction = model(features, graphs, species)
            loss = nn.functional.mse_loss(prediction[:5], targets)
            loss.backward()
            assert prediction.shape == (7,) and torch.isfinite(prediction).all()
            assert any(parameter.grad is not None for parameter in groups[species])
            assert all(parameter.grad is None for parameter in groups[
                "mouse" if species == "human" else "human"
            ])
        empty = (torch.empty((2, 0), dtype=torch.long), torch.empty(0))
        assert torch.isfinite(model(features, {"ppi": empty, "tf": empty}, "human")).all()

    # A fully private cell must have the original one-species GATv2 forward formula.
    original = GraphFusionRegressor(32, 32, 0.0, "gatv2_global")
    candidate = JointSharingRegressor(32, 32, 0.0, "Pprivate__Gprivate_private", 42)
    candidate.private_projections["human"].load_state_dict(original.seq_proj.state_dict())
    candidate.private_convolutions["human"].load_state_dict(original.convs.state_dict())
    candidate.private_fusion_logits["human"].data.copy_(original.fusion_logits.data)
    candidate.heads["human"].load_state_dict(original.regressor.state_dict())
    original.eval()
    candidate.eval()
    with torch.no_grad():
        assert torch.allclose(original(features, graphs),
                              candidate(features, graphs, "human"), atol=1e-6)
    print(f"Nine-cell sharing/gradient/parity smoke test passed: {len(CELLS)} cells", flush=True)


def to_device_data(data, device):
    return {
        "embeddings": data.embeddings.to(device),
        "labels": data.labels_normalized.to(device),
        "indices": {phase: index.to(device) for phase, index in data.indices.items()},
        "graphs": {relation: (edge_index.to(device), edge_weight.to(device))
                   for relation, (edge_index, edge_weight) in data.graph_views["train"].items()},
    }


def train_one(datasets, device_data, audits, cell, seed, args):
    training.set_seed(seed)
    device = torch.device(args.device)
    input_dims = {species: data["embeddings"].shape[1]
                  for species, data in device_data.items()}
    if len(set(input_dims.values())) != 1:
        raise ValueError(f"NT feature dimensions differ: {input_dims}")
    model = JointSharingRegressor(
        next(iter(input_dims.values())), args.hidden_dim, args.dropout,
        cell, seed, adapter_dim=args.adapter_dim,
    ).to(device)
    parameter_groups = model.parameter_groups()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay,
        betas=(0.9, 0.999),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=args.lr_patience, min_lr=args.min_lr,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    best_val, best_epoch, stale, best_state = float("inf"), 0, 0, None
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_losses = {}
        for species in SPECIES:
            data = device_data[species]
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=device.type == "cuda"):
                predictions = model(data["embeddings"], data["graphs"], species)
                loss = nn.functional.mse_loss(
                    predictions[data["indices"]["train"]].float(),
                    data["labels"][data["indices"]["train"]].float(),
                )
            scaler.scale(loss).backward()
            train_losses[species] = float(loss.detach())
        scaler.unscale_(optimizer)
        # Private parameters receive one full species loss; shared parameters
        # receive the mean of the two species gradients.
        for parameter in parameter_groups["shared"]:
            if parameter.grad is not None:
                parameter.grad.mul_(0.5)
        for group in parameter_groups.values():
            if group:
                torch.nn.utils.clip_grad_norm_(group, 1.0)
        scaler.step(optimizer)
        scaler.update()

        model.eval()
        val_losses = {}
        with torch.no_grad(), torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
        ):
            for species in SPECIES:
                data = device_data[species]
                predictions = model(data["embeddings"], data["graphs"], species)
                val_losses[species] = float(nn.functional.mse_loss(
                    predictions[data["indices"]["val"]].float(),
                    data["labels"][data["indices"]["val"]].float(),
                ))
        val_mean = sum(val_losses.values()) / len(SPECIES)
        scheduler.step(val_mean)
        history.append({
            "epoch": epoch,
            **{f"train_{species}_mse": train_losses[species] for species in SPECIES},
            **{f"val_{species}_mse": val_losses[species] for species in SPECIES},
            "val_mean_mse": val_mean, "learning_rate": optimizer.param_groups[0]["lr"],
        })
        if val_mean < best_val:
            best_val, best_epoch, stale = val_mean, epoch, 0
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
        else:
            stale += 1
        if epoch == 1 or epoch % 25 == 0:
            print(f"{cell}/seed={seed} epoch={epoch} "
                  f"human_val={val_losses['human']:.5f} "
                  f"mouse_val={val_losses['mouse']:.5f} mean={val_mean:.5f}", flush=True)
        if stale >= args.patience:
            break
    if best_state is None:
        raise RuntimeError("No joint checkpoint produced")
    model.load_state_dict(best_state)
    model.eval()
    output = args.output_dir / cell / f"seed_{seed}"
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(output / "history.csv", index=False)
    metrics = {}
    with torch.no_grad(), torch.autocast(
        device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
    ):
        for species in SPECIES:
            data = device_data[species]
            dataset = datasets[species]
            index = dataset.indices["test"].numpy()
            prediction = model(data["embeddings"], data["graphs"], species)
            prediction = prediction[data["indices"]["test"]].float().cpu().numpy()
            prediction = (prediction * dataset.normalization["train_std"]
                          + dataset.normalization["train_mean"])
            label = dataset.labels_raw[index].numpy()
            metrics[species] = training.metrics(label, prediction)
            pd.DataFrame({
                "gene_id": [dataset.gene_ids[row] for row in index],
                "label": label, "prediction": prediction,
            }).to_csv(output / f"{species}_test_predictions.csv", index=False)
    result = {
        "cell": cell, "projection_level": CELLS[cell][0],
        "graph_fusion_level": CELLS[cell][1], "seed": seed,
        "metrics": metrics, "best_epoch": best_epoch, "epochs_ran": len(history),
        "best_mean_val_mse": best_val,
        "validation_at_best": next(row for row in history if row["epoch"] == best_epoch),
        "fusion_weights": model.fusion_weights(),
        "n_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "n_shared_parameters": sum(p.numel() for p in parameter_groups["shared"]),
        "n_private_parameters": {
            species: sum(p.numel() for p in parameter_groups[species]) for species in SPECIES
        },
        "peak_gpu_allocated_gib": (
            torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else None
        ),
        "total_seconds": time.perf_counter() - started,
        "data_audit": audits,
        "training": {
            "loss": "species-specific train-normalized MSE",
            "shared_gradient": "mean of human and mouse gradients",
            "private_gradient": "full own-species gradient",
            "selection": "mean of two species validation MSE values",
            "graph_visibility": "full_graph_same_in_train_val_test",
            "nt_embedding": "frozen", "edge_weights": "unit", "coexpression": False,
            "epochs": args.epochs, "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay, "dropout": args.dropout,
            "hidden_dim": args.hidden_dim, "adapter_dim": args.adapter_dim,
            "patience": args.patience, "lr_patience": args.lr_patience,
            "min_lr": args.min_lr,
        },
    }
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    if args.save_checkpoints:
        torch.save({"state_dict": best_state, "cell": cell, "seed": seed,
                    "input_dim": next(iter(input_dims.values())),
                    "hidden_dim": args.hidden_dim, "adapter_dim": args.adapter_dim},
                   output / "best.pt")
    print(f"{cell}/seed={seed}: "
          f"human_R2={metrics['human']['r2']:.4f} "
          f"mouse_R2={metrics['mouse']['r2']:.4f}", flush=True)
    return result


def summarize(rows, output_dir):
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "performance_by_seed.csv", index=False)
    summary = frame.groupby(["cell", "projection_level", "graph_fusion_level", "species"],
                            sort=False).agg(
        n_seeds=("seed", "count"),
        **{f"{metric}_{stat}": (metric, stat)
           for metric in ("r2", "pearson", "spearman")
           for stat in ("mean", "std")},
    ).reset_index()
    summary.to_csv(output_dir / "performance_mean_std.csv", index=False)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", nargs="+", choices=CELLS, default=list(CELLS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--adapter_dim", type=int, default=64)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr_patience", type=int, default=5)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output_dir", type=Path,
                        default=HERE / "Results_HGNT_Joint_Sharing_3x3_MSE")
    parser.add_argument("--no_checkpoints", dest="save_checkpoints", action="store_false")
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()
    smoke_test()
    if args.smoke_test:
        return
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.cells)) != len(args.cells):
        parser.error("Duplicate seeds or cells")
    torch.set_num_threads(4)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items()}
    config.update({"cell_definitions": CELLS, "species": SPECIES,
                   "target_scope": "autosomal protein-coding",
                   "context_mode": "all_graph_neighbors"})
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
        for cell in args.cells:
            output = args.output_dir / cell / f"seed_{seed}"
            result_path = output / "result.json"
            if result_path.exists():
                result = json.loads(result_path.read_text())
                print(f"Reusing {result_path}", flush=True)
            else:
                result = train_one(datasets, device_data, audits, cell, seed, args)
            for species in SPECIES:
                rows.append({
                    "cell": cell, "projection_level": CELLS[cell][0],
                    "graph_fusion_level": CELLS[cell][1], "species": species,
                    "seed": seed, **result["metrics"][species],
                    "best_epoch": result["best_epoch"],
                    "epochs_ran": result["epochs_ran"],
                    "n_parameters": result["n_parameters"],
                    "n_shared_parameters": result["n_shared_parameters"],
                    "peak_gpu_allocated_gib": result["peak_gpu_allocated_gib"],
                    "total_seconds": result["total_seconds"],
                })
            summarize(rows, args.output_dir)
    expected = {(cell, seed, species)
                for cell in args.cells for seed in args.seeds for species in SPECIES}
    observed = {(row["cell"], row["seed"], row["species"]) for row in rows}
    if len(rows) != len(expected) or observed != expected:
        raise ValueError("Incomplete or duplicated sharing grid")
    print(summarize(rows, args.output_dir).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
