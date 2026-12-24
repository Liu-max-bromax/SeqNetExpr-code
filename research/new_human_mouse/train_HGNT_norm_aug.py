#!/usr/bin/env python3
"""Controlled normalization and embedding-augmentation tests for 512-d HGNT."""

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

from train_HGNT_joint_sharing_grid import RELATIONS, SPECIES, to_device_data
from train_HGNT_joint_width import JointWidthRegressor
from train_HGNT_new_graphs import HERE, load_task, training


VARIANTS = (
    "baseline", "graph_ln", "fusion_ln", "feature_dropout", "feature_noise",
    "feature_dropout_10", "feature_dropout_20", "feature_dropout_30",
    "feature_noise_10", "feature_noise_20", "edge_dropout_10", "edge_dropout_20",
    "feature_dropout_20_edge_dropout_10",
)
MODES = ("joint", "human", "mouse")


class NormAugHGNT(JointWidthRegressor):
    def __init__(self, input_dim, dropout, seed, variant):
        if variant not in VARIANTS:
            raise ValueError(variant)
        super().__init__(input_dim, 512, dropout, "w512_scalar", seed)
        self.variant = variant
        self.graph_norms = nn.ModuleDict({
            relation: nn.LayerNorm(512) for relation in RELATIONS
        }) if variant == "graph_ln" else None
        self.fusion_norm = nn.LayerNorm(512) if variant == "fusion_ln" else None

    def graph_features(self, relation, sequence, edge_index, species):
        return F.elu(self.shared_convolutions[relation](sequence, edge_index))

    def encode(self, embeddings, graphs, species):
        sequence = self.private_projections[species](embeddings)
        if self.training and self.variant.startswith("feature_dropout"):
            rate = {
                "feature_dropout": 0.05, "feature_dropout_10": 0.10,
                "feature_dropout_20": 0.20, "feature_dropout_30": 0.30,
                "feature_dropout_20_edge_dropout_10": 0.20,
            }[self.variant]
            sequence = F.dropout(sequence, p=rate, training=True)
        elif self.training and self.variant.startswith("feature_noise"):
            scale = {
                "feature_noise": 0.05, "feature_noise_10": 0.10,
                "feature_noise_20": 0.20,
            }[self.variant]
            sequence = sequence + scale * torch.randn_like(sequence)
        deltas, availability = [], []
        for relation in RELATIONS:
            edge_index, _ = graphs[relation]
            if self.training and (self.variant.startswith("edge_dropout")
                                  or self.variant == "feature_dropout_20_edge_dropout_10"):
                rate = 0.10 if self.variant == "edge_dropout_10" else 0.20
                if self.variant == "feature_dropout_20_edge_dropout_10":
                    rate = 0.10
                keep = torch.rand(edge_index.shape[1], device=edge_index.device) >= rate
                edge_index = edge_index[:, keep]
            present = torch.bincount(
                edge_index[1], minlength=sequence.shape[0]
            ).gt(0).unsqueeze(-1)
            if edge_index.numel():
                graph = self.graph_features(relation, sequence, edge_index, species)
                if self.graph_norms is not None:
                    graph = self.graph_norms[relation](graph)
            else:
                graph = torch.zeros_like(sequence)
            deltas.append((graph - sequence) * present)
            availability.append(present)
        delta = torch.stack(deltas, dim=1)
        mask = torch.cat(availability, dim=1)
        weights = F.softmax(self.shared_fusion_logits, dim=0).view(1, len(RELATIONS), 1)
        weights = weights * mask.unsqueeze(-1)
        graph_delta = (weights * delta).sum(dim=1) / weights.sum(dim=1).clamp_min(1e-8)
        fused = sequence + graph_delta
        return self.fusion_norm(fused) if self.fusion_norm is not None else fused


def smoke_test():
    torch.manual_seed(13)
    embeddings = torch.randn(7, 32)
    edges = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    graph = {relation: (edges, torch.ones(edges.shape[1])) for relation in RELATIONS}
    empty = {relation: (torch.empty(2, 0, dtype=torch.long), torch.empty(0))
             for relation in RELATIONS}
    reference = JointWidthRegressor(32, 512, 0.0, "w512_scalar", 42)
    baseline = NormAugHGNT(32, 0.0, 42, "baseline")
    baseline.load_state_dict(reference.state_dict(), strict=True)
    reference.eval()
    baseline.eval()
    with torch.no_grad():
        for species in SPECIES:
            for view in (graph, empty):
                assert torch.allclose(
                    reference(embeddings, view, species),
                    baseline(embeddings, view, species), atol=1e-6,
                )
    for variant in VARIANTS:
        model = NormAugHGNT(32, 0.0, 42, variant)
        model.train()
        for species in SPECIES:
            model.zero_grad(set_to_none=True)
            prediction = model(embeddings, graph, species)
            assert prediction.shape == (7,) and torch.isfinite(prediction).all()
            prediction[:3].square().mean().backward()
            assert model.private_projections[species][0].weight.grad is not None
        if variant.startswith(("feature_dropout", "feature_noise", "edge_dropout")):
            model.eval()
            with torch.no_grad():
                first = model(embeddings, graph, "human")
                second = model(embeddings, graph, "human")
            assert torch.equal(first, second), variant
    print("Normalization/augmentation smoke and baseline parity tests passed", flush=True)


def train_one(mode, variant, seed, args, datasets, device_data, audits,
              model_factory=NormAugHGNT, graph_description="PPI/TF one-layer GATv2"):
    training.set_seed(seed)
    species_list = SPECIES if mode == "joint" else (mode,)
    device = torch.device(args.device)
    dims = {species: device_data[species]["embeddings"].shape[1]
            for species in species_list}
    if len(set(dims.values())) != 1:
        raise ValueError(f"NT feature dimensions differ: {dims}")
    model = model_factory(next(iter(dims.values())), args.dropout, seed, variant).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=args.lr_patience,
        min_lr=args.min_lr,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    best_val, best_epoch, stale, best_state = float("inf"), 0, 0, 0
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_losses = {}
        for species in species_list:
            data = device_data[species]
            index = data["indices"]["train"]
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=device.type == "cuda"):
                predictions = model(data["embeddings"], data["graphs"], species)
                loss = F.mse_loss(predictions[index].float(), data["labels"][index].float())
            scaler.scale(loss).backward()
            train_losses[species] = float(loss.detach())
        scaler.unscale_(optimizer)
        if mode == "joint":
            for name, parameter in model.named_parameters():
                if parameter.grad is not None and (
                    name.startswith(("shared_convolutions.", "graph_norms.", "fusion_norm."))
                    or name == "shared_fusion_logits"
                ):
                    parameter.grad.mul_(0.5)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        model.eval()
        val_losses = {}
        with torch.no_grad(), torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
        ):
            for species in species_list:
                data = device_data[species]
                index = data["indices"]["val"]
                prediction = model(data["embeddings"], data["graphs"], species)
                val_losses[species] = float(F.mse_loss(
                    prediction[index].float(), data["labels"][index].float(),
                ))
        val_mean = sum(val_losses.values()) / len(val_losses)
        scheduler.step(val_mean)
        history.append({"epoch": epoch, "val_mean_mse": val_mean,
                        "learning_rate": optimizer.param_groups[0]["lr"],
                        **{f"train_{s}_mse": train_losses[s] for s in species_list},
                        **{f"val_{s}_mse": val_losses[s] for s in species_list}})
        if val_mean < best_val:
            best_val, best_epoch, stale = val_mean, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if epoch == 1 or epoch % 25 == 0:
            print(f"{mode}/{variant}/seed={seed} epoch={epoch} val_mse={val_mean:.5f}",
                  flush=True)
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    output = args.output_dir / mode / variant / f"seed_{seed}"
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(output / "history.csv", index=False)
    metrics = {}
    with torch.no_grad(), torch.autocast(
        device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
    ):
        for species in species_list:
            data, dataset = device_data[species], datasets[species]
            index = dataset.indices["test"].numpy()
            prediction = model(data["embeddings"], data["graphs"], species)
            prediction = prediction[data["indices"]["test"]].float().cpu().numpy()
            prediction = prediction * dataset.normalization["train_std"]
            prediction = prediction + dataset.normalization["train_mean"]
            label = dataset.labels_raw[index].numpy()
            metrics[species] = training.metrics(label, prediction)
            pd.DataFrame({"gene_id": [dataset.gene_ids[i] for i in index],
                          "label": label, "prediction": prediction}).to_csv(
                              output / f"{species}_test_predictions.csv", index=False,
                          )
    result = {"mode": mode, "variant": variant, "seed": seed,
              "metrics": metrics, "best_epoch": best_epoch,
              "epochs_ran": len(history), "best_val_mse": best_val,
              "total_seconds": time.perf_counter() - started,
              "n_parameters": sum(p.numel() for p in model.parameters()),
              "peak_gpu_allocated_gib": (
                  torch.cuda.max_memory_allocated(device) / 1024**3
                  if device.type == "cuda" else None
              ),
              "training": {"hidden_dim": 512, "graph": graph_description,
                           "fusion": "scalar weighted", "nt_embedding": "frozen",
                           "graph_visibility": "full_graph_same_in_train_val_test",
                           "loss": "train-standardized expression MSE",
                           "selection": "expression validation MSE only",
                           "normalization": variant if variant.endswith("ln") else "projection LayerNorm only",
                           "augmentation": variant if variant.startswith(("feature_", "edge_")) else "none",
                           "augmentation_scope": "training forward only; feature variants affect all nodes, edge variants affect message edges",
                           "epochs": args.epochs, "patience": args.patience,
                           "learning_rate": args.learning_rate,
                           "weight_decay": args.weight_decay,
                           "dropout": args.dropout},
              "audits": {species: audits[species] for species in species_list}}
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    if args.save_checkpoints:
        torch.save({"state_dict": best_state, "variant": variant,
                    "mode": mode, "seed": seed}, output / "best.pt")
    print(f"{mode}/{variant}/seed={seed}: " + " ".join(
        f"{species}_R2={metrics[species]['r2']:.4f}" for species in species_list
    ), flush=True)
    return result


def summarize(rows, output_dir):
    completed = []
    for path in sorted(output_dir.glob("*/*/seed_*/result.json")):
        result = json.loads(path.read_text())
        for species, metrics in result["metrics"].items():
            completed.append({"mode": result["mode"], "variant": result["variant"],
                              "species": species, "seed": result["seed"], **metrics,
                              "best_epoch": result["best_epoch"],
                              "epochs_ran": result["epochs_ran"]})
    frame = pd.DataFrame(completed)
    frame.to_csv(output_dir / "performance_by_seed.csv", index=False)
    summary = frame.groupby(["mode", "variant", "species"], sort=False).agg(
        n_seeds=("seed", "count"),
        **{f"{metric}_{stat}": (metric, stat)
           for metric in ("r2", "pearson", "spearman")
           for stat in ("mean", "std")},
    ).reset_index()
    summary.to_csv(output_dir / "performance_mean_std.csv", index=False)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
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
                        default=HERE / "Results_HGNT_NormAug_512")
    parser.add_argument("--no_checkpoints", dest="save_checkpoints", action="store_false")
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()
    smoke_test()
    if args.smoke_test:
        return
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    torch.set_num_threads(4)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items() if key not in ("modes", "variants", "seeds")}
    config_path = args.output_dir / "run_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(f"Configuration differs from existing experiment: {config_path}")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    rows = []
    for mode in args.modes:
        species_list = SPECIES if mode == "joint" else (mode,)
        for seed in args.seeds:
            datasets, device_data, audits = {}, {}, {}
            for species in species_list:
                data_dir = args.output_dir / mode / f"seed_{seed}" / species / "data"
                datasets[species], audits[species] = load_task(
                    species, data_dir, context_mode="all_graph_neighbors", split_seed=seed,
                )
                device_data[species] = to_device_data(datasets[species], args.device)
            for variant in args.variants:
                result_path = args.output_dir / mode / variant / f"seed_{seed}" / "result.json"
                result = (json.loads(result_path.read_text()) if result_path.exists()
                          else train_one(mode, variant, seed, args, datasets, device_data, audits))
                for species, metrics in result["metrics"].items():
                    rows.append({"mode": mode, "variant": variant, "species": species,
                                 "seed": seed, **metrics,
                                 "best_epoch": result["best_epoch"],
                                 "epochs_ran": result["epochs_ran"]})
                summarize(rows, args.output_dir)
    print(summarize(rows, args.output_dir).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
