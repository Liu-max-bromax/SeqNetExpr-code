#!/usr/bin/env python3
"""Controlled residual, graph-depth, and fusion tests for joint human/mouse HGNT."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATv2Conv

from train_HGNT_joint_sharing_grid import (
    JointSharingRegressor, RELATIONS, ResidualAdapter, SEEDS, SPECIES,
    initialized, to_device_data,
)
from train_HGNT_fusion_depth_grid import FusionDepthRegressor
from train_HGNT_new_graphs import HERE, load_task, training


SPECS = {
    "legacy_gat1_global": (1, "global", "legacy"),
    "residual_gat1_global": (1, "global", "explicit"),
    "residual_gat2_global": (2, "global", "explicit"),
    "residual_gat1_concat": (1, "concat", "explicit"),
    "residual_gat2_concat": (2, "concat", "explicit"),
    "residual_gat1_gate": (1, "gate", "explicit"),
    "residual_gat2_gate": (2, "gate", "explicit"),
    "residual_gat1_qkv": (1, "qkv", "explicit"),
    "scaled_gat1_global": (1, "global", "scaled"),
    "scaled_gat2_global": (2, "global", "scaled"),
    "scaled_gat1_concat": (1, "concat", "scaled"),
    "scaled_gat2_concat": (2, "concat", "scaled"),
    "scaled_gat1_gate": (1, "gate", "scaled"),
    "scaled_gat2_gate": (2, "gate", "scaled"),
    "native_gat2_global": (2, "global", "native"),
    "native_gat1_concat": (1, "concat", "native"),
    "native_gat2_concat": (2, "concat", "native"),
    "native_gat1_gate": (1, "gate", "native"),
    "native_gat2_gate": (2, "gate", "native"),
    "native_gat1_qkv": (1, "qkv", "native"),
    "native_gat2_qkv": (2, "qkv", "native"),
    "calib_bypass": (1, "global", "calib_bypass"),
    "calib_adapter": (1, "global", "calib_adapter"),
    "calib_both": (1, "global", "calib_both"),
}


class JointArchitectureRegressor(JointSharingRegressor):
    def __init__(self, input_dim, hidden_dim, dropout, spec, seed):
        if spec not in SPECS:
            raise ValueError(spec)
        super().__init__(input_dim, hidden_dim, dropout,
                         "Pprivate__Gshared_shared", seed)
        self.spec = spec
        self.depth, self.fusion, self.residual = SPECS[spec]
        if self.residual in ("calib_bypass", "calib_both"):
            self.sequence_bypass = nn.ParameterDict({
                species: nn.Parameter(torch.zeros(())) for species in SPECIES
            })
        if self.residual in ("calib_adapter", "calib_both"):
            self.graph_adapters = nn.ModuleDict({
                species: nn.ModuleDict({
                    relation: initialized(
                        lambda: ResidualAdapter(hidden_dim, 32),
                        seed + 400 + species_index * len(RELATIONS) + relation_index,
                    )
                    for relation_index, relation in enumerate(RELATIONS)
                })
                for species_index, species in enumerate(SPECIES)
            })
        if self.fusion != "global":
            self.shared_fusion_logits = None
        if self.residual == "scaled":
            self.graph_gain_logit = nn.Parameter(torch.zeros(()))
        self.second_convolutions = nn.ModuleDict()
        if self.depth == 2:
            self.second_convolutions = initialized(lambda: nn.ModuleDict({
                relation: GATv2Conv(
                    hidden_dim, hidden_dim // 4, heads=4, concat=True,
                    add_self_loops=True, dropout=0.0,
                ) for relation in RELATIONS
            }), seed + 210)
        if self.fusion == "concat":
            self.fusion_mlp = initialized(lambda: nn.Sequential(
                nn.Linear(3 * hidden_dim, hidden_dim), nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            ), seed + 220)
        elif self.fusion == "gate":
            self.gate_mlp = initialized(lambda: nn.Sequential(
                nn.Linear(2 * hidden_dim, 128), nn.GELU(), nn.Linear(128, 1),
            ), seed + 230)
            if self.residual == "native":
                nn.init.constant_(self.gate_mlp[-1].bias, -2.0)
        elif self.fusion == "qkv":
            self.query = initialized(lambda: nn.Linear(hidden_dim, hidden_dim), seed + 240)
            self.key = initialized(lambda: nn.Linear(hidden_dim, hidden_dim), seed + 241)
            self.value = initialized(lambda: nn.Linear(hidden_dim, hidden_dim), seed + 242)
            self.output = initialized(lambda: nn.Linear(hidden_dim, hidden_dim), seed + 243)
            self.type_embeddings = nn.Parameter(torch.zeros(len(RELATIONS), hidden_dim))
            if self.residual == "native":
                self.graph_gate = initialized(
                    lambda: nn.Linear(2 * hidden_dim, 1), seed + 244
                )
                nn.init.constant_(self.graph_gate.bias, -2.0)
            else:
                self.strength_gate = initialized(
                    lambda: nn.Linear(2 * hidden_dim, 1), seed + 244
                )
                nn.init.constant_(self.strength_gate.bias, -2.0)

    def parameter_groups(self):
        groups = {"shared": [], "human": [], "mouse": []}
        shared_prefixes = (
            "shared_convolutions.", "second_convolutions.", "fusion_mlp.",
            "gate_mlp.", "query.", "key.", "value.", "output.",
            "strength_gate.", "graph_gate.",
        )
        for name, parameter in self.named_parameters():
            if name in ("shared_fusion_logits", "type_embeddings", "graph_gain_logit") or name.startswith(shared_prefixes):
                groups["shared"].append(parameter)
            elif name.startswith(("private_projections.human.", "heads.human.")):
                groups["human"].append(parameter)
            elif name.startswith(("private_projections.mouse.", "heads.mouse.")):
                groups["mouse"].append(parameter)
            elif name.startswith(("sequence_bypass.human", "graph_adapters.human.")):
                groups["human"].append(parameter)
            elif name.startswith(("sequence_bypass.mouse", "graph_adapters.mouse.")):
                groups["mouse"].append(parameter)
            else:
                raise ValueError(f"Unassigned parameter: {name}")
        assert sum(map(len, groups.values())) == len(list(self.parameters()))
        return groups

    def encode(self, embeddings, graphs, species):
        sequence = self.private_projections[species](embeddings)
        features, present = [], []
        for relation in RELATIONS:
            edge_index, _ = graphs[relation]
            has_neighbor = torch.bincount(
                edge_index[1], minlength=sequence.shape[0]
            ).gt(0).unsqueeze(-1)
            if edge_index.numel():
                graph = F.elu(self.shared_convolutions[relation](sequence, edge_index))
                if self.depth == 2:
                    graph = F.elu(self.second_convolutions[relation](graph, edge_index))
                if hasattr(self, "graph_adapters"):
                    graph = self.graph_adapters[species][relation](graph)
            else:
                graph = torch.zeros_like(sequence)
            features.append(graph * has_neighbor)
            present.append(has_neighbor)
        mask = torch.cat(present, dim=1)
        has_any = mask.any(dim=1, keepdim=True)
        graph_features = torch.stack(features, dim=1)
        delta = (graph_features - sequence.unsqueeze(1)) * mask.unsqueeze(-1)
        if self.residual == "native" and self.fusion == "concat":
            update = self.fusion_mlp(torch.cat((sequence, delta[:, 0], delta[:, 1]), dim=-1))
            return sequence + update * has_any
        if self.residual == "native" and self.fusion == "gate":
            graph_delta = delta.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)
            gate = torch.sigmoid(self.gate_mlp(torch.cat((sequence, graph_delta), dim=-1)))
            return sequence + gate * graph_delta
        if self.residual == "native" and self.fusion == "qkv":
            relation_tokens = delta + self.type_embeddings.unsqueeze(0)
            nodes, relation_count, hidden_dim = relation_tokens.shape
            heads, width = 4, hidden_dim // 4
            query = self.query(sequence).reshape(nodes, heads, width)
            keys = self.key(relation_tokens).reshape(nodes, relation_count, heads, width)
            values = self.value(relation_tokens).reshape(nodes, relation_count, heads, width)
            scores = torch.einsum("nhd,nrhd->nhr", query, keys) / math.sqrt(width)
            scores = scores.masked_fill(~mask.unsqueeze(1), torch.finfo(scores.dtype).min)
            weights = F.softmax(scores, dim=-1) * mask.unsqueeze(1)
            context = torch.einsum("nhr,nrhd->nhd", weights, values).reshape(nodes, hidden_dim)
            context = self.output(context)
            gate = torch.sigmoid(self.graph_gate(torch.cat((sequence, context), dim=-1)))
            return sequence + gate * context * has_any
        if self.fusion == "global":
            weights = F.softmax(self.shared_fusion_logits, dim=0).view(1, -1, 1)
            weights = weights * mask.unsqueeze(-1)
            fused = (weights * graph_features).sum(dim=1) / weights.sum(dim=1).clamp_min(1e-8)
            if self.residual in ("legacy", "native", "calib_bypass", "calib_adapter", "calib_both"):
                base = torch.where(has_any, fused, sequence)
                if hasattr(self, "sequence_bypass"):
                    base = base + self.sequence_bypass[species] * sequence * has_any
                return base
            gain = torch.sigmoid(self.graph_gain_logit) if self.residual == "scaled" else 1.0
            return sequence + gain * fused * has_any
        if self.fusion == "concat":
            joined = torch.cat((sequence, *features), dim=-1)
            update = self.fusion_mlp(joined)
            gain = torch.sigmoid(self.graph_gain_logit) if self.residual == "scaled" else 1.0
            return sequence + gain * update * has_any
        if self.fusion == "gate":
            scores = torch.stack([
                self.gate_mlp(torch.cat((sequence, graph), dim=-1)).squeeze(-1)
                for graph in features
            ], dim=1)
            scores = scores.masked_fill(~mask, -1e4)
            weights = F.softmax(scores, dim=1) * mask
            update = (weights.unsqueeze(-1) * graph_features).sum(dim=1)
            gain = torch.sigmoid(self.graph_gain_logit) if self.residual == "scaled" else 1.0
            return sequence + gain * update * has_any
        relation_tokens = graph_features + self.type_embeddings.unsqueeze(0)
        nodes, _, hidden_dim = relation_tokens.shape
        heads, width = 4, hidden_dim // 4
        q = self.query(sequence).reshape(nodes, heads, width)
        k = self.key(relation_tokens).reshape(nodes, len(RELATIONS), heads, width)
        v = self.value(relation_tokens).reshape(nodes, len(RELATIONS), heads, width)
        scores = torch.einsum("nhd,nrhd->nhr", q, k) / math.sqrt(width)
        scores = scores.masked_fill(~mask.unsqueeze(1), -1e4)
        weights = F.softmax(scores, dim=-1) * mask.unsqueeze(1)
        context = torch.einsum("nhr,nrhd->nhd", weights, v).reshape(nodes, hidden_dim)
        context = self.output(context)
        strength = torch.sigmoid(self.strength_gate(torch.cat((sequence, context), dim=-1)))
        return sequence + strength * context * has_any


def smoke_test():
    torch.manual_seed(13)
    x = torch.randn(7, 32)
    graphs = {
        "ppi": (torch.tensor([[0, 1, 2], [1, 2, 0]]), torch.ones(3)),
        "tf": (torch.tensor([[1, 3, 4], [3, 4, 5]]), torch.ones(3)),
    }
    empty = {relation: (torch.empty(2, 0, dtype=torch.long), torch.empty(0))
             for relation in RELATIONS}
    for spec in SPECS:
        model = JointArchitectureRegressor(32, 32, 0.0, spec, 42)
        for species in SPECIES:
            model.zero_grad(set_to_none=True)
            y = model(x, graphs, species)
            assert y.shape == (7,) and torch.isfinite(y).all()
            y[:5].square().mean().backward()
            groups = model.parameter_groups()
            assert all(p.grad is None for p in groups["mouse" if species == "human" else "human"])
            assert any(p.grad is not None for p in groups[species])
            assert torch.allclose(model.encode(x, empty, species), model.private_projections[species](x))
    reference = JointSharingRegressor(32, 32, 0.0, "Pprivate__Gshared_shared", 42)
    legacy = JointArchitectureRegressor(32, 32, 0.0, "legacy_gat1_global", 42)
    legacy.load_state_dict(reference.state_dict())
    reference.eval()
    legacy.eval()
    with torch.no_grad():
        for species in SPECIES:
            assert torch.allclose(reference(x, graphs, species),
                                  legacy(x, graphs, species), atol=1e-6)
        for spec in ("calib_bypass", "calib_adapter", "calib_both"):
            candidate = JointArchitectureRegressor(32, 32, 0.0, spec, 42)
            missing, unexpected = candidate.load_state_dict(reference.state_dict(), strict=False)
            assert not unexpected and all(
                key.startswith(("sequence_bypass.", "graph_adapters.")) for key in missing
            )
            candidate.eval()
            for species in SPECIES:
                for view in (graphs, {**graphs, "tf": empty["tf"]}, empty):
                    assert torch.allclose(
                        reference(x, view, species), candidate(x, view, species), atol=1e-6
                    ), (spec, species)
    fusion_names = {
        "global": "global_weighted", "concat": "concat_mlp",
        "gate": "scalar_gate", "qkv": "qkv_separate",
    }
    for spec in (name for name in SPECS if name.startswith("native_")):
        depth, fusion, _ = SPECS[spec]
        old = FusionDepthRegressor(
            32, 32, 0.0, f"gatv2_{depth}__{fusion_names[fusion]}"
        )
        new = JointArchitectureRegressor(32, 32, 0.0, spec, 42)
        new.private_projections["human"].load_state_dict(old.seq_proj.state_dict())
        new.heads["human"].load_state_dict(old.regressor.state_dict())
        for relation in RELATIONS:
            new.shared_convolutions[relation].load_state_dict(old.convs[relation].layers[0].state_dict())
            if depth == 2:
                new.second_convolutions[relation].load_state_dict(old.convs[relation].layers[1].state_dict())
        if fusion == "global":
            new.shared_fusion_logits.data.copy_(old.fusion_logits.data)
        elif fusion == "concat":
            new.fusion_mlp.load_state_dict(old.fusion_mlp.state_dict())
        elif fusion == "gate":
            new.gate_mlp.load_state_dict(old.gate_mlp.state_dict())
        else:
            for name in ("query", "key", "value", "output", "graph_gate"):
                getattr(new, name).load_state_dict(getattr(old, name).state_dict())
            new.type_embeddings.data.copy_(old.type_embeddings.data)
        old.eval()
        new.eval()
        with torch.no_grad():
            for view in (graphs, {**graphs, "tf": empty["tf"]}, empty):
                assert torch.allclose(old(x, view), new(x, view, "human"), atol=1e-6), spec
    print("Joint architecture smoke/parity tests passed", flush=True)


def train_one(datasets, device_data, audits, spec, seed, args, model_factory=None):
    training.set_seed(seed)
    device = torch.device(args.device)
    dims = {species: data["embeddings"].shape[1] for species, data in device_data.items()}
    if len(set(dims.values())) != 1:
        raise ValueError(f"NT feature dimensions differ: {dims}")
    model_factory = model_factory or JointArchitectureRegressor
    model = model_factory(
        next(iter(dims.values())), args.hidden_dim, args.dropout, spec, seed
    ).to(device)
    groups = model.parameter_groups()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=args.lr_patience,
        min_lr=args.min_lr,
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
                loss = F.mse_loss(predictions[data["indices"]["train"]].float(),
                                  data["labels"][data["indices"]["train"]].float())
            scaler.scale(loss).backward()
            train_losses[species] = float(loss.detach())
        scaler.unscale_(optimizer)
        for parameter in groups["shared"]:
            if parameter.grad is not None:
                parameter.grad.mul_(0.5)
        for group in groups.values():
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
                val_losses[species] = float(F.mse_loss(
                    predictions[data["indices"]["val"]].float(),
                    data["labels"][data["indices"]["val"]].float(),
                ))
        val_mean = sum(val_losses.values()) / len(SPECIES)
        scheduler.step(val_mean)
        history.append({"epoch": epoch, "val_mean_mse": val_mean,
                        "learning_rate": optimizer.param_groups[0]["lr"],
                        **{f"train_{s}_mse": train_losses[s] for s in SPECIES},
                        **{f"val_{s}_mse": val_losses[s] for s in SPECIES}})
        if val_mean < best_val:
            best_val, best_epoch, stale = val_mean, epoch, 0
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
        else:
            stale += 1
        if epoch == 1 or epoch % 25 == 0:
            print(f"{spec}/seed={seed} epoch={epoch} human_val={val_losses['human']:.5f} "
                  f"mouse_val={val_losses['mouse']:.5f}", flush=True)
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    output = args.output_dir / spec / f"seed_{seed}"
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
            prediction = prediction * dataset.normalization["train_std"] + dataset.normalization["train_mean"]
            label = dataset.labels_raw[index].numpy()
            metrics[species] = training.metrics(label, prediction)
            pd.DataFrame({"gene_id": [dataset.gene_ids[row] for row in index],
                          "label": label, "prediction": prediction}).to_csv(
                              output / f"{species}_test_predictions.csv", index=False)
    result = {
        "spec": spec, "graph_depth": model.depth, "fusion": model.fusion,
        "residual": model.residual, "seed": seed, "metrics": metrics,
        "best_epoch": best_epoch, "epochs_ran": len(history),
        "best_mean_val_mse": best_val, "total_seconds": time.perf_counter() - started,
        "n_parameters": sum(p.numel() for p in model.parameters()),
        "learned_graph_gain": (
            float(torch.sigmoid(model.graph_gain_logit.detach()))
            if model.residual == "scaled" else None
        ),
        "learned_sequence_bypass": (
            {species: float(model.sequence_bypass[species].detach()) for species in SPECIES}
            if hasattr(model, "sequence_bypass") else None
        ),
        "peak_gpu_allocated_gib": (
            torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else None
        ),
        "data_audit": audits,
        "training": {"target_scope": "autosomal protein-coding",
                     "context_mode": "all_graph_neighbors", "loss": "train-normalized MSE",
                     "selection": "mean human/mouse validation MSE",
                     "shared_gradient": "mean human/mouse gradients",
                     "graph_visibility": "full_graph_same_in_train_val_test",
                     "nt_embedding": "frozen", "epochs": args.epochs,
                     "learning_rate": args.learning_rate, "weight_decay": args.weight_decay,
                     "dropout": args.dropout, "hidden_dim": args.hidden_dim,
                     "patience": args.patience, "lr_patience": args.lr_patience,
                     "min_lr": args.min_lr},
    }
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    if args.save_checkpoints:
        torch.save({"state_dict": best_state, "spec": spec, "seed": seed,
                    "input_dim": next(iter(dims.values())), "hidden_dim": args.hidden_dim},
                   output / "best.pt")
    print(f"{spec}/seed={seed}: human_R2={metrics['human']['r2']:.4f} "
          f"mouse_R2={metrics['mouse']['r2']:.4f}", flush=True)
    return result


def summarize(rows, output_dir):
    frame = pd.DataFrame(rows)
    existing_path = output_dir / "performance_by_seed.csv"
    if existing_path.exists():
        frame = pd.concat((pd.read_csv(existing_path), frame), ignore_index=True)
        frame = frame.drop_duplicates(subset=["spec", "species", "seed"], keep="last")
    frame.to_csv(output_dir / "performance_by_seed.csv", index=False)
    summary = frame.groupby(["spec", "graph_depth", "fusion", "residual", "species"],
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
    parser.add_argument("--specs", nargs="+", choices=SPECS,
                        default=list(SPECS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr_patience", type=int, default=5)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output_dir", type=Path,
                        default=HERE / "Results_HGNT_Joint_Architecture_MSE")
    parser.add_argument("--no_checkpoints", dest="save_checkpoints", action="store_false")
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()
    smoke_test()
    if args.smoke_test:
        return
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.specs)) != len(args.specs):
        parser.error("Duplicate seed or spec")
    torch.set_num_threads(4)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items() if key != "specs"}
    config.update({"spec_definitions": SPECS, "species": SPECIES})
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
            result_path = args.output_dir / spec / f"seed_{seed}" / "result.json"
            if result_path.exists():
                result = json.loads(result_path.read_text())
                print(f"Reusing {result_path}", flush=True)
            else:
                result = train_one(datasets, device_data, audits, spec, seed, args)
            depth, fusion, residual = SPECS[spec]
            for species in SPECIES:
                rows.append({"spec": spec, "graph_depth": depth, "fusion": fusion,
                             "residual": residual, "species": species, "seed": seed,
                             **result["metrics"][species],
                             "best_epoch": result["best_epoch"],
                             "epochs_ran": result["epochs_ran"]})
            summarize(rows, args.output_dir)
    print(summarize(rows, args.output_dir).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
