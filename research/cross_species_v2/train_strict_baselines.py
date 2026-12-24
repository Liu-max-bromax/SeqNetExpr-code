#!/usr/bin/env python3
"""Train week-3 sequence/PPI/TF strict baselines on the unified v2 data layer."""

import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import r2_score
from torch_geometric.nn import GCNConv

from strict_data_v2 import TASKS, load_task
from v2_config import TRAINING_SEEDS, V2_DIR


MODEL_RELATIONS = {
    "sequence_only": (),
    "seq_ppi": ("ppi",),
    "seq_tf": ("tf",),
    "seq_ppi_tf": ("ppi", "tf"),
    "strict_hgnt": ("ppi", "tf"),
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class DeepRegressor(nn.Module):
    def __init__(self, hidden_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, 512), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class StrictGraphRegressor(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout, model_name):
        super().__init__()
        if model_name not in MODEL_RELATIONS:
            raise ValueError(model_name)
        self.model_name = model_name
        self.relations = MODEL_RELATIONS[model_name]
        self.seq_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.convs = nn.ModuleDict({
            relation: GCNConv(hidden_dim, hidden_dim, add_self_loops=True, normalize=True)
            for relation in self.relations
        })
        if model_name == "strict_hgnt":
            self.fusion_logits = nn.Parameter(torch.zeros(len(self.relations), dtype=torch.float32))
        else:
            self.register_parameter("fusion_logits", None)
        self.regressor = DeepRegressor(hidden_dim, dropout)

    @staticmethod
    def relation_delta(sequence_features, conv, edge_index, edge_weight):
        if edge_index.numel() == 0:
            zeros = torch.zeros_like(sequence_features)
            availability = torch.zeros(
                (sequence_features.shape[0], 1), device=sequence_features.device, dtype=sequence_features.dtype
            )
            return zeros, availability
        graph_features = F.elu(conv(sequence_features, edge_index, edge_weight))
        availability = torch.zeros(
            sequence_features.shape[0], device=sequence_features.device, dtype=sequence_features.dtype
        )
        availability[torch.unique(edge_index[1])] = 1.0
        availability = availability.unsqueeze(-1)
        return (graph_features - sequence_features) * availability, availability

    def forward(self, embeddings, graphs):
        sequence_features = self.seq_proj(embeddings)
        if not self.relations:
            return self.regressor(sequence_features)

        deltas = []
        availability = []
        for relation in self.relations:
            edge_index, edge_weight = graphs[relation]
            delta, available = self.relation_delta(
                sequence_features, self.convs[relation], edge_index, edge_weight
            )
            deltas.append(delta)
            availability.append(available)

        delta_stack = torch.stack(deltas, dim=0)
        available_stack = torch.stack(availability, dim=0)
        if self.model_name == "strict_hgnt":
            base_weights = F.softmax(self.fusion_logits, dim=0).view(-1, 1, 1)
            masked_weights = base_weights * available_stack
        else:
            masked_weights = available_stack
        denominator = masked_weights.sum(dim=0).clamp_min(1.0)
        graph_delta = (masked_weights * delta_stack).sum(dim=0) / denominator
        return self.regressor(sequence_features + graph_delta)

    def fusion_weights(self):
        if self.fusion_logits is None:
            return None
        weights = F.softmax(self.fusion_logits.detach().cpu(), dim=0)
        return {relation: float(weights[i]) for i, relation in enumerate(self.relations)}


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "pearson": float(pearsonr(y_true, y_pred).statistic),
        "spearman": float(spearmanr(y_true, y_pred).statistic),
        "n": int(len(y_true)),
    }


def cuda_sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def to_device_graphs(graph_views, device):
    return {
        phase: {
            relation: (edge_index.to(device), edge_weight.to(device))
            for relation, (edge_index, edge_weight) in relations.items()
        }
        for phase, relations in graph_views.items()
    }


def phase_graphs(all_graphs, phase, model_name):
    return {relation: all_graphs[phase][relation] for relation in MODEL_RELATIONS[model_name]}


def train_one(data, model_name, seed, args, output_dir):
    set_seed(seed)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    embeddings = data.embeddings.to(device)
    labels_normalized = data.labels_normalized.to(device)
    labels_raw = data.labels_raw.cpu().numpy()
    indices = {phase: value.to(device) for phase, value in data.indices.items()}
    graphs = to_device_graphs(data.graph_views, device)

    model = StrictGraphRegressor(
        input_dim=embeddings.shape[1],
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        model_name=model_name,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay, betas=(0.9, 0.999)
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=args.lr_patience, min_lr=args.min_lr
    )
    criterion = nn.HuberLoss(delta=1.0)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_loss = float("inf")
    best_epoch = -1
    best_state = None
    stale = 0
    history = []
    cuda_sync(device)
    started = time.perf_counter()

    for epoch in range(args.epochs):
        cuda_sync(device)
        epoch_started = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            predictions = model(embeddings, phase_graphs(graphs, "train", model_name))
            train_loss = criterion(predictions[indices["train"]], labels_normalized[indices["train"]])
        scaler.scale(train_loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        model.eval()
        with torch.no_grad(), torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
        ):
            val_predictions = model(embeddings, phase_graphs(graphs, "val", model_name))
            val_loss = criterion(
                val_predictions[indices["val"]], labels_normalized[indices["val"]]
            )
        value = float(val_loss.detach().cpu())
        scheduler.step(value)
        cuda_sync(device)
        epoch_seconds = time.perf_counter() - epoch_started
        history.append({
            "epoch": epoch + 1,
            "train_loss": float(train_loss.detach().cpu()),
            "val_loss": value,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "seconds": epoch_seconds,
        })
        if value < best_loss:
            best_loss = value
            best_epoch = epoch + 1
            stale = 0
            best_state = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
        else:
            stale += 1
        if epoch == 0 or (epoch + 1) % 5 == 0:
            print(
                f"[{data.task}/{model_name}/seed={seed}] epoch {epoch + 1}: "
                f"train={float(train_loss):.5f} val={value:.5f} time={epoch_seconds:.2f}s",
                flush=True,
            )
        if stale >= args.patience:
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad(), torch.autocast(
        device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
    ):
        test_normalized = model(embeddings, phase_graphs(graphs, "test", model_name))[indices["test"]]
    test_normalized = test_normalized.float().cpu().numpy()
    mean = float(data.normalization["train_mean"])
    std = float(data.normalization["train_std"])
    test_predictions = test_normalized * std + mean
    test_indices_cpu = data.indices["test"].numpy()
    test_targets = labels_raw[test_indices_cpu]
    cuda_sync(device)
    total_seconds = time.perf_counter() - started

    result = {
        "task": data.task,
        "species": data.species,
        "model": model_name,
        "seed": seed,
        "split_variant": data.split_variant,
        "metrics": metrics(test_targets, test_predictions),
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "best_val_loss_normalized": best_loss,
        "total_seconds": total_seconds,
        "mean_epoch_seconds": float(np.mean([row["seconds"] for row in history])),
        "fusion_weights": model.fusion_weights(),
        "n_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "normalization": data.normalization,
        "training": {
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "dropout": args.dropout,
            "hidden_dim": args.hidden_dim,
            "patience": args.patience,
            "lr_patience": args.lr_patience,
            "min_lr": args.min_lr,
            "loss": "Huber(delta=1.0) on train-normalized labels",
            "full_batch": True,
            "mixed_precision": device.type == "cuda",
        },
        "graph_contract": {
            "coexpression": False,
            "edge_confidence_used": model_name != "sequence_only",
            "test_test_edges": False,
            "homology_purged_nodes_removed_from_graph": data.split_variant == "chromosome_homology",
        },
        "history": history,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / f"seed_{seed}.json"
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    if args.save_checkpoints:
        torch.save(
            {
                "state_dict": best_state,
                "model": model_name,
                "input_dim": embeddings.shape[1],
                "hidden_dim": args.hidden_dim,
                "seed": seed,
                "task": data.task,
                "split_variant": data.split_variant,
            },
            output_dir / f"seed_{seed}.pt",
        )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    parser.add_argument("--models", nargs="+", default=list(MODEL_RELATIONS), choices=list(MODEL_RELATIONS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(TRAINING_SEEDS))
    parser.add_argument("--split_variant", choices=["chromosome", "chromosome_homology"], default="chromosome_homology")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr_patience", type=int, default=5)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output_dir", type=Path, default=V2_DIR / "results/strict_baselines")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--save_checkpoints", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    invalid_seeds = set(args.seeds) - set(TRAINING_SEEDS)
    if invalid_seeds:
        raise ValueError(f"Strict main experiment seeds must be {TRAINING_SEEDS}; got invalid {sorted(invalid_seeds)}")
    for task in args.tasks:
        print(f"Loading {task}/{args.split_variant}", flush=True)
        data = load_task(task, args.split_variant)
        for model_name in args.models:
            for seed in args.seeds:
                output = args.output_dir / args.split_variant / task / model_name
                result_path = output / f"seed_{seed}.json"
                if result_path.exists() and not args.overwrite:
                    print(f"Skipping existing {result_path}")
                    continue
                result = train_one(data, model_name, seed, args, output)
                print(
                    f"Completed {task}/{model_name}/seed={seed}: "
                    f"R2={result['metrics']['r2']:.4f}, "
                    f"Pearson={result['metrics']['pearson']:.4f}, "
                    f"Spearman={result['metrics']['spearman']:.4f}, "
                    f"time={result['total_seconds'] / 60:.1f} min",
                    flush=True,
                )


if __name__ == "__main__":
    main()
