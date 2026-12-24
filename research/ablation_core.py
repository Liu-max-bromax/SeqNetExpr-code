"""Shared HG-NT ablation models and training engine.

Data loading remains species-specific. This module owns the experiment contract so
all new_* directories use identical model, split, metric, and output behavior.
"""
from __future__ import annotations

import copy
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_squared_error, r2_score
from torch.utils.data import DataLoader, Dataset
from torch.utils.checkpoint import checkpoint
from torch_geometric.nn import GCNConv
from torch_geometric.utils import coalesce, subgraph
from tqdm import tqdm


DEFAULT_SEEDS = [42, 456, 1024]
STRUCTURE_VARIANTS = [
    "nt_only",
    "nt_unified_graph",
    "nt_separate_graphs",
    "deepcre_separate_graphs",
]


@dataclass
class SpeciesBundle:
    species: str
    gene_ids: List[str]
    nt_features: torch.Tensor
    labels: torch.Tensor
    chromosomes: List[Optional[str]]
    networks: Dict[str, torch.Tensor]
    raw_sequences: Optional[torch.Tensor] = None
    tissue: Optional[str] = None

    def validate(self) -> None:
        n = len(self.gene_ids)
        if self.nt_features.ndim != 2 or self.nt_features.shape[0] != n:
            raise ValueError(f"NT feature shape {tuple(self.nt_features.shape)} does not match {n} genes")
        if self.labels.reshape(-1).shape[0] != n:
            raise ValueError("Label count does not match gene IDs")
        if len(self.chromosomes) != n:
            raise ValueError("Chromosome count does not match gene IDs")
        if len(set(self.gene_ids)) != n:
            raise ValueError("Duplicate gene IDs are not allowed in an ablation bundle")
        if self.raw_sequences is not None:
            if self.raw_sequences.ndim != 3 or self.raw_sequences.shape[0] != n:
                raise ValueError("Raw sequence tensor must be [N, 4, L] and gene-aligned")
            if self.raw_sequences.shape[1] != 4:
                raise ValueError("Raw sequence tensor must have four one-hot channels")
        for name, edge_index in self.networks.items():
            if edge_index.ndim != 2 or edge_index.shape[0] != 2:
                raise ValueError(f"{name} edge_index must have shape [2, E]")
            if edge_index.numel() and (edge_index.min() < 0 or edge_index.max() >= n):
                raise ValueError(f"{name} contains node indices outside [0, {n})")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def split_by_chromosome(
    chromosomes: Sequence[Optional[str]],
    labels: torch.Tensor,
    seed: int,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> Tuple[Dict[str, List[int]], Dict[str, List[str]]]:
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("train/val/test ratios must sum to one")
    valid = torch.isfinite(labels.reshape(-1)).cpu().numpy()
    unique = sorted({str(c) for c, ok in zip(chromosomes, valid) if c is not None and ok}, key=lambda x: int(x))
    if len(unique) < 3:
        raise ValueError(f"At least three valid chromosomes are required, found {len(unique)}")

    shuffled = unique[:]
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    n_train = max(1, round(n * train_ratio))
    n_val = max(1, round(n * val_ratio))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1
    chrom_split = {
        "train": sorted(shuffled[:n_train], key=int),
        "val": sorted(shuffled[n_train:n_train + n_val], key=int),
        "test": sorted(shuffled[n_train + n_val:], key=int),
    }
    chrom_sets = {key: set(value) for key, value in chrom_split.items()}
    indices = {"train": [], "val": [], "test": []}
    for idx, (chrom, ok) in enumerate(zip(chromosomes, valid)):
        if not ok or chrom is None:
            continue
        for split, allowed in chrom_sets.items():
            if str(chrom) in allowed:
                indices[split].append(idx)
                break
    if any(not indices[key] for key in indices):
        raise ValueError("Chromosome split produced an empty train, validation, or test set")
    return indices, chrom_split


class DeepRegressor(nn.Module):
    def __init__(self, hidden_dim: int = 512, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, 512), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).reshape(-1)


class NTEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 512):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.float())


class DeepCREEncoder(nn.Module):
    """A compact DeepCRE-style 3 kb convolutional sequence encoder."""

    def __init__(self, hidden_dim: int = 512, dropout: float = 0.3):
        super().__init__()
        blocks = []
        for in_channels, out_channels in [(4, 64), (64, 128), (128, 64)]:
            blocks.extend([
                nn.Conv1d(in_channels, out_channels, kernel_size=8, padding=4),
                nn.ReLU(inplace=True),
                nn.Conv1d(out_channels, out_channels, kernel_size=8, padding=4),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(kernel_size=8, stride=8),
                nn.Dropout(dropout),
            ])
        self.conv = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(6)
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 6, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.pool(self.conv(x.float())))


class HGNTAblationModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        encoder_type: str,
        graph_mode: str,
        active_networks: Sequence[str],
        hidden_dim: int = 512,
        dropout: float = 0.3,
        sequence_chunk_size: int = 128,
    ):
        super().__init__()
        if encoder_type not in {"nt", "deepcre"}:
            raise ValueError(f"Unknown encoder type: {encoder_type}")
        if graph_mode not in {"none", "unified", "separate"}:
            raise ValueError(f"Unknown graph mode: {graph_mode}")
        self.encoder_type = encoder_type
        self.graph_mode = graph_mode
        self.active_networks = list(active_networks)
        self.sequence_chunk_size = max(1, int(sequence_chunk_size))
        self.encoder = NTEncoder(input_dim, hidden_dim) if encoder_type == "nt" else DeepCREEncoder(hidden_dim, dropout)
        if graph_mode == "unified":
            self.unified_conv = GCNConv(hidden_dim, hidden_dim, add_self_loops=True, normalize=True)
        elif graph_mode == "separate":
            self.graph_convs = nn.ModuleDict({
                name: GCNConv(hidden_dim, hidden_dim, add_self_loops=True, normalize=True)
                for name in self.active_networks
            })
            self.fusion_logits = nn.Parameter(torch.zeros(len(self.active_networks)))
        self.regressor = DeepRegressor(hidden_dim, dropout)

    def encode(self, node_inputs: torch.Tensor) -> torch.Tensor:
        if self.encoder_type == "nt" or node_inputs.shape[0] <= self.sequence_chunk_size:
            return self.encoder(node_inputs)
        chunks = []
        for start in range(0, node_inputs.shape[0], self.sequence_chunk_size):
            chunk = node_inputs[start:start + self.sequence_chunk_size]
            if self.training and torch.is_grad_enabled():
                chunks.append(checkpoint(self.encoder, chunk, use_reentrant=False))
            else:
                chunks.append(self.encoder(chunk))
        return torch.cat(chunks, dim=0)

    def forward(self, node_inputs: torch.Tensor, edge_indices: Dict[str, torch.Tensor]):
        seq_feat = self.encode(node_inputs)
        weights = {}
        if self.graph_mode == "none":
            final_feat = seq_feat
        elif self.graph_mode == "unified":
            available = [edge_indices[name] for name in self.active_networks if name in edge_indices]
            if available:
                unified = coalesce(torch.cat(available, dim=1), num_nodes=seq_feat.shape[0])
            else:
                unified = torch.zeros((2, 0), dtype=torch.long, device=seq_feat.device)
            graph_feat = F.elu(self.unified_conv(seq_feat, unified))
            final_feat = seq_feat + graph_feat
        else:
            fusion = F.softmax(self.fusion_logits, dim=0)
            graph_feat = torch.zeros_like(seq_feat)
            for idx, name in enumerate(self.active_networks):
                edges = edge_indices.get(name)
                if edges is None:
                    edges = torch.zeros((2, 0), dtype=torch.long, device=seq_feat.device)
                info = F.elu(self.graph_convs[name](seq_feat, edges))
                graph_feat = graph_feat + fusion[idx] * info
                weights[f"{name}_weight"] = float(fusion[idx].detach().cpu())
            final_feat = seq_feat + graph_feat
        return self.regressor(final_feat), weights


def build_structure_model(
    variant: str,
    input_dim: int,
    available_networks: Sequence[str],
    dropout: float = 0.3,
    sequence_chunk_size: int = 128,
) -> HGNTAblationModel:
    configs = {
        "nt_only": ("nt", "none"),
        "nt_unified_graph": ("nt", "unified"),
        "nt_separate_graphs": ("nt", "separate"),
        "deepcre_separate_graphs": ("deepcre", "separate"),
    }
    if variant not in configs:
        raise ValueError(f"Unknown structure variant: {variant}")
    encoder, mode = configs[variant]
    return HGNTAblationModel(input_dim, encoder, mode, available_networks, dropout=dropout,
                             sequence_chunk_size=sequence_chunk_size)


def build_network_model(
    active_networks: Sequence[str],
    input_dim: int,
    dropout: float = 0.3,
) -> HGNTAblationModel:
    if not active_networks:
        raise ValueError("Network ablation requires at least one active network")
    return HGNTAblationModel(input_dim, "nt", "separate", active_networks, dropout=dropout)


class TargetDataset(Dataset):
    def __init__(self, target_indices: Sequence[int]):
        self.target_indices = list(target_indices)

    def __len__(self) -> int:
        return len(self.target_indices)

    def __getitem__(self, index: int) -> int:
        return self.target_indices[index]


def _build_adjacency(networks: Dict[str, torch.Tensor], active: Sequence[str], num_nodes: int):
    adjacency = {name: [[] for _ in range(num_nodes)] for name in active}
    for name in active:
        edge_index = networks[name].cpu()
        if not edge_index.numel():
            continue
        src, dst = edge_index.numpy()
        for left, right in zip(src.tolist(), dst.tolist()):
            adjacency[name][left].append(right)
            adjacency[name][right].append(left)
        adjacency[name] = [sorted(set(values)) for values in adjacency[name]]
    return adjacency


class LocalGraphBuilder:
    def __init__(self, bundle: SpeciesBundle, active_networks: Sequence[str], seed: int, max_neighbors: int = 32):
        self.bundle = bundle
        self.active = list(active_networks)
        self.num_nodes = len(bundle.gene_ids)
        self.adjacency = _build_adjacency(bundle.networks, self.active, self.num_nodes)
        self.sampled = {}
        for node in range(self.num_nodes):
            by_network = {}
            for offset, name in enumerate(self.active):
                values = self.adjacency[name][node]
                if len(values) > max_neighbors:
                    values = random.Random(seed + node * 17 + offset).sample(values, max_neighbors)
                by_network[name] = values
            self.sampled[node] = by_network

    def prepare(self, targets: torch.Tensor, encoder_type: str, device: torch.device):
        target_list = targets.tolist()
        nodes = list(target_list)
        for target in target_list:
            for name in self.active:
                nodes.extend(self.sampled[target][name])
        local_nodes = torch.tensor(sorted(set(nodes)), dtype=torch.long)
        mapping = torch.full((self.num_nodes,), -1, dtype=torch.long)
        mapping[local_nodes] = torch.arange(local_nodes.numel())
        target_local = mapping[targets]
        local_edges = {}
        for name in self.active:
            edges, _ = subgraph(local_nodes, self.bundle.networks[name].cpu(), relabel_nodes=True,
                                num_nodes=self.num_nodes)
            local_edges[name] = coalesce(edges, num_nodes=local_nodes.numel()).to(device)
        if encoder_type == "deepcre":
            if self.bundle.raw_sequences is None:
                raise RuntimeError("DeepCRE structure ablation requires aligned 3 kb raw sequences")
            inputs = self.bundle.raw_sequences.index_select(0, local_nodes).to(device, non_blocking=True)
        else:
            inputs = self.bundle.nt_features.index_select(0, local_nodes).to(device, non_blocking=True)
        labels = self.bundle.labels.index_select(0, targets).reshape(-1).to(device)
        return inputs, local_edges, target_local.to(device), labels


def compute_metrics(targets: np.ndarray, predictions: np.ndarray) -> Dict[str, float]:
    if len(targets) < 2:
        return {"pearson": float("nan"), "spearman": float("nan"), "r2": float("nan"), "rmse": float("nan")}
    return {
        "pearson": float(pearsonr(targets, predictions)[0]),
        "spearman": float(spearmanr(targets, predictions)[0]),
        "r2": float(r2_score(targets, predictions)),
        "rmse": float(math.sqrt(mean_squared_error(targets, predictions))),
    }


class ExperimentTrainer:
    def __init__(self, model, bundle, active_networks, seed, learning_rate, patience, max_neighbors=32, accumulation_steps=1):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.bundle = bundle
        self.builder = LocalGraphBuilder(bundle, active_networks, seed, max_neighbors)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=1e-3)
        self.criterion = nn.HuberLoss(delta=1.0)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-6
        )
        self.patience = patience
        self.accumulation_steps = max(1, int(accumulation_steps))
        self.use_amp = self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    def _run_loader(self, loader, training: bool):
        self.model.train(training)
        total_loss = 0.0
        total_count = 0
        predictions, targets_all = [], []
        weight_rows = []
        context = torch.enable_grad() if training else torch.no_grad()
        with context:
            if training:
                self.optimizer.zero_grad(set_to_none=True)
            for batch_index, targets in enumerate(loader):
                inputs, edges, target_local, labels = self.builder.prepare(
                    targets, self.model.encoder_type, self.device
                )
                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    outputs, weights = self.model(inputs, edges)
                    selected = outputs.index_select(0, target_local).reshape(-1)
                    loss = self.criterion(selected, labels)
                if training:
                    self.scaler.scale(loss / self.accumulation_steps).backward()
                    should_step = (batch_index + 1) % self.accumulation_steps == 0 or batch_index + 1 == len(loader)
                    if should_step:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                        self.optimizer.zero_grad(set_to_none=True)
                count = labels.numel()
                total_loss += float(loss.detach()) * count
                total_count += count
                predictions.extend(selected.detach().float().cpu().tolist())
                targets_all.extend(labels.detach().float().cpu().tolist())
                if weights:
                    weight_rows.append(weights)
        mean_weights = {}
        if weight_rows:
            for key in weight_rows[0]:
                mean_weights[key] = float(np.mean([row[key] for row in weight_rows]))
        return total_loss / max(1, total_count), np.asarray(predictions), np.asarray(targets_all), mean_weights

    def fit(self, train_loader, val_loader, epochs: int):
        best_loss = float("inf")
        best_state = None
        best_epoch = 0
        counter = 0
        history = []
        for epoch in range(1, epochs + 1):
            train_loss, train_pred, train_y, _ = self._run_loader(train_loader, True)
            val_loss, val_pred, val_y, _ = self._run_loader(val_loader, False)
            self.scheduler.step(val_loss)
            history.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_pearson": compute_metrics(train_y, train_pred)["pearson"],
                "learning_rate": self.optimizer.param_groups[0]["lr"],
            })
            if val_loss < best_loss:
                best_loss = val_loss
                best_epoch = epoch
                best_state = copy.deepcopy(self.model.state_dict())
                counter = 0
            else:
                counter += 1
            if epoch == 1 or epoch % 5 == 0:
                print(f"  Epoch {epoch:03d}: train={train_loss:.6f}, val={val_loss:.6f}")
            if counter >= self.patience:
                print(f"  Early stopping at epoch {epoch}; best epoch={best_epoch}")
                break
        if best_state is None:
            raise RuntimeError("Training did not produce a valid checkpoint")
        self.model.load_state_dict(best_state)
        return best_epoch, best_loss, history

    def evaluate(self, loader):
        loss, predictions, targets, weights = self._run_loader(loader, False)
        metrics = compute_metrics(targets, predictions)
        metrics["loss"] = loss
        return metrics, predictions, targets, weights


def _make_loaders(indices, batch_size, seed, num_workers=0):
    generator = torch.Generator().manual_seed(seed)
    return {
        "train": DataLoader(TargetDataset(indices["train"]), batch_size=batch_size, shuffle=True,
                            generator=generator, num_workers=num_workers, pin_memory=torch.cuda.is_available()),
        "val": DataLoader(TargetDataset(indices["val"]), batch_size=batch_size * 2, shuffle=False,
                          num_workers=num_workers, pin_memory=torch.cuda.is_available()),
        "test": DataLoader(TargetDataset(indices["test"]), batch_size=batch_size * 2, shuffle=False,
                           num_workers=num_workers, pin_memory=torch.cuda.is_available()),
    }


def run_ablation(
    bundle: SpeciesBundle,
    experiment_type: str,
    variants: Sequence[str],
    network_combinations: Dict[str, Sequence[str]],
    output_dir: str,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    epochs: int = 100,
    batch_size: int = 64,
    learning_rate: float = 5e-5,
    patience: int = 15,
    dropout: float = 0.3,
    max_neighbors: int = 32,
    sequence_chunk_size: int = 128,
    accumulation_steps: int = 1,
    num_workers: int = 0,
):
    bundle.validate()
    available = list(bundle.networks)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for seed in seeds:
        set_seed(seed)
        indices, chrom_split = split_by_chromosome(bundle.chromosomes, bundle.labels, seed)
        loaders = _make_loaders(indices, batch_size, seed, num_workers)
        print(f"\n{bundle.species} {bundle.tissue or ''} seed={seed}")
        print(f"  chromosomes: {chrom_split}")
        print(f"  samples: {dict((key, len(value)) for key, value in indices.items())}")
        for variant in variants:
            set_seed(seed)
            if experiment_type == "structure":
                active = [] if variant == "nt_only" else available
                model = build_structure_model(variant, bundle.nt_features.shape[1], active, dropout,
                                              sequence_chunk_size)
            elif experiment_type == "network":
                active = list(network_combinations[variant])
                missing = [name for name in active if name not in bundle.networks]
                if missing:
                    raise ValueError(f"{variant} requests unavailable networks: {missing}")
                model = build_network_model(active, bundle.nt_features.shape[1], dropout)
            else:
                raise ValueError("experiment_type must be structure or network")
            print(f"\n  Training {variant}; active networks={active}")
            trainer = ExperimentTrainer(model, bundle, active, seed, learning_rate, patience, max_neighbors, accumulation_steps)
            best_epoch, best_val_loss, history = trainer.fit(loaders["train"], loaders["val"], epochs)
            val_metrics, _, _, _ = trainer.evaluate(loaders["val"])
            test_metrics, predictions, targets, weights = trainer.evaluate(loaders["test"])
            run_dir = output / bundle.species / (bundle.tissue or "all") / variant / f"seed_{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model_state_dict": trainer.model.state_dict(),
                "variant": variant,
                "seed": seed,
                "chromosome_split": chrom_split,
                "test_metrics": test_metrics,
                "fusion_weights": weights,
            }, run_dir / "best_model.pt")
            pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
            test_ids = [bundle.gene_ids[idx] for idx in indices["test"]]
            pd.DataFrame({"gene_id": test_ids, "target": targets, "prediction": predictions}).to_csv(
                run_dir / "test_predictions.csv", index=False
            )
            row = {
                "species": bundle.species,
                "tissue": bundle.tissue or "all",
                "experiment": experiment_type,
                "variant": variant,
                "seed": seed,
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "num_parameters": sum(p.numel() for p in model.parameters()),
                "train_size": len(indices["train"]),
                "val_size": len(indices["val"]),
                "test_size": len(indices["test"]),
                **{f"val_{key}": value for key, value in val_metrics.items()},
                **{f"test_{key}": value for key, value in test_metrics.items()},
                **weights,
                "train_chromosomes": ",".join(chrom_split["train"]),
                "val_chromosomes": ",".join(chrom_split["val"]),
                "test_chromosomes": ",".join(chrom_split["test"]),
            }
            all_rows.append(row)
            print("  Test: " + ", ".join(f"{key}={test_metrics[key]:.4f}" for key in ["pearson", "spearman", "r2", "rmse"]))
    results = pd.DataFrame(all_rows)
    identity = f"{bundle.species}_{bundle.tissue or 'all'}_{experiment_type}"
    results.to_csv(output / f"{identity}_seed_results.csv", index=False)
    metric_cols = ["test_pearson", "test_spearman", "test_r2", "test_rmse"]
    summary = results.groupby(["species", "tissue", "experiment", "variant"])[metric_cols].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.reset_index().to_csv(output / f"{identity}_summary.csv", index=False)
    config = {
        "species": bundle.species,
        "tissue": bundle.tissue,
        "experiment_type": experiment_type,
        "variants": list(variants),
        "seeds": list(seeds),
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "patience": patience,
        "dropout": dropout,
        "max_neighbors": max_neighbors,
        "sequence_chunk_size": sequence_chunk_size,
        "accumulation_steps": accumulation_steps,
    }
    with open(output / f"{identity}_config.json", "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, ensure_ascii=False)
    return results


def align_tensor_by_gene_id(
    source_tensor: torch.Tensor,
    source_gene_ids: Sequence[str],
    target_gene_ids: Sequence[str],
) -> torch.Tensor:
    if len(set(source_gene_ids)) != len(source_gene_ids):
        raise ValueError("Source sequence cache contains duplicate gene IDs")
    source_index = {str(gene_id): idx for idx, gene_id in enumerate(source_gene_ids)}
    missing = [str(gene_id) for gene_id in target_gene_ids if str(gene_id) not in source_index]
    if missing:
        raise ValueError(f"Sequence cache is missing {len(missing)} target genes; examples: {missing[:5]}")
    order = torch.tensor([source_index[str(gene_id)] for gene_id in target_gene_ids], dtype=torch.long)
    return source_tensor.index_select(0, order)
