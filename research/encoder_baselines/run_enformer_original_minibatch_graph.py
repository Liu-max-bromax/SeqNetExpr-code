#!/usr/bin/env python3
"""Add one-hop graph residuals to the original Enformer mini-batch MLP protocol."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch_geometric.nn import GATv2Conv, SAGEConv

from train_backbone_comparison import HERE, build_task, controlled_graph
from run_enformer_graph import graph_features

HM = HERE.parent / "new_human_mouse"
sys.path.insert(0, str(HM))
sys.modules.pop("train_DeepCBA", None)
from enformer import AdaptiveMLP  # noqa: E402
from train_updated_sequence_models import load_split, score  # noqa: E402


VARIANTS = {
    "gatv2_qv": ("gatv2", 1, "qv"),
    "gatv22_qv": ("gatv2", 2, "qv"),
    "sage_qv": ("sage", 1, "qv"),
    "sage2_qv": ("sage", 2, "qv"),
    "gatv2_concat": ("gatv2", 1, "concat"),
    "gatv2_softmax": ("gatv2", 1, "softmax"),
    "gatv22_concat": ("gatv2", 2, "concat"),
    "gatv22_softmax": ("gatv2", 2, "softmax"),
    "sage_concat": ("sage", 1, "concat"),
    "sage_softmax": ("sage", 1, "softmax"),
    "sage2_concat": ("sage", 2, "concat"),
    "sage2_softmax": ("sage", 2, "softmax"),
}


class IncomingSampler:
    """Exact incoming one-hop neighborhoods for a target mini-batch."""

    def __init__(self, edges, n_nodes):
        edges = edges[:, edges[0] != edges[1]].cpu()
        order = torch.argsort(edges[1], stable=True)
        self.source = edges[0, order]
        counts = torch.bincount(edges[1], minlength=n_nodes)
        self.rowptr = torch.cat((torch.zeros(1, dtype=torch.long), counts.cumsum(0)))

    def sample(self, destination, device, include_self=True):
        destination = destination.long().cpu()
        counts = self.rowptr[destination + 1] - self.rowptr[destination]
        offsets = counts.cumsum(0) - counts
        groups = torch.repeat_interleave(torch.arange(len(destination)), counts)
        positions = (torch.repeat_interleave(self.rowptr[destination], counts)
                     + torch.arange(len(groups)) - torch.repeat_interleave(offsets, counts))
        neighbors = self.source[positions]
        sources, inverse = torch.unique(torch.cat((neighbors, destination)),
                                        sorted=True, return_inverse=True)
        if include_self:
            target_local = torch.cat((groups, torch.arange(len(destination))))
            source_local = inverse
        else:
            target_local = groups
            source_local = inverse[:len(neighbors)]
        edge_index = torch.stack((source_local, target_local))
        return sources.to(device), edge_index.to(device), counts.gt(0).to(device)


class OriginalMLPWithGraph(nn.Module):
    def __init__(self, input_dim, dropout, variant="gatv2_qv"):
        super().__init__()
        self.operator, self.depth, self.fusion_type = VARIANTS[variant]
        # Construct the original head first; graph initialization must not alter its seed.
        self.head = AdaptiveMLP(input_dim, dropout)
        attention_dim = min(128, input_dim)
        with torch.random.fork_rng(devices=[]):
            def convolution():
                if self.operator == "sage":
                    return SAGEConv((input_dim, input_dim), input_dim,
                                    aggr="mean", root_weight=True)
                return GATv2Conv((input_dim, input_dim), input_dim, heads=1,
                                 concat=True, add_self_loops=False, dropout=0.0)
            self.convolutions = nn.ModuleDict({
                name: nn.ModuleList([convolution() for _ in range(self.depth)])
                for name in ("ppi", "tf")})
            self.query = nn.Linear(input_dim, attention_dim)
            self.key = nn.Linear(input_dim, attention_dim)
            self.value = nn.Linear(input_dim, input_dim)
            fusion_input = input_dim * (3 if self.fusion_type == "concat" else
                                        1 if self.fusion_type == "softmax" else 2)
            self.fusion = nn.Sequential(nn.Linear(fusion_input, input_dim),
                                        nn.LayerNorm(input_dim), nn.GELU(),
                                        nn.Linear(input_dim, input_dim))
        nn.init.zeros_(self.fusion[-1].weight)
        nn.init.zeros_(self.fusion[-1].bias)
        self.scale = math.sqrt(attention_dim)

    def graph_output(self, name, target_ids, normalized, sampler):
        include_self = self.operator == "gatv2"
        source, edge, present = sampler.sample(target_ids, normalized.device, include_self)
        if self.depth == 1:
            graph_x = self.convolutions[name][0](
                (normalized[source], normalized[target_ids]), edge)
        else:
            first_nodes = torch.unique(torch.cat((source, target_ids)), sorted=True)
            second_source, second_edge, _ = sampler.sample(
                first_nodes, normalized.device, include_self)
            first = F.elu(self.convolutions[name][0](
                (normalized[second_source], normalized[first_nodes]), second_edge))
            source_local = torch.searchsorted(first_nodes, source)
            target_local = torch.searchsorted(first_nodes, target_ids)
            graph_x = self.convolutions[name][1](
                (first[source_local], first[target_local]), edge)
        return F.elu(graph_x), present

    def forward(self, target_ids, raw, normalized, samplers, use_graph):
        original = raw[target_ids]
        if not use_graph:
            return self.head(original)
        sequence = normalized[target_ids]
        key = self.key(sequence)
        updates, available, graph_values = [], [], []
        for name in ("ppi", "tf"):
            graph_x, present = self.graph_output(name, target_ids, normalized, samplers[name])
            gate = torch.sigmoid((self.query(graph_x) * key).sum(-1, keepdim=True) / self.scale)
            updates.append(self.value(graph_x) * gate * present.unsqueeze(-1))
            available.append(present)
            graph_values.append(graph_x)
        if self.fusion_type == "concat":
            fusion_input = torch.cat((sequence, *updates), dim=-1)
        elif self.fusion_type == "softmax":
            tokens = torch.stack((sequence, *graph_values), dim=1)
            logits = (self.query(sequence).unsqueeze(1) * self.key(tokens)).sum(-1) / self.scale
            mask = torch.stack((torch.ones_like(available[0]), *available), dim=1)
            weights = torch.softmax(logits.masked_fill(~mask, -1e4), dim=1)
            fusion_input = (self.value(tokens[:, 1:]) * weights[:, 1:].unsqueeze(-1)).sum(1)
        else:
            fusion_input = torch.cat(updates, dim=-1)
        correction = self.fusion(fusion_input)
        fused = original + correction * (available[0] | available[1]).unsqueeze(-1)
        return self.head(fused)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def verify_sampler():
    edge = torch.tensor([[0, 2, 3, 4, 2], [1, 1, 3, 1, 4]])
    sampler = IncomingSampler(edge, 5)
    sources, local, present = sampler.sample(torch.tensor([1, 3, 0]), "cpu")
    pairs = {(int(sources[a]), int(torch.tensor([1, 3, 0])[b]))
             for a, b in local.T.tolist()}
    assert pairs == {(0, 1), (2, 1), (4, 1), (3, 3), (1, 1), (0, 0)}
    assert present.tolist() == [True, False, False]
    model = OriginalMLPWithGraph(43, 0.1)
    raw = torch.randn(5, 43)
    samplers = {name: sampler for name in ("ppi", "tf")}
    batch = torch.tensor([1, 3, 0])
    model.eval()
    assert torch.equal(model(batch, raw, raw, samplers, False), model.head(raw[batch]))
    sources, local, _ = sampler.sample(batch, "cpu")
    full_edges = torch.cat((edge[:, edge[0] != edge[1]],
                            torch.arange(5).repeat(2, 1)), dim=1)
    full_output = model.convolutions["ppi"][0]((raw, raw), full_edges)[batch]
    sampled_output = model.convolutions["ppi"][0]((raw[sources], raw[batch]), local)
    assert torch.allclose(full_output, sampled_output, atol=1e-5), "Mini-batch graph changes GAT output"
    pred = model(batch, raw, raw, samplers, True)
    assert pred.shape == (3,) and torch.isfinite(pred).all()
    pred.square().mean().backward()
    assert model.fusion[-1].weight.grad is not None
    for variant in VARIANTS:
        tested = OriginalMLPWithGraph(43, 0.1, variant)
        output = tested(batch, raw, raw, samplers, True)
        assert output.shape == (3,) and torch.isfinite(output).all(), variant
        output.square().mean().backward()
        assert tested.fusion[-1].weight.grad is not None, variant
    deep = OriginalMLPWithGraph(43, 0.1, "gatv22_qv")
    with torch.no_grad():
        layer = deep.convolutions["ppi"]
        first_full = F.elu(layer[0]((raw, raw), full_edges))
        expected = F.elu(layer[1]((first_full, first_full), full_edges))[batch]
        observed, _ = deep.graph_output("ppi", batch, raw, sampler)
    assert torch.allclose(expected, observed, atol=1e-5), "Two-hop sampling changes GAT output"


def run(species, seed, mode, args):
    manifest, phases, labels, norm, mean, std, manifest_path = load_split(species, seed)
    output = args.output_dir / species / mode / f"seed_{seed}"
    result_path = output / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    task = build_task(species, seed, args.output_dir / "splits" / species / f"seed_{seed}")
    cache = graph_features(species, task, HERE / "Results_Enformer_CAGE_Graph")
    target_ids = manifest["gene_id"].astype(str).tolist()
    index = {gene: i for i, gene in enumerate(task["genes"])}
    if len(index) != len(task["genes"]) or set(target_ids) != set(task["genes"][:len(target_ids)]):
        raise ValueError(f"{species}: old target manifest differs from current graph nodes")
    graph_target = torch.tensor([index[gene] for gene in target_ids], dtype=torch.long)
    raw = cache["x"].float()
    train_x = raw[graph_target[phases["train"]]]
    feature_mean = train_x.mean(0)
    feature_std = train_x.std(0, unbiased=False).clamp_min(1e-4)
    graph_input = ((raw - feature_mean) / feature_std).clamp(-20, 20)
    graph = (controlled_graph(task["graph"], "randomized_graph", seed,
                              len(task["genes"]), graph_target)
             if mode == "randomized_graph" else task["graph"])
    samplers = {name: IncomingSampler(graph[name][0], len(task["genes"]))
                for name in ("ppi", "tf")}
    set_seed(seed)
    device = torch.device(args.device)
    model = OriginalMLPWithGraph(raw.shape[1], args.dropout, args.variant).to(device)
    raw, graph_input = raw.to(device), graph_input.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5)
    y = torch.as_tensor(norm, dtype=torch.float32)

    def loader(phase, shuffle=False):
        return DataLoader(TensorDataset(torch.as_tensor(phases[phase], dtype=torch.long)),
                          batch_size=args.batch_size, shuffle=shuffle, drop_last=False)

    train_loader, val_loader, test_loader = loader("train", True), loader("val"), loader("test")
    use_graph = mode != "sequence_only"

    def evaluate(data):
        model.eval()
        errors, predictions = [], []
        with torch.inference_mode():
            for (positions,) in data:
                ids = graph_target[positions].to(device)
                pred = model(ids, raw, graph_input, samplers, use_graph).float().cpu()
                errors.append(torch.sum((pred - y[positions]) ** 2).item())
                predictions.append(pred)
        return sum(errors) / len(data.dataset), torch.cat(predictions).numpy()

    history, best_state, best_loss, stale = [], None, float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_error = 0.0
        for (positions,) in train_loader:
            ids = graph_target[positions].to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(ids, raw, graph_input, samplers, use_graph).view(-1)
            loss = F.mse_loss(pred, y[positions].to(device))
            loss.backward()
            optimizer.step()
            train_error += loss.item() * len(positions)
        val_loss, _ = evaluate(val_loader)
        scheduler.step(val_loss)
        history.append({"epoch": epoch, "train_loss": train_error / len(train_loader.dataset),
                        "val_loss": val_loss, "lr": optimizer.param_groups[0]["lr"]})
        if epoch == 1 or epoch % 10 == 0:
            print(f"{species}/{mode}/seed_{seed}: epoch={epoch} val_mse={val_loss:.5f}", flush=True)
        if val_loss < best_loss - 1e-7:
            best_loss, best_state, best_epoch, stale = val_loss, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            stale += 1
        if stale >= args.patience:
            break
    if best_state is None:
        raise RuntimeError(f"{species}/{mode}/seed_{seed}: no finite validation checkpoint")
    model.load_state_dict(best_state)
    _, pred_norm = evaluate(test_loader)
    truth = labels[phases["test"]]
    prediction = pred_norm * std + mean
    metrics = score(truth, prediction)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, output / "best.pt")
    pd.DataFrame(history).to_csv(output / "history.csv", index=False)
    pd.DataFrame({"gene_id": np.asarray(target_ids)[phases["test"]],
                  "label": truth, "prediction": prediction}).to_csv(
                      output / "test_predictions.csv", index=False)
    result = {"species": species, "mode": mode, "seed": seed, "variant": args.variant,
              "metrics": metrics,
              "best_epoch": best_epoch, "epochs_ran": len(history), "best_val_loss": best_loss,
              "target_manifest": str(manifest_path),
              "training": {"epochs": args.epochs, "batch_size": args.batch_size,
                           "learning_rate": args.learning_rate, "weight_decay": args.weight_decay,
                           "patience": args.patience, "dropout": args.dropout,
                           "label_standardization": "train only", "augmentation": False,
                           "mlp_input": "original raw CAGE features",
                           "graph_input": "train-only zscore, clipped to [-20,20]" if use_graph else None}}
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"{species}/{mode}/seed_{seed}: R2={metrics['r2']:.4f} "
          f"PCC={metrics['pearson']:.4f} SCC={metrics['spearman']:.4f}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", nargs="+", choices=("human", "mouse"), default=["human", "mouse"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 456, 1024])
    parser.add_argument("--modes", nargs="+", choices=("sequence_only", "hgnt", "randomized_graph"),
                        default=["sequence_only", "hgnt"])
    parser.add_argument("--variant", choices=tuple(VARIANTS), default="gatv2_qv")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output_dir", type=Path, default=HERE / "Results_Enformer_Original_MiniBatch_Graph")
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    verify_sampler()
    if args.smoke_test:
        print("Original Enformer mini-batch graph smoke test passed", flush=True)
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {name: getattr(args, name) for name in (
        "species", "seeds", "epochs", "batch_size", "learning_rate", "weight_decay",
        "dropout", "patience")}
    if args.variant != "gatv2_qv":
        config["variant"] = args.variant
    path = args.output_dir / "training_config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError(f"Configuration changed: {path}")
    path.write_text(json.dumps(config, indent=2) + "\n")
    for species in args.species:
        for seed in args.seeds:
            for mode in args.modes:
                run(species, seed, mode, args)
                rows = []
                for result_path in args.output_dir.glob("*/**/seed_*/result.json"):
                    result = json.loads(result_path.read_text())
                    rows.append({"species": result["species"], "mode": result["mode"],
                                 "variant": result.get("variant", "gatv2_qv"),
                                 "seed": result["seed"], **result["metrics"]})
                frame = pd.DataFrame(rows).sort_values(["species", "mode", "seed"])
                frame.to_csv(args.output_dir / "performance_by_seed.csv", index=False)
                summary = frame.groupby(["species", "mode"]).agg(
                    seeds_completed=("seed", "count"), r2_mean=("r2", "mean"), r2_sd=("r2", "std"),
                    pearson_mean=("pearson", "mean"), pearson_sd=("pearson", "std"),
                    spearman_mean=("spearman", "mean"), spearman_sd=("spearman", "std"))
                summary.to_csv(args.output_dir / "performance_mean_std.csv")
    print("Finished original mini-batch Enformer graph comparison", flush=True)


if __name__ == "__main__":
    main()
