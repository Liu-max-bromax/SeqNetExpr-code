#!/usr/bin/env python3
"""Compare frozen DNA encoders under one sequence head and one HGNT graph head."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.utils import softmax as segment_softmax
from torch_geometric.utils import coalesce


HERE = Path(__file__).resolve().parent
ALL = HERE.parent
sys.path.insert(0, str(ALL / "new_plant"))
from train_HGNT_two_graph_sources import load_graphs, load_species, load_tissue

# Both projects use an absolute import named chromosome_split with different APIs.
sys.modules.pop("chromosome_split", None)
sys.path.insert(0, str(ALL / "new_human_mouse"))
from train_HGNT_new_graphs import load_task, remap_graph, training
from train_HGNT_plant_qv_width import PlantStyleQV
sys.path.insert(0, str(ALL / "new_crayfish"))
from single_ppi_qv import SinglePPIQV
from string_ppi_backbone_task import load_task as load_crayfish_task


MODELS = ("reference", "dnabert2", "gena", "hyenadna", "plantcad2")
SPECIES = ("human", "mouse", "zea", "sol", "ara", "sor", "crayfish")
GRAPH_CONTROLS = ("ppi_only", "tf_only", "graph_no_edges", "randomized_graph")


def initialized(factory, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return factory()


def load_windows(model, species, expected_genes, reference_features, features_dir):
    if model == "reference":
        x = reference_features.float().contiguous()
        n = len(expected_genes)
        return {"x": x, "gene_index": torch.arange(n),
                "region": torch.full((n,), 2, dtype=torch.long),
                "source": "existing frozen NT/AgroNT mean-pooled cache"}
    directory = features_dir / model / species
    config = json.loads((directory / "config.json").read_text())
    if config["n_genes"] != len(expected_genes):
        raise ValueError(f"{directory}: incomplete feature extraction")
    ids, matrices, regions, counts = [], [], [], []
    for path in sorted(directory.glob("chunk_*.pt")):
        chunk = torch.load(path, map_location="cpu", weights_only=False)
        ids.extend(chunk["gene_ids"])
        matrix = chunk["window_x"]
        offsets = chunk["offsets"]
        bp = chunk["window_bp"]
        if matrix.ndim != 2 or offsets[0] != 0 or offsets[-1] != len(matrix):
            raise ValueError(f"Malformed window chunk: {path}")
        if not torch.isfinite(matrix).all():
            raise ValueError(f"Non-finite window chunk: {path}")
        matrices.append(matrix)
        counts.extend((offsets[1:] - offsets[:-1]).tolist())
        regions.extend([0 if stop <= 3000 else 1 if start >= 3000 else 2
                        for start, stop in bp.tolist()])
    if ids != list(expected_genes):
        raise ValueError(f"{directory}: feature genes/order differ from graph nodes")
    if any(count < 1 for count in counts):
        raise ValueError("Every gene requires at least one window")
    index = torch.repeat_interleave(torch.arange(len(ids)), torch.tensor(counts))
    x = torch.cat(matrices).float()
    if len(index) != len(x):
        raise ValueError("Window offsets and matrix rows disagree")
    return {"x": x, "gene_index": index,
            "region": torch.tensor(regions, dtype=torch.long),
            "source": str(directory)}


class WindowAggregator(nn.Module):
    def __init__(self, input_dim, hidden_dim=512, seed=42):
        super().__init__()
        self.project = initialized(
            lambda: nn.Sequential(nn.Linear(input_dim, hidden_dim),
                                  nn.LayerNorm(hidden_dim), nn.GELU()), seed + 101)
        self.region = initialized(lambda: nn.Embedding(3, hidden_dim), seed + 102)
        self.score = initialized(lambda: nn.Linear(hidden_dim, 1), seed + 103)

    def forward(self, x, gene_index, region, n_genes):
        projected = self.project(x)
        positioned = projected + self.region(region)
        scores = self.score(torch.tanh(positioned)).squeeze(-1).float()
        weights = segment_softmax(scores, gene_index, num_nodes=n_genes)
        result = projected.new_zeros((n_genes, projected.shape[1]))
        result.index_add_(0, gene_index, projected * weights.to(projected.dtype).unsqueeze(-1))
        return result


class BackboneRegressor(nn.Module):
    def __init__(self, input_dim, mode, dropout, seed, single_ppi=False):
        super().__init__()
        self.aggregate = WindowAggregator(input_dim, seed=seed)
        self.mode = mode
        if mode == "sequence_only":
            self.downstream = initialized(lambda: training.DeepRegressor(512, dropout),
                                          seed + 201)
        elif mode in ("hgnt", "unified_graph", *GRAPH_CONTROLS):
            graph_head = SinglePPIQV if single_ppi or mode == "unified_graph" else PlantStyleQV
            self.downstream = initialized(lambda: graph_head(512, 512, dropout),
                                          seed + 202)
            self.downstream.projection = nn.Identity()
        else:
            raise ValueError(f"Unknown downstream mode {mode}")

    def forward(self, windows, graph):
        node_x = self.aggregate(windows["x"], windows["gene_index"],
                                windows["region"], windows["n_genes"])
        if self.mode == "sequence_only":
            return self.downstream(node_x).reshape(-1)
        if self.mode == "unified_graph":
            edges = coalesce(torch.cat([graph[name][0] for name in ("ppi", "tf")], dim=1),
                             num_nodes=node_x.shape[0])
            graph = {"ppi": (edges, torch.ones(edges.shape[1], device=edges.device))}
        return self.downstream(node_x, graph, None).reshape(-1)


def smoke_test():
    torch.manual_seed(13)
    small = BackboneRegressor(24, "hgnt", 0.3, seed=13)
    large = BackboneRegressor(96, "hgnt", 0.3, seed=13)
    for key, weight in small.downstream.state_dict().items():
        assert torch.equal(weight, large.downstream.state_dict()[key]), key
    for key in ("region.weight", "score.weight", "score.bias"):
        assert torch.equal(small.aggregate.state_dict()[key],
                           large.aggregate.state_dict()[key]), key
    n = 6
    windows = {"x": torch.randn(11, 24),
               "gene_index": torch.tensor([0, 0, 1, 2, 2, 3, 3, 4, 4, 4, 5]),
               "region": torch.tensor([0, 1, 2, 0, 1, 0, 1, 0, 0, 1, 2]),
               "n_genes": n}
    edge = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    graph = {name: (edge, torch.ones(edge.shape[1])) for name in ("ppi", "tf")}
    for mode in ("sequence_only", "hgnt"):
        model = BackboneRegressor(24, mode, 0.3, seed=13)
        prediction = model(windows, graph)
        assert prediction.shape == (n,) and torch.isfinite(prediction).all()
        prediction.square().mean().backward()
        assert model.aggregate.project[0].weight.grad is not None
        assert model.aggregate.score.weight.grad is not None
        if mode == "hgnt":
            assert model.downstream.convolutions["ppi"].lin_l.weight.grad is not None
    single = BackboneRegressor(24, "hgnt", 0.3, seed=13, single_ppi=True)
    prediction = single(windows, {"ppi": graph["ppi"]})
    assert prediction.shape == (n,) and torch.isfinite(prediction).all()
    prediction.square().mean().backward()
    assert single.downstream.convolution.lin_l.weight.grad is not None
    unified = BackboneRegressor(24, "unified_graph", 0.3, seed=13)
    prediction = unified(windows, graph)
    assert prediction.shape == (n,) and torch.isfinite(prediction).all()
    prediction.square().mean().backward()
    assert unified.downstream.convolution.lin_l.weight.grad is not None


def build_task(species, seed, output_dir):
    if species == "crayfish":
        task = load_crayfish_task(seed)
        return task
    if species in ("human", "mouse"):
        dataset, audit = load_task(species, output_dir / "data",
                                   context_mode="all_graph_neighbors", split_seed=seed)
        return {"genes": dataset.gene_ids, "reference": dataset.embeddings,
                "labels_raw": dataset.labels_raw, "indices": dataset.indices,
                "graph": dataset.graph_views["train"], "audit": audit}
    data = load_species(species)
    graph, graph_audit = load_graphs(species, "new", data["genes"])
    return {"genes": data["genes"], "reference": data["features"],
            "graph": {name: (edges, torch.ones(edges.shape[1]))
                      for name, edges in graph.items()},
            "chromosomes": data["chromosomes"], "graph_audit": graph_audit}


def task_labels(species, tissue, seed, task):
    if species in ("human", "mouse", "crayfish"):
        return task["labels_raw"], task["indices"], task["audit"]
    labels, indices, audit = load_tissue(species, tissue, task["genes"],
                                         task["chromosomes"], seed)
    return labels, indices, audit


def restrict_ppi_score(task, species, min_score):
    if min_score == 700:
        return
    path = (HERE / "string_low_threshold/graphs" / f"{species}_ppi_min{min_score}.pt"
            if min_score < 700 else
            ALL / "cross_species_v2/network_sources/processed/graphs" / f"{species}_ppi_strict.pt")
    source = torch.load(path, map_location="cpu", weights_only=False)
    scores = source["edge_weight"].float()
    if len(scores) != source["edge_index"].shape[1] or not torch.isfinite(scores).all():
        raise ValueError(f"Invalid STRING score alignment: {path}")
    keep = scores >= min_score / 1000
    filtered = {**source, "edge_index": source["edge_index"][:, keep],
                "edge_weight": scores[keep]}
    if species in ("human", "mouse"):
        target_count = task["audit"]["target_count"]
        task["graph"]["ppi"], stats = remap_graph(
            filtered, species, task["genes"], target_count=target_count)
        retained = stats["unique_source_edges_retained"]
    else:
        if list(source["gene_ids"]) != task["genes"]:
            raise ValueError(f"STRING gene order mismatch: {species}")
        edges = filtered["edge_index"]
        edges = edges[:, edges[0] != edges[1]]
        edges = coalesce(torch.cat((edges, edges.flip(0)), dim=1),
                         num_nodes=len(task["genes"]))
        task["graph"]["ppi"] = (edges, torch.ones(edges.shape[1]))
        retained = int(keep.sum())
    audit = task["audit"] if "audit" in task else task.setdefault("graph_audit", {})
    audit["applied_ppi_min_score"] = min_score
    audit["filtered_ppi_source_edges"] = retained


def controlled_graph(graph, mode, seed, n_nodes, target_indices):
    if mode not in GRAPH_CONTROLS:
        return graph
    empty = lambda edges: (edges.new_empty((2, 0)),
                           graph[next(iter(graph))][1].new_empty((0,)))
    if mode in ("ppi_only", "tf_only", "graph_no_edges"):
        return {name: value if mode == f"{name}_only" else empty(value[0])
                for name, value in graph.items()}
    # Permute IDs within target and context roles: topology and degree distribution
    # remain exact, while biological gene-to-edge assignments are destroyed.
    generator = torch.Generator(device="cpu").manual_seed(seed + 19073)
    target_mask = torch.zeros(n_nodes, dtype=torch.bool)
    target_mask[target_indices.cpu()] = True
    permutation = torch.arange(n_nodes)
    for mask in (target_mask, ~target_mask):
        ids = torch.where(mask)[0]
        permutation[ids] = ids[torch.randperm(len(ids), generator=generator)]
    return {name: (permutation[edge.cpu()].to(edge.device), weight)
            for name, (edge, weight) in graph.items()}


def train_run(args, model_name, species, tissue, seed, mode, task, cache,
              model_factory=None, experiment_config=None):
    output = args.output_dir / model_name / species / tissue / mode / f"seed_{seed}"
    result_path = output / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    training.set_seed(seed)
    labels_cpu, split_cpu, split_audit = task_labels(species, tissue, seed, task)
    mean = labels_cpu[split_cpu["train"]].mean().item()
    std = labels_cpu[split_cpu["train"]].std(unbiased=False).item()
    if not np.isfinite(std) or std <= 0:
        raise ValueError("Invalid train-only label standard deviation")
    device = torch.device(args.device)
    windows = {key: value.to(device) if isinstance(value, torch.Tensor) else value
               for key, value in cache.items() if key != "source"}
    windows["n_genes"] = len(task["genes"])
    indices = {name: values.to(device) for name, values in split_cpu.items()}
    target_indices = torch.cat(list(split_cpu.values()))
    graph_cpu = controlled_graph(task["graph"], mode, seed, len(task["genes"]), target_indices)
    graph = {name: (edges.to(device), weights.to(device))
             for name, (edges, weights) in graph_cpu.items()}
    if args.feature_normalization == "train_zscore":
        train_nodes = torch.zeros(len(task["genes"]), dtype=torch.bool, device=device)
        train_nodes[indices["train"]] = True
        train_windows = windows["x"][train_nodes[windows["gene_index"]]]
        feature_mean = train_windows.mean(dim=0)
        feature_std = train_windows.std(dim=0, unbiased=False).clamp_min(1e-4)
        windows["x"] = (windows["x"] - feature_mean) / feature_std
    labels = ((labels_cpu.to(device) - mean) / std)
    model = (model_factory(windows["x"].shape[1], mode, args.dropout, seed)
             if model_factory is not None else
             BackboneRegressor(windows["x"].shape[1], mode, args.dropout, seed,
                               single_ppi=species == "crayfish")).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=args.lr_patience, min_lr=args.min_lr)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    best_loss, best_epoch, stale, best_state = float("inf"), 0, 0, None
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            pred = model(windows, graph)
            loss = F.mse_loss(pred[indices["train"]].float(), labels[indices["train"]].float())
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        model.eval()
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16,
                                             enabled=device.type == "cuda"):
            val_pred = model(windows, graph)
            val = float(F.mse_loss(val_pred[indices["val"]].float(),
                                   labels[indices["val"]].float()))
        scheduler.step(val)
        history.append({"epoch": epoch, "train_mse": float(loss.detach()),
                        "val_mse": val, "lr": optimizer.param_groups[0]["lr"]})
        if val < best_loss:
            best_loss, best_epoch, stale = val, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if epoch == 1 or epoch % 25 == 0:
            print(f"{model_name}/{species}/{tissue}/{mode}/{seed} "
                  f"epoch={epoch} val_mse={val:.5f}", flush=True)
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16,
                                         enabled=device.type == "cuda"):
        test_pred = model(windows, graph)[indices["test"]].float().cpu().numpy()
    test_pred = test_pred * std + mean
    truth = labels_cpu[split_cpu["test"]].numpy()
    metric = training.metrics(truth, test_pred)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(output / "history.csv", index=False)
    pd.DataFrame({"gene_id": [task["genes"][i] for i in split_cpu["test"].tolist()],
                  "label": truth, "prediction": test_pred}).to_csv(
                      output / "test_predictions.csv", index=False)
    result = {"model": model_name, "species": species, "tissue": tissue,
              "mode": mode, "seed": seed, "metrics": metric, "best_epoch": best_epoch,
              "epochs_ran": len(history), "best_val_mse": best_loss,
              "total_seconds": time.perf_counter() - started,
              "n_parameters": sum(p.numel() for p in model.parameters()),
              "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3
              if device.type == "cuda" else None,
              "feature_source": cache["source"], "split_audit": split_audit,
              "plant_expression_source": args.plant_expression_source
              if species not in ("human", "mouse", "crayfish") else None,
              "feature_normalization": args.feature_normalization,
              "configuration": {"frozen_encoder": True,
                                "trainable_window_aggregator": "linear-LN-GELU; region-aware attention",
                                "initialization": "independent fixed submodule seeds; downstream equal across encoders",
                                "graph": "none" if mode == "sequence_only" else
                                         ("merged audited PPI/TF one-layer four-head GATv2"
                                          if mode == "unified_graph" else
                                          "STRING PPI-only one-layer four-head GATv2"
                                          if species == "crayfish" else
                                          "audited PPI/TF one-layer four-head GATv2"),
                                "graph_fusion": "graph Q/V, sequence K, sigmoid concat MLP residual"
                                if mode == "hgnt" else
                                "merged graph Q/V, sequence K, sigmoid MLP residual"
                                if mode == "unified_graph" else None,
                                "labels": "train-standardized expression",
                                "loss": "MSE", "epochs": args.epochs,
                                "learning_rate": args.learning_rate,
                                "weight_decay": args.weight_decay,
                                "dropout": args.dropout,
                                "patience": args.patience}}
    if experiment_config is not None:
        result["configuration"].update(experiment_config)
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"{model_name}/{species}/{tissue}/{mode}/{seed}: "
          f"R2={metric['r2']:.4f} PCC={metric['pearson']:.4f} "
          f"SCC={metric['spearman']:.4f}", flush=True)
    return result


def summarize(output_dir):
    rows = []
    for path in output_dir.glob("*/*/*/*/seed_*/result.json"):
        result = json.loads(path.read_text())
        rows.append({"model": result["model"], "species": result["species"],
                     "tissue": result["tissue"], "mode": result["mode"],
                     "seed": result["seed"], **result["metrics"]})
    if not rows:
        return
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "performance_by_seed.csv", index=False)
    summary = frame.groupby(["model", "species", "tissue", "mode"]).agg(
        n_seeds=("seed", "count"),
        **{f"{metric}_{stat}": (metric, stat)
           for metric in ("r2", "pearson", "spearman") for stat in ("mean", "std")},
    ).reset_index()
    summary.to_csv(output_dir / "performance_mean_std.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--species", required=True, nargs="+", choices=(*SPECIES, "all"))
    parser.add_argument("--tissues", nargs="+", choices=("leaf", "root"),
                        default=["leaf", "root"])
    parser.add_argument("--modes", nargs="+", choices=("sequence_only", "hgnt", "unified_graph", *GRAPH_CONTROLS),
                        default=["sequence_only", "hgnt"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 456, 1024])
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr_patience", type=int, default=5)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--features_dir", type=Path,
                        default=HERE / "features_masked_unk_v2")
    parser.add_argument("--plant_expression_source", choices=("external", "original"),
                        default="external")
    parser.add_argument("--crayfish_min_score", type=int, default=700)
    parser.add_argument("--ppi_min_score", type=int, default=700)
    parser.add_argument("--feature_normalization", choices=("none", "train_zscore"),
                        default="train_zscore")
    parser.add_argument("--output_dir", type=Path,
                        default=HERE / "Results_Backbone_Comparison_Zscore_FixedInit")
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()
    smoke_test()
    if args.smoke_test:
        print("Window aggregator and both downstream heads passed smoke test", flush=True)
        return
    torch.set_num_threads(4)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "epochs": args.epochs, "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay, "dropout": args.dropout,
        "patience": args.patience, "lr_patience": args.lr_patience,
        "min_lr": args.min_lr,
        "plant_expression_source": args.plant_expression_source,
        "crayfish_min_score": args.crayfish_min_score,
        "ppi_min_score": args.ppi_min_score,
        "features_dir": str(args.features_dir.resolve()),
        "feature_normalization": args.feature_normalization,
        "initialization": "independent fixed submodule seeds v1",
        "architecture": (
            "window-attention-512 + unified PPI/TF SinglePPIQV one-layer GATv2"
            if args.modes == ["unified_graph"] else
            "window-attention-512 + SinglePPIQV one-layer GATv2 / sequence-only"
            if args.species == ["crayfish"] else
            "window-attention-512 + PlantStyleQV one-layer GATv2 / sequence-only"),
    }
    config_path = args.output_dir / "run_config.json"
    if config_path.exists():
        previous_config = json.loads(config_path.read_text())
        previous_config.setdefault("feature_normalization", "none")
        previous_config.setdefault("crayfish_min_score", 700)
        previous_config.setdefault("ppi_min_score", 700)
        if previous_config != run_config:
            raise ValueError(f"Training configuration differs from existing results: {config_path}")
    config_path.write_text(json.dumps(run_config, indent=2) + "\n")
    species_list = SPECIES if "all" in args.species else args.species
    if args.crayfish_min_score != 700 and species_list != ["crayfish"]:
        parser.error("A nondefault crayfish score threshold requires --species crayfish")
    if args.ppi_min_score != 700 and "crayfish" in species_list:
        parser.error("Use --crayfish_min_score for crayfish")
    if args.ppi_min_score not in (500, 600, 700, 800, 900, 950):
        parser.error("--ppi_min_score must be one of 500, 600, 700, 800, 900, 950")
    if args.ppi_min_score < 700 and any(s in ("human", "mouse") for s in species_list):
        parser.error("Sub-700 STRING graph caches are available only for plants")
    for species in species_list:
        if species == "crayfish" and any(mode in args.modes for mode in ("unified_graph", "tf_only")):
            raise ValueError("A single-PPI species has no TF or distinct unified-graph ablation")
        if species not in ("human", "mouse", "crayfish"):
            os.environ["PLANT_EXPRESSION_SOURCE"] = args.plant_expression_source
        tissues = ["expression"] if species in ("human", "mouse", "crayfish") else args.tissues
        for seed in args.seeds:
            task_dir = args.output_dir / "splits" / species / f"seed_{seed}"
            task = build_task(species, seed, task_dir)
            if species != "crayfish":
                restrict_ppi_score(task, species, args.ppi_min_score)
            if species == "crayfish" and args.crayfish_min_score != 700:
                edge_table = pd.read_csv(
                    ALL / "new_crayfish/Results_STRING_PPI_Only/network/ppi_edges.tsv",
                    sep="\t")
                mask = torch.from_numpy(
                    (edge_table["score"].to_numpy() >= args.crayfish_min_score))
                mask = torch.cat((mask, mask))
                edge_index, weights = task["graph"]["ppi"]
                if mask.numel() != edge_index.shape[1]:
                    raise ValueError("Crayfish STRING edge scores and graph disagree")
                task["graph"]["ppi"] = edge_index[:, mask], weights[mask]
                task["audit"]["applied_min_score"] = args.crayfish_min_score
                task["audit"]["filtered_undirected_edges"] = int(mask.sum() // 2)
            cache = load_windows(args.model, species, task["genes"], task["reference"],
                                 args.features_dir)
            for tissue in tissues:
                for mode in args.modes:
                    train_run(args, args.model, species, tissue, seed, mode, task, cache)
                    summarize(args.output_dir)


if __name__ == "__main__":
    main()
