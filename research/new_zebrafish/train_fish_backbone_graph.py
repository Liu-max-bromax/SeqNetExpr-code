"""Compare four DNA encoders with matched fish graph controls."""

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train_multistage import (HERE, evaluate_regression, load_data, load_graph,
                              set_seed)

sys.path.insert(0, str(HERE.parent / "encoder_baselines"))
from train_backbone_comparison import WindowAggregator, initialized, load_windows  # noqa: E402
from run_plantcad2_graph_grid import PlantCAD2Variant, graph_depth  # noqa: E402
from train_backbone_comparison import training  # noqa: E402


MODELS = ("reference", "dnabert2", "gena", "hyenadna")
ARCHITECTURES = tuple(f"{operator}_{fusion}"
                      for operator in ("gcn", "gcn2", "gatv2", "gatv22", "sage", "sage2")
                      for fusion in ("qv", "concat", "softmax"))
GRAPH_CONTROLS = ("empty_graph", "randomized_graph", "ppi_only", "tf_only")
GRAPH_MODES = (*ARCHITECTURES, *GRAPH_CONTROLS)


def output_head(dropout, seed, n_outputs):
    head = initialized(lambda: training.DeepRegressor(512, dropout), seed + 201)
    head.net[-1] = initialized(lambda: nn.Linear(128, n_outputs), seed + 501)
    return head


class FishWindowRegressor(nn.Module):
    def __init__(self, input_dim, mode, dropout, seed, n_outputs):
        super().__init__()
        self.mode = mode
        self.n_outputs = n_outputs
        if mode == "sequence_only":
            self.aggregate = WindowAggregator(input_dim, seed=seed)
            self.head = output_head(dropout, seed, n_outputs)
        elif mode in GRAPH_MODES:
            variant = mode if mode in ARCHITECTURES else "gcn2_qv"
            self.graph_model = PlantCAD2Variant(input_dim, "hgnt", dropout,
                                                seed, variant)
            self.graph_model.downstream.head = output_head(dropout, seed, n_outputs)
        else:
            raise ValueError(mode)

    def forward(self, windows, graphs):
        if self.mode in GRAPH_MODES:
            return self.graph_model(windows, graphs).reshape(windows["n_genes"], self.n_outputs)
        sequence = self.aggregate(windows["x"], windows["gene_index"],
                                  windows["region"], windows["n_genes"])
        return self.head(sequence)


def train_one(model_name, mode, seed, genes, cache, graphs_cpu, args):
    output = args.output_dir / model_name / mode / f"seed_{seed}"
    result_path = output / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    set_seed(seed)
    labels_cpu, stage_cols, splits_cpu, chroms = load_data(seed, genes, args.labels_file)
    n_outputs = len(stage_cols)
    train_labels = labels_cpu[splits_cpu["train"]]
    mean = train_labels.mean(0)
    std = train_labels.std(0, unbiased=False)
    if not torch.isfinite(std).all() or (std <= 0).any():
        raise ValueError("Invalid training-stage label variance")
    device = torch.device(args.device)
    windows = {key: value.to(device) if isinstance(value, torch.Tensor) else value
               for key, value in cache.items() if key != "source"}
    windows["n_genes"] = len(genes)
    splits = {key: value.to(device) for key, value in splits_cpu.items()}
    train_nodes = torch.zeros(len(genes), dtype=torch.bool, device=device)
    train_nodes[splits["train"]] = True
    train_windows = windows["x"][train_nodes[windows["gene_index"]]]
    feature_mean = train_windows.mean(0)
    feature_std = train_windows.std(0, unbiased=False).clamp_min(1e-4)
    windows["x"] = (windows["x"] - feature_mean) / feature_std
    if not torch.isfinite(windows["x"]).all():
        raise ValueError("Non-finite standardized windows")
    labels = ((labels_cpu - mean) / std).to(device)
    graphs = {name: (edges.to(device), torch.ones(edges.shape[1], device=device))
              for name, edges in graphs_cpu.items()}
    if mode == "empty_graph":
        graphs = {name: (edges.new_empty((2, 0)), weight.new_empty((0,)))
                  for name, (edges, weight) in graphs.items()}
    elif mode in ("ppi_only", "tf_only"):
        graphs = {name: value if name == mode.removesuffix("_only") else
                  (value[0].new_empty((2, 0)), value[1].new_empty((0,)))
                  for name, value in graphs.items()}
    elif mode == "randomized_graph":
        generator = torch.Generator(device="cpu").manual_seed(seed + 19073)
        permutation = torch.randperm(len(genes), generator=generator).to(device)
        graphs = {name: (permutation[edges], weight)
                  for name, (edges, weight) in graphs.items()}
    model = FishWindowRegressor(windows["x"].shape[1], mode, args.dropout,
                                seed, n_outputs).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=args.lr_patience,
        min_lr=args.min_lr)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_loss, best_epoch, stale, best_state = float("inf"), 0, 0, None
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            prediction = model(windows, graphs)
            loss = F.mse_loss(prediction[splits["train"]].float(),
                              labels[splits["train"]])
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        model.eval()
        with torch.no_grad(), torch.autocast(device_type=device.type,
                                             dtype=torch.float16,
                                             enabled=device.type == "cuda"):
            val = float(F.mse_loss(model(windows, graphs)[splits["val"]].float(),
                                   labels[splits["val"]]))
        scheduler.step(val)
        history.append({"epoch": epoch, "train_mse": float(loss.detach()),
                        "val_mse": val, "lr": optimizer.param_groups[0]["lr"]})
        if val < best_loss:
            best_loss, best_epoch, stale = val, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if epoch == 1 or epoch % 25 == 0:
            print(f"{model_name}/{mode}/seed={seed} epoch={epoch} val={val:.5f}",
                  flush=True)
        if stale >= args.patience:
            break
    if best_state is None:
        raise RuntimeError("No finite validation checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad(), torch.autocast(device_type=device.type,
                                         dtype=torch.float16,
                                         enabled=device.type == "cuda"):
        pred = model(windows, graphs)[splits["test"]].float().cpu() * std + mean
    truth = labels_cpu[splits_cpu["test"]]
    stage_metrics = {col.removeprefix("log2_mean_tpm_plus_1__"):
                     evaluate_regression(truth[:, j].numpy(), pred[:, j].numpy())
                     for j, col in enumerate(stage_cols)}
    keys = ("r2", "pearson_corr", "spearman_corr")
    macro = {key: float(np.mean([row[key] for row in stage_metrics.values()]))
             for key in keys}
    output.mkdir(parents=True, exist_ok=True)
    with (output / "history.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=history[0])
        writer.writeheader()
        writer.writerows(history)
    with (output / "test_predictions.tsv").open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["gene_id"] + [f"true__{s}" for s in stage_metrics] +
                        [f"pred__{s}" for s in stage_metrics])
        for i, index in enumerate(splits_cpu["test"]):
            writer.writerow([genes[int(index)]] + truth[i].tolist() + pred[i].tolist())
    result = {"model": model_name, "mode": mode, "seed": seed,
              "macro_metrics": macro, "stage_metrics": stage_metrics,
              "best_epoch": best_epoch, "epochs_ran": len(history),
              "best_val_mse": best_loss, "seconds": time.perf_counter() - started,
              "target_counts": {key: len(value) for key, value in splits.items()},
              "chromosomes": {key: sorted(value, key=int) for key, value in chroms.items()},
              "configuration": {"frozen_encoder": True,
                                "feature_source": cache["source"],
                                "window_aggregator": "512-d region-aware attention",
                                "head": f"shared-initialization 512-256-128-{n_outputs} MLP",
                                "graph": "none" if mode == "sequence_only" else
                                         "same graph head, zero edges" if mode == "empty_graph" else
                                         "node-ID permutation, topology preserved" if mode == "randomized_graph" else
                                         f"{mode.removesuffix('_only')} edges only" if mode in ("ppi_only", "tf_only") else
                                         "STRING700 PPI + TFLink TF, complete prior view",
                                "operator": None if mode == "sequence_only" else
                                            mode.split("_")[0] if mode in ARCHITECTURES else "gcn2",
                                "graph_depth": None if mode == "sequence_only" else
                                               graph_depth(mode.split("_")[0]) if mode in ARCHITECTURES else 2,
                                "fusion": None if mode == "sequence_only" else
                                          mode.split("_")[1] if mode in ARCHITECTURES else "qv",
                                "feature_normalization": "train-window zscore",
                                "label_normalization": "train-target per-stage zscore",
                                "loss": f"equal-weight mean of {n_outputs} outputwise MSE",
                                "labels_file": str(args.labels_file or HERE / "prepared/candidate_labels.tsv"),
                                "epochs": args.epochs, "learning_rate": args.learning_rate,
                                "weight_decay": args.weight_decay,
                                "dropout": args.dropout, "patience": args.patience}}
    temp = result_path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2))
    temp.replace(result_path)
    print(f"DONE {model_name}/{mode}/seed={seed}: macro R2={macro['r2']:.4f}",
          flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--modes", nargs="+", choices=("sequence_only", *GRAPH_MODES),
                        default=["sequence_only", "gcn2_qv"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 456, 1024])
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr-patience", type=int, default=5)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--labels-file", type=Path)
    parser.add_argument("--features-dir", type=Path,
                        default=HERE / "prepared/backbone_windows")
    parser.add_argument("--output-dir", type=Path,
                        default=HERE / "Results_Fish_Backbone_Graph")
    args = parser.parse_args()
    torch.set_num_threads(4)
    reference = torch.load(HERE / "prepared/embeddings/fish_nt_embeddings.pt",
                           map_location="cpu", weights_only=False)
    genes = list(reference["gene_ids"])
    index = {gene: i for i, gene in enumerate(genes)}
    graphs = {"ppi": load_graph(HERE / "prepared/string700_gene_edges.tsv", index, True),
              "tf": load_graph(HERE / "prepared/tflink_tf_target_edges.tsv", index, False)}
    for model_name in args.models:
        cache = load_windows(model_name, "zebrafish", genes, reference["x"],
                             args.features_dir)
        for mode in args.modes:
            for seed in args.seeds:
                train_one(model_name, mode, seed, genes, cache, graphs, args)


if __name__ == "__main__":
    main()
