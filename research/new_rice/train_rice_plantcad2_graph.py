"""Run matched frozen-encoder graph and zero-edge controls on rice tissues."""

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from train_rice_hgnt import (HERE, evaluate_regression, load_graph, load_inputs,
                             load_target_data, save_predictions, set_seed)

sys.path.insert(0, str(HERE.parent / "encoder_baselines"))
from train_backbone_comparison import load_windows  # noqa: E402
from run_plantcad2_graph_grid import PlantCAD2Variant, VARIANTS  # noqa: E402
from plantcad2_extra_operators import OPERATORS, PlantCAD2ExtraOperator  # noqa: E402


def train_one(tissue, seed, genes, cache, graphs_cpu, args):
    variant_name = (f"{args.extra_operator}_concat" if args.extra_operator
                    else args.variant)
    output_root = args.output_dir
    if args.backbone != "plantcad2":
        output_root = output_root / args.backbone
    if variant_name != "gcn2_qv":
        output_root = output_root / variant_name
    if args.graph_mode == "empty":
        output_root = output_root / "empty_graph"
    elif args.graph_mode in ("randomized", "ppi_only", "tf_only"):
        output_root = output_root / ("randomized_graph" if args.graph_mode == "randomized"
                                     else args.graph_mode)
    output = output_root / tissue / f"seed_{seed}"
    result_path = output / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    set_seed(seed)
    labels_cpu, splits_cpu, chroms = load_target_data(
        tissue, seed, {gene: i for i, gene in enumerate(genes)})
    train_labels = labels_cpu[splits_cpu["train"]]
    mean = train_labels.mean().item()
    std = train_labels.std(unbiased=False).item()
    if not np.isfinite(std) or std <= 0:
        raise ValueError("Invalid training label standard deviation")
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
    if args.graph_mode == "empty":
        graphs = {name: (edges.new_empty((2, 0)), weight.new_empty((0,)))
                  for name, (edges, weight) in graphs.items()}
    elif args.graph_mode == "randomized":
        generator = torch.Generator(device="cpu").manual_seed(seed + 19073)
        permutation = torch.randperm(len(genes), generator=generator).to(device)
        graphs = {name: (permutation[edges], weight)
                  for name, (edges, weight) in graphs.items()}
    elif args.graph_mode in ("ppi_only", "tf_only"):
        kept = args.graph_mode.removesuffix("_only")
        graphs = {name: value if name == kept else
                  (value[0].new_empty((2, 0)), value[1].new_empty((0,)))
                  for name, value in graphs.items()}
    if args.extra_operator:
        model = PlantCAD2ExtraOperator(windows["x"].shape[1], args.extra_operator,
                                       "concat", args.dropout, seed, graphs_cpu,
                                       len(genes)).to(device)
    else:
        model = PlantCAD2Variant(windows["x"].shape[1], "hgnt", args.dropout,
                                 seed, args.variant).to(device)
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
            print(f"{args.backbone}/{variant_name}/{tissue}/seed={seed} epoch={epoch} val={val:.5f}",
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
        pred = model(windows, graphs)[splits["test"]].float().cpu().numpy() * std + mean
    truth = labels_cpu[splits_cpu["test"]].numpy()
    metrics = evaluate_regression(truth, pred)
    output.mkdir(parents=True, exist_ok=True)
    save_predictions(output / "test_predictions.csv", genes,
                     splits_cpu["test"].tolist(), truth, pred)
    with (output / "history.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=history[0])
        writer.writeheader()
        writer.writerows(history)
    result = {"model": args.backbone, "mode": variant_name, "graph_mode": args.graph_mode,
              "tissue": tissue,
              "seed": seed, "metrics": metrics, "best_epoch": best_epoch,
              "epochs_ran": len(history), "best_val_mse": best_loss,
              "seconds": time.perf_counter() - started,
              "target_counts": {key: len(value) for key, value in splits.items()},
              "chromosomes": {key: sorted(value, key=int) for key, value in chroms.items()},
              "configuration": {"encoder_frozen": True,
                                "feature_source": cache["source"],
                                "graph": "STRING700 PPI + PlantRegMap TF, complete prior view"
                                if args.graph_mode == "real" else
                                "same graph head, zero edges" if args.graph_mode == "empty" else
                                "node-ID permutation, topology preserved"
                                if args.graph_mode == "randomized" else
                                f"{args.graph_mode.removesuffix('_only')} edges only",
                                "graph_variant": variant_name,
                                "pna_internal_width": 128 if args.extra_operator == "pna1" else None,
                                "appnp_steps": 5 if args.extra_operator == "appnp5" else None,
                                "feature_normalization": "train-window zscore",
                                "label_normalization": "train-target zscore",
                                "loss": "MSE", "epochs": args.epochs,
                                "learning_rate": args.learning_rate,
                                "weight_decay": args.weight_decay,
                                "dropout": args.dropout, "patience": args.patience}}
    temp = result_path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2))
    temp.replace(result_path)
    print(f"DONE {args.backbone}/{variant_name}/{tissue}/seed={seed}: R2={metrics['r2']:.4f}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tissues", nargs="+", choices=("leaf", "root"),
                        default=["leaf", "root"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 456, 1024])
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr-patience", type=int, default=5)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--graph-mode", choices=("real", "empty", "randomized",
                                                  "ppi_only", "tf_only"),
                        default="real")
    parser.add_argument("--variant", choices=VARIANTS, default="gcn2_qv")
    parser.add_argument("--extra-operator", choices=OPERATORS)
    parser.add_argument("--backbone", choices=("plantcad2", "reference", "dnabert2", "gena"),
                        default="plantcad2")
    parser.add_argument("--output-dir", type=Path,
                        default=HERE / "Results_Rice_PlantCAD2_GCN2_QV")
    args = parser.parse_args()
    if args.extra_operator and (args.backbone != "plantcad2" or args.variant != "gcn2_qv"):
        parser.error("Extra operators require PlantCAD2 and the default --variant")
    torch.set_num_threads(4)
    genes, reference = load_inputs(HERE / "prepared/embeddings/rice_agro_embeddings.pt")
    cache = load_windows(args.backbone, "rice", genes, reference,
                         HERE / "prepared/backbone_windows")
    index = {gene: i for i, gene in enumerate(genes)}
    graphs = {"ppi": load_graph(HERE / "prepared/string700_gene_edges.tsv", index, True),
              "tf": load_graph(HERE / "prepared/plantregmap_tf_target_edges.tsv", index, False)}
    for tissue in args.tissues:
        for seed in args.seeds:
            train_one(tissue, seed, genes, cache, graphs, args)


if __name__ == "__main__":
    main()
