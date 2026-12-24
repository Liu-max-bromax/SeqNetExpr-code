"""Checkpointed GCN2/QV training for the three interpretation tasks."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
ALL = HERE.parent
sys.path.insert(0, str(ALL / "encoder_baselines"))


def gene_digest(genes):
    return hashlib.sha256("\n".join(map(str, genes)).encode()).hexdigest()


def graph_digest(graph):
    digest = hashlib.sha256()
    for name in sorted(graph):
        edge, weight = graph[name]
        digest.update(name.encode())
        digest.update(edge.detach().cpu().contiguous().numpy().tobytes())
        digest.update(weight.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def add_empty_tf(graph):
    if "tf" not in graph:
        import torch
        edge, weight = graph["ppi"]
        graph = {**graph, "tf": (torch.empty((2, 0), dtype=torch.long,
                                              device=edge.device), weight.new_empty((0,)))}
    return graph


def train_one(args, species, tissue, seed, mode, task, cache):
    import numpy as np
    import torch
    from torch.nn import functional as F
    from train_backbone_comparison import controlled_graph, task_labels, training
    from run_plantcad2_graph_grid import PlantCAD2Variant

    output = args.output_dir / species / tissue / mode / f"seed_{seed}"
    result_path, checkpoint_path = output / "result.json", output / "best.pt"
    if result_path.exists() or checkpoint_path.exists():
        if not result_path.exists() or not checkpoint_path.exists():
            raise RuntimeError(f"Incomplete run, inspect without deleting: {output}")
        record = json.loads(result_path.read_text())
        if (record.get("species"), record.get("tissue"), record.get("mode"), record.get("seed")) != (species, tissue, mode, seed):
            raise ValueError(f"Existing result does not match requested run: {result_path}")
        return record
    training.set_seed(seed)
    labels_cpu, splits_cpu, split_audit = task_labels(species, tissue, seed, task)
    label_mean = labels_cpu[splits_cpu["train"]].mean().item()
    label_std = labels_cpu[splits_cpu["train"]].std(unbiased=False).item()
    if not np.isfinite(label_std) or label_std <= 0:
        raise ValueError("Invalid train-only label standard deviation")
    device = torch.device(args.device)
    windows = {key: value.to(device) if isinstance(value, torch.Tensor) else value
               for key, value in cache.items() if key != "source"}
    windows["n_genes"] = len(task["genes"])
    splits = {key: value.to(device) for key, value in splits_cpu.items()}
    targets = torch.cat(list(splits_cpu.values()))
    graph_cpu = controlled_graph(task["graph"], mode, seed, len(task["genes"]), targets)
    graph_cpu = add_empty_tf(graph_cpu)
    graph_sha256 = graph_digest(graph_cpu)
    graph = {name: (edge.to(device), weight.to(device))
             for name, (edge, weight) in graph_cpu.items()}
    train_mask = torch.zeros(len(task["genes"]), dtype=torch.bool, device=device)
    train_mask[splits["train"]] = True
    train_windows = windows["x"][train_mask[windows["gene_index"]]]
    feature_mean = train_windows.mean(0)
    feature_std = train_windows.std(0, unbiased=False).clamp_min(1e-4)
    windows["x"] = (windows["x"] - feature_mean) / feature_std
    labels = ((labels_cpu.to(device) - label_mean) / label_std).float()
    model = PlantCAD2Variant(windows["x"].shape[1], "hgnt", args.dropout,
                             seed, "gcn2_qv").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=args.lr_patience,
        min_lr=args.min_lr)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_loss, best_epoch, stale, best_state = float("inf"), 0, 0, None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            prediction = model(windows, graph)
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
            val = float(F.mse_loss(model(windows, graph)[splits["val"]].float(),
                                   labels[splits["val"]]))
        scheduler.step(val)
        history.append((epoch, float(loss.detach()), val,
                        optimizer.param_groups[0]["lr"]))
        if not np.isfinite(val):
            raise RuntimeError(f"Non-finite validation loss at epoch {epoch}")
        if val < best_loss:
            best_loss, best_epoch, stale = val, epoch, 0
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
        else:
            stale += 1
        if epoch == 1 or epoch % 25 == 0:
            print(f"{species}/{tissue}/{mode}/{seed} epoch={epoch} val={val:.6f}",
                  flush=True)
        if stale >= args.patience:
            break
    if best_state is None:
        raise RuntimeError("No valid checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad(), torch.autocast(device_type=device.type,
                                         dtype=torch.float16,
                                         enabled=device.type == "cuda"):
        test_pred = model(windows, graph)[splits["test"]].float().cpu().numpy()
    test_pred = test_pred * label_std + label_mean
    truth = labels_cpu[splits_cpu["test"]].numpy()
    metric = training.metrics(truth, test_pred)
    output.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": best_state,
                "feature_mean": feature_mean.cpu(),
                "feature_std": feature_std.cpu(),
                "label_mean": label_mean, "label_std": label_std,
                "gene_sha256": gene_digest(task["genes"]),
                "graph_sha256": graph_sha256,
                "species": species, "tissue": tissue, "mode": mode,
                "seed": seed, "architecture": "gcn2_qv",
                "input_dim": int(windows["x"].shape[1]),
                "dropout": args.dropout,
                "plant_expression_source": "external" if species == "zea" else None},
               checkpoint_path)
    with (output / "test_predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["gene_id", "label", "prediction"])
        writer.writerows(zip((task["genes"][i] for i in splits_cpu["test"].tolist()),
                             truth, test_pred))
    with (output / "history.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "train_mse", "val_mse", "lr"])
        writer.writerows(history)
    record = {"species": species, "tissue": tissue, "mode": mode,
              "seed": seed, "architecture": "gcn2_qv",
              "metrics": metric, "best_val_mse": best_loss,
              "best_epoch": best_epoch, "epochs_ran": len(history),
              "feature_source": cache["source"], "split_audit": split_audit,
              "gene_sha256": gene_digest(task["genes"]),
              "graph_sha256": graph_sha256,
              "checkpoint": str(checkpoint_path),
              "configuration": {"epochs": args.epochs, "patience": args.patience,
                                "learning_rate": args.learning_rate,
                                "weight_decay": args.weight_decay,
                                "dropout": args.dropout,
                                "encoder": "frozen NT/AgroNT mean-pooled",
                                "graph": "complete prior PPI/TF; labels split by chromosome",
                                "feature_normalization": "train-only zscore",
                                "label_normalization": "train-only zscore"}}
    result_path.write_text(json.dumps(record, indent=2, default=str) + "\n")
    print(f"DONE {species}/{tissue}/{mode}/{seed}: R2={metric['r2']:.4f}",
          flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", nargs="+", choices=("human", "crayfish", "zea"),
                        default=["human", "crayfish", "zea"])
    parser.add_argument("--modes", nargs="+", choices=("full_graph", "graph_no_edges",
                        "randomized_graph", "ppi_only", "tf_only"),
                        default=["full_graph", "graph_no_edges", "randomized_graph",
                                 "ppi_only", "tf_only"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 456, 1024])
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr-patience", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", type=Path, default=HERE / "results_unified")
    args = parser.parse_args()
    if args.device.startswith("cuda"):
        probe = subprocess.run(["nvidia-smi", "--query-gpu=name",
                                "--format=csv,noheader"],
                               capture_output=True, text=True, check=False)
        if probe.returncode or not probe.stdout.strip():
            parser.error("No visible CUDA device; training not started")
        cgroup = Path("/sys/fs/cgroup/memory.max")
        if cgroup.is_file():
            limit = cgroup.read_text().strip()
            if limit != "max" and int(limit) < 8 * 1024**3:
                parser.error("Container memory limit below 8 GiB; training not started")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Duplicate seeds")
    os.environ["PLANT_EXPRESSION_SOURCE"] = "external"
    import torch
    from train_backbone_comparison import build_task, load_windows
    torch.set_num_threads(4)
    for species in args.species:
        tissue = "leaf" if species == "zea" else "expression"
        for seed in args.seeds:
            task = build_task(species, seed, args.output_dir / "splits" / species / f"seed_{seed}")
            cache = load_windows("reference", species, task["genes"], task["reference"],
                                 ALL / "encoder_baselines" / "features_masked_unk_v2")
            for mode in args.modes:
                if species == "crayfish" and mode == "tf_only":
                    continue
                train_one(args, species, tissue, seed, mode, task, cache)


if __name__ == "__main__":
    main()
