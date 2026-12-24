"""Paired human/rice PPI and TF graph experiments on chromosome-held-out targets."""

import argparse
import copy
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
RICE = HERE.parent / "new_rice"
sys.path.insert(0, str(RICE))
from train_rice_hgnt import evaluate_regression, load_graph, load_inputs, load_target_data, set_seed
# Plant and human loaders both import a module named chromosome_split. Pin the
# human module before importing its loader; rice already holds its own bindings.
spec = importlib.util.spec_from_file_location("chromosome_split", HERE / "chromosome_split.py")
human_split_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(human_split_module)
sys.modules["chromosome_split"] = human_split_module
from train_HGNT_new_graphs import load_task
from relation_semantic_models import RelationSemanticRegressor, VARIANTS


def write_predictions(path, genes, indices, labels, predictions):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["gene_id", "label", "prediction"])
        writer.writerows((genes[i], float(y), float(p)) for i, y, p in zip(indices, labels, predictions))


def fit(task, variant, seed, args):
    output = task["output"] / variant / f"seed_{seed}"
    result_path = output / "result.json"
    if result_path.exists() and not args.overwrite:
        print(f"SKIP {result_path}", flush=True)
        return json.loads(result_path.read_text())
    output.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    device = torch.device(args.device)
    x = task["features"].to(device)
    graphs = {name: edge.to(device) for name, edge in task["graphs"].items()}
    splits_cpu = task["splits"]
    splits = {name: ids.to(device) for name, ids in splits_cpu.items()}
    labels_cpu = task["labels"]
    train_labels = labels_cpu[splits_cpu["train"]]
    mean = train_labels.mean().item()
    std = train_labels.std(unbiased=False).item()
    if not np.isfinite(std) or std <= 0:
        raise ValueError("Invalid label variance")
    y = ((labels_cpu - mean) / std).to(device)
    model = RelationSemanticRegressor(x.size(1), variant, graphs["ppi"],
                                      width=args.width, dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=args.lr_patience, min_lr=args.min_lr)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best, best_epoch, stale, state = float("inf"), 0, 0, None
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            pred = model(x, graphs)
            loss = F.mse_loss(pred[splits["train"]].float(), y[splits["train"]])
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        model.eval()
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16,
                                            enabled=device.type == "cuda"):
            val_pred = model(x, graphs)
            val = float(F.mse_loss(val_pred[splits["val"]].float(), y[splits["val"]]))
        scheduler.step(val)
        history.append({"epoch": epoch, "train_mse": float(loss.detach()),
                        "val_mse": val, "lr": optimizer.param_groups[0]["lr"]})
        if val < best:
            best, best_epoch, stale = val, epoch, 0
            state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if epoch == 1 or epoch % 20 == 0:
            print(f"{task['name']} {variant} seed={seed} epoch={epoch} "
                  f"train={float(loss):.5f} val={val:.5f}", flush=True)
        if stale >= args.patience:
            break
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16,
                                        enabled=device.type == "cuda"):
        prediction = model(x, graphs)[splits["test"]].float().cpu().numpy()
    prediction = prediction * std + mean
    truth = labels_cpu[splits_cpu["test"]].numpy()
    metrics = evaluate_regression(truth, prediction)
    with (output / "history.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=history[0])
        writer.writeheader()
        writer.writerows(history)
    write_predictions(output / "test_predictions.csv", task["genes"],
                      splits_cpu["test"].tolist(), truth, prediction)
    result = {
        "task": task["name"], "variant": variant, "seed": seed, "metrics": metrics,
        "best_epoch": best_epoch, "epochs_ran": len(history), "best_val_mse": best,
        "seconds": time.perf_counter() - started,
        "parameters": sum(p.numel() for p in model.parameters()),
        "target_counts": {phase: len(ids) for phase, ids in splits_cpu.items()},
        "chromosomes": task["chromosomes"],
        "label_mean_train": mean, "label_std_train": std,
        "graph_visibility": "same full prior graph for all chromosome splits",
        "config": {"width": args.width, "dropout": args.dropout, "epochs": args.epochs,
                   "patience": args.patience, "learning_rate": args.learning_rate,
                   "weight_decay": args.weight_decay, "lr_patience": args.lr_patience,
                   "min_lr": args.min_lr, "loss": "train-standardized MSE"},
    }
    temp = result_path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(result, indent=2) + "\n")
    temp.replace(result_path)
    print(f"DONE {task['name']} {variant} seed={seed} "
          f"R2={metrics['r2']:.4f} PCC={metrics['pearson_corr']:.4f} "
          f"SCC={metrics['spearman_corr']:.4f} seconds={result['seconds']:.1f}", flush=True)
    return result


def rice_task(tissue, seed, args, shared):
    genes, features, graphs = shared
    index = {gene: i for i, gene in enumerate(genes)}
    labels, splits, chromosomes = load_target_data(tissue, seed, index)
    return {"name": f"rice_{tissue}", "genes": genes, "features": features,
            "graphs": graphs, "labels": labels, "splits": splits,
            "chromosomes": {k: sorted(v, key=int) for k, v in chromosomes.items()},
            "output": args.output_rice / tissue}


def human_task(seed, args):
    data, audit = load_task("human", args.output_human / "data" / f"seed_{seed}",
                            context_mode="all_graph_neighbors", split_seed=seed)
    return {"name": "human", "genes": data.gene_ids, "features": data.embeddings,
            "graphs": {k: pair[0] for k, pair in data.graph_views["train"].items()},
            "labels": data.labels_raw, "splits": data.indices,
            "chromosomes": audit["split_chromosomes"], "output": args.output_human}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", choices=("human", "rice", "all"), default="all")
    parser.add_argument("--tissues", nargs="+", choices=("leaf", "root"), default=["leaf", "root"])
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 456, 1024])
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--lr-patience", type=int, default=5)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-human", type=Path, default=HERE / "Results_RelationSemantic")
    parser.add_argument("--output-rice", type=Path, default=RICE / "Results_RelationSemantic")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.set_num_threads(4)
    shared_rice = None
    if args.species in ("rice", "all"):
        genes, features = load_inputs(RICE / "prepared/embeddings/rice_agro_embeddings.pt")
        index = {gene: i for i, gene in enumerate(genes)}
        graphs = {"ppi": load_graph(RICE / "prepared/string700_gene_edges.tsv", index, True),
                  "tf": load_graph(RICE / "prepared/plantregmap_tf_target_edges.tsv", index, False)}
        shared_rice = (genes, features, graphs)
    for seed in args.seeds:
        tasks = []
        if args.species in ("human", "all"):
            tasks.append(human_task(seed, args))
        if shared_rice is not None:
            tasks.extend(rice_task(tissue, seed, args, shared_rice) for tissue in args.tissues)
        for task in tasks:
            for variant in args.variants:
                fit(task, variant, seed, args)


if __name__ == "__main__":
    main()
