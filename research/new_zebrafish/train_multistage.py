"""Train matched NT-only and two-graph HGNT models for 18 fish stages."""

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
from torch_geometric.utils import coalesce


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "new_plant"))
from train_HGNT import DeepRegressor, evaluate_regression, set_seed  # noqa: E402
from train_HGNT_agro_gatv2_dropout10 import PlantDropoutHGNT  # noqa: E402


def read_tsv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


class SequenceOnly(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout, outputs):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(input_dim, hidden_dim),
                                        nn.LayerNorm(hidden_dim), nn.GELU())
        self.head = DeepRegressor(hidden_dim, dropout)
        self.head.net[-1] = nn.Linear(128, outputs)

    def forward(self, x, graphs=None):
        return self.head(self.projection(x))


class MultiStageHGNT(PlantDropoutHGNT):
    def __init__(self, input_dim, hidden_dim, dropout, outputs):
        super().__init__(input_dim, head_dropout=dropout, fusion="qv_concat",
                         feature_dropout=0.0, hidden_dim=hidden_dim)
        self.head.net[-1] = nn.Linear(128, outputs)

    def forward(self, x, graphs):
        return super().forward(x, graphs).reshape(x.shape[0], -1)


def load_graph(path, index, undirected):
    left, right = [], []
    with path.open(newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        next(reader)
        for a, b in reader:
            if a not in index or b not in index or a == b:
                raise ValueError(f"Invalid graph edge: {a}, {b}")
            left.append(index[a])
            right.append(index[b])
    edges = torch.tensor([left, right], dtype=torch.long)
    if undirected:
        edges = torch.cat([edges, edges.flip(0)], dim=1)
    return coalesce(edges, num_nodes=len(index)).contiguous()


def load_data(seed, gene_ids, labels_file=None):
    index = {gene: n for n, gene in enumerate(gene_ids)}
    rows = read_tsv(Path(labels_file) if labels_file else HERE / "prepared/candidate_labels.tsv")
    stage_cols = [col for col in rows[0] if col.startswith(("log2_mean_tpm_plus_1__", "log2_tpm_plus_1__"))]
    if not stage_cols:
        raise ValueError("No expression output columns")
    labels = torch.full((len(gene_ids), len(stage_cols)), float("nan"))
    target_genes = set()
    for row in rows:
        gene = row["gene_id"]
        if gene not in index:
            raise ValueError(f"Target lacks sequence: {gene}")
        labels[index[gene]] = torch.tensor([float(row[c]) for c in stage_cols])
        target_genes.add(gene)
    split_rows = read_tsv(HERE / f"prepared/target_split_seed_{seed}.tsv")
    splits = {key: [] for key in ("train", "val", "test")}
    chroms = {key: set() for key in splits}
    split_genes = set()
    for row in split_rows:
        gene, name = row["gene_id"], row["split"]
        if gene not in target_genes or gene in split_genes or name not in splits:
            raise ValueError(f"Invalid target split: {gene}, {name}")
        splits[name].append(index[gene])
        chroms[name].add(row["chromosome"])
        split_genes.add(gene)
    if split_genes != target_genes or any(
        chroms[a] & chroms[b] for a in chroms for b in chroms if a != b
    ):
        raise ValueError("Target coverage or chromosome separation failed")
    splits = {key: torch.tensor(value, dtype=torch.long) for key, value in splits.items()}
    if not torch.isfinite(labels[splits["train"]]).all():
        raise ValueError("Non-finite train label")
    return labels, stage_cols, splits, chroms


def train_one(method, seed, genes, features_cpu, graphs_cpu, args):
    output = args.output_dir / method / f"seed_{seed}"
    result_path = output / "result.json"
    if result_path.exists() and not args.overwrite:
        print(f"Skip completed: {result_path}", flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    labels_cpu, stage_cols, splits_cpu, chroms = load_data(seed, genes, args.labels_file)
    train_labels = labels_cpu[splits_cpu["train"]]
    mean = train_labels.mean(0)
    std = train_labels.std(0, unbiased=False)
    if (std <= 0).any() or not torch.isfinite(std).all():
        raise ValueError("Zero-variance or non-finite stage in train set")
    device = torch.device(args.device)
    x = features_cpu.to(device)
    graphs = {name: edges.to(device) for name, edges in graphs_cpu.items()}
    y = ((labels_cpu - mean) / std).to(device)
    splits = {name: indices.to(device) for name, indices in splits_cpu.items()}
    model = (MultiStageHGNT(x.shape[1], args.hidden_dim, args.dropout, len(stage_cols))
             if method == "hgnt" else SequenceOnly(x.shape[1], args.hidden_dim,
                                                    args.dropout, len(stage_cols))).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=args.lr_patience, min_lr=args.min_lr)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_loss, best_epoch, stale, best_state = float("inf"), 0, 0, None
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            prediction = model(x, graphs)
            loss = F.mse_loss(prediction[splits["train"]].float(), y[splits["train"]])
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        model.eval()
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16,
                                             enabled=device.type == "cuda"):
            val = float(F.mse_loss(model(x, graphs)[splits["val"]].float(),
                                   y[splits["val"]]))
        scheduler.step(val)
        history.append({"epoch": epoch, "train_mse": float(loss.detach()),
                        "val_mse": val, "learning_rate": optimizer.param_groups[0]["lr"]})
        if val < best_loss:
            best_loss, best_epoch, stale = val, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0:
            print(f"{method}/seed={seed} epoch={epoch} train={float(loss):.5f} val={val:.5f}",
                  flush=True)
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16,
                                         enabled=device.type == "cuda"):
        pred = model(x, graphs)[splits["test"]].float().cpu() * std + mean
    truth = labels_cpu[splits_cpu["test"]]
    stage_metrics = {col.split("__", 1)[1]:
                     evaluate_regression(truth[:, j].numpy(), pred[:, j].numpy())
                     for j, col in enumerate(stage_cols)}
    metric_keys = ("r2", "pearson_corr", "spearman_corr")
    macro = {key: float(np.mean([row[key] for row in stage_metrics.values()]))
             for key in metric_keys}
    with (output / "test_predictions.tsv").open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["gene_id"] + [f"true__{s}" for s in stage_metrics] +
                        [f"pred__{s}" for s in stage_metrics])
        for i, index in enumerate(splits_cpu["test"]):
            writer.writerow([genes[int(index)]] + truth[i].tolist() + pred[i].tolist())
    with (output / "history.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=history[0])
        writer.writeheader()
        writer.writerows(history)
    result = {"method": method, "seed": seed, "macro_metrics": macro,
              "stage_metrics": stage_metrics, "best_epoch": best_epoch,
              "epochs_ran": len(history), "best_val_mse": best_loss,
              "seconds": time.perf_counter() - started,
              "train_mean_by_stage": mean.tolist(), "train_std_by_stage": std.tolist(),
              "target_counts": {key: len(value) for key, value in splits.items()},
              "chromosomes": {key: sorted(value, key=int) for key, value in chroms.items()},
              "graph_visibility": "full prior PPI/TF graph; labels split by chromosome",
              "loss": f"equal-weight mean of {len(stage_cols)} outputwise standardized MSE values",
              "label_file": str(args.labels_file or HERE / "prepared/candidate_labels.tsv"),
              "parameters": {"epochs": args.epochs, "patience": args.patience,
                             "learning_rate": args.learning_rate,
                             "weight_decay": args.weight_decay,
                             "hidden_dim": args.hidden_dim, "dropout": args.dropout}}
    temp = result_path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2))
    temp.replace(result_path)
    print(f"DONE {method}/seed={seed}: macro R2={macro['r2']:.4f}, "
          f"PCC={macro['pearson_corr']:.4f}, SCC={macro['spearman_corr']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", choices=("sequence", "hgnt"),
                        default=["sequence", "hgnt"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 456, 1024])
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--lr-patience", type=int, default=5)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", type=Path, default=HERE / "Results_Fish_Multistage")
    parser.add_argument("--labels-file", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    cache = torch.load(HERE / "prepared/embeddings/fish_nt_embeddings.pt",
                       map_location="cpu", weights_only=False)
    genes, features = cache["gene_ids"], cache["x"].float()
    if len(genes) != len(set(genes)) or features.shape != (len(genes), 2560):
        raise ValueError("Invalid fish NT embedding cache")
    index = {gene: n for n, gene in enumerate(genes)}
    graphs = {"ppi": load_graph(HERE / "prepared/string700_gene_edges.tsv", index, True),
              "tf": load_graph(HERE / "prepared/tflink_tf_target_edges.tsv", index, False)}
    for method in args.methods:
        for seed in args.seeds:
            train_one(method, seed, genes, features, graphs, args)


if __name__ == "__main__":
    main()
