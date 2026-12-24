"""Train matched rice AgroNT sequence-only and two-graph HGNT controls."""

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


class SequenceOnly(nn.Module):
    def __init__(self, input_dim, hidden_dim=512, dropout=0.3):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.head = DeepRegressor(hidden_dim, dropout)

    def forward(self, x, graphs=None):
        return self.head(self.projection(x)).reshape(-1)


def read_tsv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def load_inputs(feature_path):
    cache = torch.load(feature_path, map_location="cpu", weights_only=False)
    if cache.get("embedding_type") != "AgroNT" or cache.get("species") != "rice":
        raise ValueError("Expected audited rice AgroNT cache")
    genes = list(cache["gene_ids"])
    features = cache["x"].float().contiguous()
    if len(genes) != len(set(genes)) or features.shape != (len(genes), 1500):
        raise ValueError("Embedding shape or gene IDs are invalid")
    if not torch.isfinite(features).all():
        raise ValueError("Embedding cache has non-finite values")
    return genes, features


def load_graph(path, gene_index, undirected):
    left, right = [], []
    with path.open(newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        next(reader)
        for a, b in reader:
            if a not in gene_index or b not in gene_index or a == b:
                raise ValueError(f"Graph endpoint missing from AgroNT cache: {a}, {b}")
            left.append(gene_index[a])
            right.append(gene_index[b])
    edge = torch.tensor([left, right], dtype=torch.long)
    if undirected:
        edge = torch.cat([edge, edge.flip(0)], dim=1)
    return coalesce(edge, num_nodes=len(gene_index)).contiguous()


def load_target_data(tissue, seed, gene_index, labels_file=None):
    rows = read_tsv(Path(labels_file) if labels_file else HERE / "prepared/candidate_labels.tsv")
    label_key = next((key for key in (f"log2_mean_tpm_plus_1__{tissue}",
                                    f"log2_tpm_plus_1__{tissue}") if key in rows[0]), None)
    if label_key is None:
        raise ValueError(f"No {tissue} label in selected expression file")
    labels = torch.full((len(gene_index),), float("nan"), dtype=torch.float32)
    eligible = set()
    for row in rows:
        if row["gene_id"] not in gene_index:
            raise ValueError(f"Label gene lacks sequence: {row['gene_id']}")
        index = gene_index[row["gene_id"]]
        labels[index] = float(row[label_key])
        eligible.add(row["gene_id"])
    splits = {name: [] for name in ("train", "val", "test")}
    chroms = {name: set() for name in splits}
    for row in read_tsv(HERE / f"prepared/target_split_seed_{seed}.tsv"):
        if row["gene_id"] not in eligible:
            if labels_file:
                continue
            raise ValueError("Split gene has no label")
        splits[row["split"]].append(gene_index[row["gene_id"]])
        chroms[row["split"]].add(row["chromosome"])
    if sum(map(len, splits.values())) != len(eligible):
        raise ValueError("Split does not cover every eligible gene")
    if any(chroms[a] & chroms[b] for a in chroms for b in chroms if a != b):
        raise ValueError("Chromosome leakage between target splits")
    return labels, {name: torch.tensor(indices, dtype=torch.long)
                    for name, indices in splits.items()}, chroms


def save_predictions(path, genes, indices, truth, prediction):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["gene_id", "label", "prediction"])
        writer.writerows((genes[index], float(y), float(p))
                         for index, y, p in zip(indices, truth, prediction))


def train_one(method, tissue, seed, genes, features_cpu, graphs_cpu, args):
    output = args.output_dir / method / tissue / f"seed_{seed}"
    result_path = output / "result.json"
    if result_path.exists() and not args.overwrite:
        print(f"Skip completed: {result_path}", flush=True)
        return json.loads(result_path.read_text())
    output.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    gene_index = {gene: index for index, gene in enumerate(genes)}
    labels_cpu, splits_cpu, chroms = load_target_data(tissue, seed, gene_index, args.labels_file)
    train_values = labels_cpu[splits_cpu["train"]]
    train_mean = train_values.mean().item()
    train_std = train_values.std(unbiased=False).item()
    if not np.isfinite(train_std) or train_std <= 0:
        raise ValueError("Invalid training label standard deviation")
    device = torch.device(args.device)
    features = features_cpu.to(device)
    graphs = {name: edge.to(device) for name, edge in graphs_cpu.items()}
    labels = ((labels_cpu - train_mean) / train_std).to(device)
    splits = {name: index.to(device) for name, index in splits_cpu.items()}
    model = (PlantDropoutHGNT(features.shape[1], head_dropout=args.dropout,
                              fusion="qv_concat", feature_dropout=0.0,
                              hidden_dim=args.hidden_dim)
             if method == "hgnt" else
             SequenceOnly(features.shape[1], args.hidden_dim, args.dropout)).to(device)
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
            prediction = model(features, graphs)
            train_loss = F.mse_loss(prediction[splits["train"]].float(),
                                    labels[splits["train"]])
        scaler.scale(train_loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        model.eval()
        with torch.no_grad(), torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
        ):
            val_prediction = model(features, graphs)
            val_loss = F.mse_loss(val_prediction[splits["val"]].float(),
                                  labels[splits["val"]])
        val = float(val_loss)
        scheduler.step(val)
        history.append({"epoch": epoch, "train_mse": float(train_loss.detach()),
                        "val_mse": val, "learning_rate": optimizer.param_groups[0]["lr"]})
        if val < best_loss:
            best_loss, best_epoch, stale = val, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0:
            print(f"{method}/{tissue}/seed={seed} epoch={epoch} "
                  f"train={float(train_loss):.5f} val={val:.5f}", flush=True)
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad(), torch.autocast(
        device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
    ):
        test_prediction = model(features, graphs)[splits["test"]].float().cpu().numpy()
    prediction = test_prediction * train_std + train_mean
    truth = labels_cpu[splits_cpu["test"]].numpy()
    metrics = evaluate_regression(truth, prediction)
    save_predictions(output / "test_predictions.csv", genes,
                     splits_cpu["test"].tolist(), truth, prediction)
    with (output / "history.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=history[0])
        writer.writeheader()
        writer.writerows(history)
    result = {"method": method, "tissue": tissue, "seed": seed, "metrics": metrics,
              "best_epoch": best_epoch, "epochs_ran": len(history),
              "best_val_mse": best_loss, "seconds": time.perf_counter() - started,
              "train_mean": train_mean, "train_std": train_std,
              "target_counts": {name: len(index) for name, index in splits.items()},
              "chromosomes": {name: sorted(values, key=int) for name, values in chroms.items()},
              "model": "AgroNT 1500->512; PPI/TF 1-layer GATv2; QV concat with sequence residual"
                       if method == "hgnt" else "AgroNT 1500->512; same MLP head; no graph",
              "loss": "MSE on train-standardized supplied expression labels",
              "label_file": str(args.labels_file or HERE / "prepared/candidate_labels.tsv"),
              "graph_visibility": "full prior graph; label splits by chromosome",
              "parameters": {"epochs": args.epochs, "patience": args.patience,
                             "learning_rate": args.learning_rate, "weight_decay": args.weight_decay,
                             "dropout": args.dropout, "feature_dropout": 0.0,
                             "hidden_dim": args.hidden_dim, "lr_patience": args.lr_patience,
                             "min_lr": args.min_lr}}
    temp = result_path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(result, indent=2))
    temp.replace(result_path)
    if args.save_checkpoints:
        torch.save(best_state, output / "best_model.pt")
    print(f"DONE {method}/{tissue}/seed={seed}: R2={metrics['r2']:.4f} "
          f"PCC={metrics['pearson_corr']:.4f} SCC={metrics['spearman_corr']:.4f} "
          f"best_epoch={best_epoch}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", choices=("sequence", "hgnt"),
                        default=["sequence", "hgnt"])
    parser.add_argument("--tissues", nargs="+", choices=("leaf", "root"),
                        default=["leaf", "root"])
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
    parser.add_argument("--output-dir", type=Path, default=HERE / "Results_Rice_HGNT")
    parser.add_argument("--labels-file", type=Path, default=None)
    parser.add_argument("--save-checkpoints", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    feature_path = HERE / "prepared/embeddings/rice_agro_embeddings.pt"
    genes, features = load_inputs(feature_path)
    index = {gene: i for i, gene in enumerate(genes)}
    graphs = {
        "ppi": load_graph(HERE / "prepared/string700_gene_edges.tsv", index, True),
        "tf": load_graph(HERE / "prepared/plantregmap_tf_target_edges.tsv", index, False),
    }
    for method in args.methods:
        for tissue in args.tissues:
            for seed in args.seeds:
                train_one(method, tissue, seed, genes, features, graphs, args)


if __name__ == "__main__":
    main()
