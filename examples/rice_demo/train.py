# Historical teaching example only. Excluded from the paper workflow.
"""Stage 2. Train a fresh rice leaf regressor on prepared inputs."""

import argparse
import copy
import csv
import json
import math
from pathlib import Path

import torch
from scipy.stats import spearmanr

from .model import RiceRegressor, normalize
from seqnetexpr.weights import ENCODERS


def rows(path, sep="\t"):
    with path.open(encoding="utf-8-sig", newline="") as fh:
        yield from csv.DictReader(fh, delimiter=sep)


def get_split(seed):
    path = Path(__file__).resolve().parents[2] / "configs" / "splits.csv"
    matches = [r for r in rows(path, ",") if r["task"] == "rice_leaf_a" and int(r["seed"]) == seed]
    if len(matches) != 1:
        raise ValueError("Unknown or ambiguous split")
    return matches[0]


def load_targets(path, index, split):
    sets = ("train", "val", "test")
    chrom = {}
    for part in sets:
        for value in split[part + "_chromosomes"].split(","):
            key = value.strip()
            if not key or key in chrom:
                raise ValueError("Ambiguous chromosome split")
            chrom[key] = part
    positions = {k: [] for k in sets}
    labels = torch.full((len(index),), torch.nan)
    for row in rows(path):
        i = index[row["gene_id"]]
        value = float(row["log2_mean_tpm_plus_1"])
        if not math.isfinite(value) or value < 0 or not torch.isnan(labels[i]):
            raise ValueError("Invalid or duplicate expression label")
        labels[i] = value
        positions[chrom[row["chromosome"]]].append(i)
    for key in sets:
        if len(positions[key]) != int(split[key + "_n"]) or not positions[key]:
            raise ValueError(f"Unexpected number of {key} targets")
    return labels, {k: torch.tensor(v) for k, v in positions.items()}


def fit(x, graphs, labels, splits, seed, epochs, width=512):
    if epochs < 1:
        raise ValueError("At least one epoch is required")
    torch.manual_seed(seed)
    tr, val, te = (splits[k] for k in ("train", "val", "test"))
    mean, scale = labels[tr].mean(), labels[tr].std(unbiased=False)
    if not torch.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid training scale")
    y = (labels - mean) / scale
    model = RiceRegressor(x.shape[1], width=width).to(x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5, min_lr=1e-6)
    best, best_epoch, state = math.inf, 0, None
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(model(x, graphs)[tr], y[tr])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        model.eval()
        with torch.no_grad():
            score = float(torch.nn.functional.mse_loss(model(x, graphs)[val], y[val]))
        if not math.isfinite(score):
            raise ValueError("Non-finite validation error")
        scheduler.step(score)
        if score < best:
            best, best_epoch, state = score, epoch, copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= 15:
            break
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        pred = model(x, graphs)[te] * scale + mean
    return pred.cpu(), {"seed": seed, "best_epoch": best_epoch, "best_val_mse": best,
                        "train_mean": mean.item(), "train_std": scale.item()}


def main(features, labels, ppi, tf, seed, output, device, epochs):
    if output.exists():
        raise FileExistsError("Use a new output directory for each run")
    cache = torch.load(features, weights_only=True, map_location="cpu")
    if cache["encoder"] != "agront" or cache["revision"] != ENCODERS["agront"]["revision"]:
        raise ValueError("This task requires the specified AgroNT release")
    genes, x = cache["gene_ids"], cache["x"].float()
    index = {g: i for i, g in enumerate(genes)}
    if (len(index) != len(genes) or x.shape != (len(genes), 1500)
            or not torch.isfinite(x).all()):
        raise ValueError("Invalid gene IDs or embeddings")
    target, split = load_targets(labels, index, get_split(seed))
    graphs = {}
    for name, path in (("ppi", ppi), ("tf", tf)):
        pairs = [(index[r["source"]], index[r["target"]]) for r in rows(path)]
        if not pairs:
            raise ValueError(f"Missing {name} edges")
        graph = normalize(pairs, len(genes), undirected=name == "ppi")
        graphs[name] = tuple(t.to(device) for t in graph)
    pred, info = fit(x.to(device), graphs, target.to(device),
                     {k: v.to(device) for k, v in split.items()}, seed, epochs)
    truth = target[split["test"]]
    if not torch.isfinite(pred).all() or min(truth.std(), pred.std()) == 0:
        raise ValueError("Cannot score a non-finite or constant vector")
    info.update(task="rice_leaf_a", encoder_revision=cache["revision"],
                counts={k: len(v) for k, v in split.items()},
                pearson=float(torch.corrcoef(torch.stack((truth, pred)))[0, 1]),
                spearman=float(spearmanr(truth.numpy(), pred.numpy()).statistic),
                r2=float(1 - ((truth - pred)**2).sum() / ((truth - truth.mean())**2).sum()))
    output.mkdir(parents=True, exist_ok=False)
    with (output / "test.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["gene_id", "observed", "predicted"])
        writer.writerows(zip([genes[i] for i in split["test"].tolist()], truth.tolist(), pred.tolist()))
    (output / "metrics.json").write_text(json.dumps(info, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "labels", "ppi", "tf", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(42, 456, 1024), default=42)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    main(**vars(parser.parse_args()))
