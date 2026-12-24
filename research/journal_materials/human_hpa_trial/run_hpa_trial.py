#!/usr/bin/env python3
"""Train frozen-NT human HPA-label controls with the existing graph task."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


HERE = Path(__file__).resolve().parent
ALL = HERE.parent.parent
ENCODERS = ALL / "encoder_baselines"
sys.path.insert(0, str(ENCODERS))
from train_backbone_comparison import build_task, load_windows, summarize, train_run  # noqa: E402

SEEDS = (42, 456, 1024)
ZIP = HERE / "raw/rna_tissue_hpa.tsv.zip"


def hpa_labels():
    frame = pd.read_csv(ZIP, sep="\t", compression="zip")
    if set(frame.columns) != {"Gene", "Gene name", "Tissue", "TPM", "pTPM", "nTPM"}:
        raise ValueError("Unexpected HPA table columns")
    if frame.duplicated(["Gene", "Tissue"]).any() or frame["TPM"].isna().any():
        raise ValueError("Incomplete or duplicate HPA gene/tissue rows")
    if frame["Tissue"].nunique() != 40 or (frame["TPM"] < 0).any():
        raise ValueError("Unexpected HPA tissue count or negative TPM")
    labels = np.log2(frame["TPM"].to_numpy(dtype=np.float64) + 1)
    return pd.Series(labels, index=frame["Gene"]).groupby(level=0).mean().to_dict()


def replace_target_labels(task, label_map, seed):
    target_count = task["audit"]["target_count"]
    target_ids = task["genes"][:target_count]
    if target_count != 18430 or len(set(target_ids)) != target_count:
        raise ValueError("Unexpected human target task")
    values = np.array([label_map.get(gene.split(".")[0], np.nan) for gene in target_ids])
    available = np.isfinite(values)
    if available.sum() != 18382:
        raise ValueError(f"HPA target overlap changed: {available.sum()}")
    raw = torch.zeros(len(task["genes"]), dtype=torch.float32)
    raw[:target_count] = torch.from_numpy(np.nan_to_num(values).astype(np.float32))
    task["labels_raw"] = raw
    counts = {}
    for split, idx in task["indices"].items():
        if (idx >= target_count).any():
            raise ValueError(f"Non-target gene in {split}")
        task["indices"][split] = idx[torch.from_numpy(available[idx.numpy()])]
        counts[split] = len(task["indices"][split])
    if sum(counts.values()) != available.sum():
        raise ValueError("HPA split counts do not cover all available targets")
    task["audit"] = {**task["audit"], "label_source": str(ZIP),
                     "label_definition": "mean of log2(TPM+1) across 40 HPA tissue summaries",
                     "hpa_matched_targets": int(available.sum()),
                     "hpa_split_counts": counts, "split_seed": seed}
    return counts


def arguments(output):
    return argparse.Namespace(
        output_dir=output, device="cuda" if torch.cuda.is_available() else "cpu",
        epochs=300, learning_rate=1e-4, weight_decay=1e-3, dropout=0.3,
        patience=15, lr_patience=5, min_lr=1e-6,
        feature_normalization="train_zscore",
        plant_expression_source="external",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--modes", nargs="+", choices=("sequence_only", "hgnt", "ppi_only", "tf_only"),
                        default=["sequence_only", "hgnt"])
    args = parser.parse_args()
    if set(args.seeds) - set(SEEDS):
        parser.error("Only established chromosome seeds 42, 456, 1024 are supported")
    torch.set_num_threads(4)
    labels = hpa_labels()
    digest = hashlib.sha256(ZIP.read_bytes()).hexdigest()
    run_args = arguments(HERE / "results_nt")
    run_args.output_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_args.output_dir / "hpa_config.json"
    config = {"model": "nt", "source": str(ZIP), "sha256": digest,
              "label": "mean(log2(TPM+1)) across 40 HPA tissue summaries",
              "matched_target_count": 18382, "frozen_encoder": True,
              "training": {key: getattr(run_args, key) for key in (
                  "epochs", "learning_rate", "weight_decay", "dropout", "patience",
                  "lr_patience", "min_lr", "feature_normalization")}}
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(f"Configuration changed: {config_path}")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    for seed in args.seeds:
        task = build_task("human", seed, run_args.output_dir / "splits" / f"seed_{seed}")
        counts = replace_target_labels(task, labels, seed)
        cache = load_windows("reference", "human", task["genes"], task["reference"],
                             ENCODERS / "features_masked_unk_v2")
        print(f"nt/seed_{seed}: matched HPA split counts {counts}", flush=True)
        for mode in args.modes:
            train_run(run_args, "nt", "human", "expression", seed, mode, task, cache,
                      experiment_config={"label_source": "HPA-only RNA TPM v25.1",
                                         "hpa_sha256": digest})
            summarize(run_args.output_dir)


if __name__ == "__main__":
    main()
