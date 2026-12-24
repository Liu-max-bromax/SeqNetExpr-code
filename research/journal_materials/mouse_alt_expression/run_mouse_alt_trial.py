#!/usr/bin/env python3
"""Test frozen NT and Enformer on independent mouse E-MTAB-2801 TPM labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import torch


HERE = Path(__file__).resolve().parent
ALL = HERE.parent.parent
ENCODERS = ALL / "encoder_baselines"
HM = ALL / "new_human_mouse"
MATRIX = HERE / "raw/E-MTAB-2801-tpms.tsv"
CONFIG = HERE / "raw/E-MTAB-2801-configuration.xml"
SEEDS = (42, 456, 1024)

sys.path.insert(0, str(ENCODERS))
from train_backbone_comparison import build_task, load_windows, summarize, train_run  # noqa: E402
sys.path.insert(0, str(HM))
sys.modules.pop("train_DeepCBA", None)
import train_updated_enformer as enformer_train  # noqa: E402
from train_updated_sequence_models import load_split as original_split  # noqa: E402


def labels_from_atlas():
    tree = ET.parse(CONFIG)
    groups = [(node.attrib["id"], node.attrib["label"])
              for node in tree.findall(".//assay_group")
              if node.attrib["label"].startswith("C57BL/6; ")]
    if len(groups) != 8 or len({label for _, label in groups}) != 8:
        raise ValueError(f"Unexpected C57BL/6 assay group mapping: {groups}")
    frame = pd.read_csv(MATRIX, sep="\t", dtype=str)
    if frame.shape[0] != 55573 or frame["GeneID"].duplicated().any():
        raise ValueError("Atlas gene matrix changed")
    matrix = frame[[group for group, _ in groups]]
    components = matrix.stack().str.split(",")
    if not components.map(lambda values: len(values) == 5 and len(set(values)) == 1).all():
        raise ValueError("Atlas TPM cell is not five identical encodings")
    numeric = matrix.apply(lambda column: pd.to_numeric(column.str.split(",").str[0], errors="raise"))
    if (numeric.to_numpy() < 0).any() or not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Nonfinite or negative Atlas TPM")
    label = np.log2(numeric.to_numpy(dtype=np.float64) + 1).mean(axis=1)
    return dict(zip(frame["GeneID"].str.split(".").str[0], label)), groups


def fill_graph_task(task, label_map, seed):
    count = task["audit"]["target_count"]
    if count != 17638:
        raise ValueError(f"Unexpected mouse target count: {count}")
    values = np.array([label_map.get(gene.split(".")[0], np.nan)
                       for gene in task["genes"][:count]], dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("One or more mouse targets lack Atlas TPM")
    labels = torch.zeros(len(task["genes"]), dtype=torch.float32)
    labels[:count] = torch.from_numpy(values)
    task["labels_raw"] = labels
    task["audit"] = {**task["audit"], "label_source": str(MATRIX),
                     "label_definition": "mean(log2(TPM+1)) over eight C57BL/6 tissue groups",
                     "split_seed": seed}


def atlas_split(label_map, output):
    def load(species, seed):
        manifest, phases, _, _, _, _, _ = original_split(species, seed)
        if species != "mouse" or len(manifest) != 17638:
            raise ValueError("Unexpected mouse target manifest")
        values = manifest["gene_id"].astype(str).str.split(".").str[0].map(label_map)
        if values.isna().any():
            raise ValueError("Incomplete mouse label alignment")
        manifest = manifest.copy()
        manifest["label"] = values.to_numpy(dtype=np.float32)
        path = output / f"target_manifest_seed_{seed}.csv"
        manifest.to_csv(path, index=False)
        labels = manifest["label"].to_numpy(dtype=np.float32)
        mean = float(labels[phases["train"]].mean())
        std = float(labels[phases["train"]].std())
        return manifest, phases, labels, (labels - mean) / std, mean, std, path
    return load


def run_nt(label_map, seeds, fingerprint, modes=("sequence_only", "hgnt")):
    output = HERE / "results_nt"
    output.mkdir(exist_ok=True)
    args = argparse.Namespace(output_dir=output, device="cuda" if torch.cuda.is_available() else "cpu",
                              epochs=300, learning_rate=1e-4, weight_decay=1e-3,
                              dropout=0.3, patience=15, lr_patience=5, min_lr=1e-6,
                              feature_normalization="train_zscore", plant_expression_source="external")
    for seed in seeds:
        task = build_task("mouse", seed, output / "splits" / f"seed_{seed}")
        fill_graph_task(task, label_map, seed)
        cache = load_windows("reference", "mouse", task["genes"], task["reference"],
                             ENCODERS / "features_masked_unk_v2")
        for mode in modes:
            train_run(args, "nt", "mouse", "expression", seed, mode, task, cache,
                      experiment_config={"label_source": "E-MTAB-2801 C57BL/6",
                                         "source_sha256": fingerprint})
            summarize(output)


def run_enformer(label_map, seeds, fingerprint):
    output = HERE / "results_enformer"
    output.mkdir(exist_ok=True)
    enformer_train.load_split = atlas_split(label_map, output)
    cache = torch.load(HM / "UpdatedBaselines/enformer_features_cache/mouse_enformer_features.pt",
                       map_location="cpu", weights_only=False)
    features = np.asarray(cache["features"], dtype=np.float32)
    gene_ids = cache["gene_ids"]
    if features.shape[0] != 17638 or features.shape[1] != 43:
        raise ValueError(f"Unexpected mouse Enformer features: {features.shape}")
    args = argparse.Namespace(output_dir=output, epochs=300, batch_size=256,
                              learning_rate=1e-3, weight_decay=1e-4,
                              patience=15, dropout=0.1, cpu=False)
    rows = []
    for seed in seeds:
        result = enformer_train.run("mouse", seed, args, features, gene_ids)
        result["label_source"] = "E-MTAB-2801 C57BL/6"
        result["source_sha256"] = fingerprint
        path = output / "mouse/enformer" / f"seed_{seed}/result.json"
        path.write_text(json.dumps(result, indent=2) + "\n")
        rows.append({"model": "enformer", "seed": seed, **result["metrics"]})
        pd.DataFrame(rows).to_csv(output / "performance_by_seed.csv", index=False)
    frame = pd.DataFrame(rows)
    summary = {f"{metric}_{stat}": float(getattr(frame[metric], stat)())
               for metric in ("r2", "pearson", "spearman") for stat in ("mean", "std")}
    summary["n_seeds"] = len(frame)
    (output / "performance_mean_std.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=("nt", "enformer"), default=["nt", "enformer"])
    parser.add_argument("--nt-modes", nargs="+",
                        choices=("sequence_only", "hgnt", "ppi_only", "tf_only"),
                        default=["sequence_only", "hgnt"])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = parser.parse_args()
    if set(args.seeds) - set(SEEDS):
        parser.error("Only established chromosome seeds are supported")
    torch.set_num_threads(4)
    label_map, groups = labels_from_atlas()
    fingerprint = hashlib.sha256(MATRIX.read_bytes()).hexdigest()
    audit = {"accession": "E-MTAB-2801", "matrix_sha256": fingerprint,
             "selected_strain": "C57BL/6", "selected_groups": groups,
             "label_formula": "mean(log2(TPM+1)) across eight tissue groups",
             "target_count": 17638, "target_coverage": 17638,
             "cell_encoding": "five identical comma-separated copies; counted once"}
    (HERE / "data_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    if "nt" in args.models:
        run_nt(label_map, args.seeds, fingerprint, args.nt_modes)
    if "enformer" in args.models:
        run_enformer(label_map, args.seeds, fingerprint)


if __name__ == "__main__":
    main()
