#!/usr/bin/env python3
"""Explore graph heads for frozen AgroNT features on current plant expression labels."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from run_plantcad2_graph_grid import PlantCAD2Variant, VARIANTS, smoke_test
from train_backbone_comparison import HERE, build_task, load_windows, summarize, train_run


SPECIES = ("zea", "sol", "ara", "sor")
DEFAULT_VARIANTS = ("gatv2_qv", "gatv2_concat", "gatv22_qv",
                    "gcn_qv", "gcn_concat", "gcn2_qv", "gcn2_concat",
                    "sage_qv", "sage2_qv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", nargs="+", choices=SPECIES, default=list(SPECIES))
    parser.add_argument("--variants", nargs="+", choices=VARIANTS,
                        default=list(DEFAULT_VARIANTS))
    parser.add_argument("--graph-modes", nargs="+",
                        choices=("hgnt", "graph_no_edges", "randomized_graph",
                                 "ppi_only", "tf_only"), default=["hgnt"])
    parser.add_argument("--tissues", nargs="+", choices=("leaf", "root"),
                        default=["leaf", "root"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 456, 1024])
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr_patience", type=int, default=5)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--feature_normalization", choices=("train_zscore",),
                        default="train_zscore")
    parser.add_argument("--features_dir", type=Path, default=HERE / "features_masked_unk_v2")
    parser.add_argument("--output_dir", type=Path,
                        default=HERE / "Results_AgroNT_Plant_Graph_Grid")
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()
    smoke_test()
    if args.smoke_test:
        print("Frozen AgroNT plant graph grid smoke test passed", flush=True)
        return
    torch.set_num_threads(4)
    os.environ["PLANT_EXPRESSION_SOURCE"] = "external"
    args.plant_expression_source = "external"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {key: getattr(args, key) for key in (
        "epochs", "patience", "lr_patience", "learning_rate", "weight_decay",
        "dropout", "min_lr", "feature_normalization")}
    config.update({"features_dir": str(args.features_dir.resolve()),
                   "feature_source": "existing frozen AgroNT reference features",
                   "label_source": "external TPM", "graph_source": "audited PPI and TF",
                   "model": "window-attention-512 with plant graph head"})
    config_path = args.output_dir / "run_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(f"Training configuration differs from {config_path}")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    for species in args.species:
        for seed in args.seeds:
            task = build_task(species, seed, args.output_dir / "splits" / species / f"seed_{seed}")
            cache = load_windows("reference", species, task["genes"], task["reference"],
                                 args.features_dir)
            for tissue in args.tissues:
                for variant in args.variants:
                    factory = (lambda input_dim, mode, dropout, run_seed, v=variant:
                               PlantCAD2Variant(input_dim, "hgnt", dropout, run_seed, v))
                    operator, fusion = variant.split("_")
                    for graph_mode in args.graph_modes:
                        train_run(args, f"reference_{variant}", species, tissue, seed,
                                  graph_mode, task, cache, model_factory=factory,
                                  experiment_config={"graph_operator": operator,
                                                     "graph_fusion": fusion,
                                                     "frozen_backbone": "AgroNT"})
                        summarize(args.output_dir)
    print("Finished frozen AgroNT plant graph grid", flush=True)


if __name__ == "__main__":
    main()
