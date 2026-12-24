#!/usr/bin/env python3
"""Train zero-edge controls for validation-selected PlantCAD2 plant heads."""

import argparse
import os
from pathlib import Path

import torch

from run_plantcad2_graph_grid import PlantCAD2Variant
from train_backbone_comparison import HERE, build_task, load_windows, train_run


SELECTED = {
    "zea": ("gcn2_qv", "ppi_only"),
    "sol": ("gcn2_qv", "ppi_tf"),
    "ara": ("gcn_qv", "ppi_tf"),
    "sor": ("gcn2_qv", "ppi_only"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", nargs="+", choices=SELECTED,
                        default=list(SELECTED))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 456, 1024])
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr_patience", type=int, default=5)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--feature_normalization", default="train_zscore")
    parser.add_argument("--features_dir", type=Path,
                        default=HERE / "features_masked_unk_v2")
    parser.add_argument("--output_dir", type=Path,
                        default=HERE / "Results_PlantCAD2_Selected_Empty_Graph")
    args = parser.parse_args()
    args.plant_expression_source = "external"
    os.environ["PLANT_EXPRESSION_SOURCE"] = "external"
    torch.set_num_threads(4)
    for species in args.species:
        variant, relation = SELECTED[species]
        for seed in args.seeds:
            task = build_task(species, seed,
                              args.output_dir / "splits" / species / f"seed_{seed}")
            cache = load_windows("plantcad2", species, task["genes"],
                                 task["reference"], args.features_dir)
            for tissue in ("leaf", "root"):
                model_name = f"plantcad2_{variant}_{relation}"
                factory = (lambda input_dim, _mode, dropout, model_seed, v=variant:
                           PlantCAD2Variant(input_dim, "hgnt", dropout, model_seed, v))
                train_run(args, model_name, species, tissue, seed,
                          "graph_no_edges", task, cache, model_factory=factory,
                          experiment_config={"selected_variant": variant,
                                             "selected_relation": relation,
                                             "graph": "zero edges in PPI and TF"})
                print(f"DONE {species}/{tissue}/seed={seed} {model_name} zero edges",
                      flush=True)


if __name__ == "__main__":
    main()
