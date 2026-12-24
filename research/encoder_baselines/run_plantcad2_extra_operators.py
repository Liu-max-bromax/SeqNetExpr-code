#!/usr/bin/env python3
"""Screen extra PlantCAD2 graph operators on three plant species."""

import argparse
import os
from pathlib import Path

import torch

from plantcad2_extra_operators import OPERATORS, PlantCAD2ExtraOperator
from run_plantcad2_relation_grid import single_relation
from train_backbone_comparison import HERE, build_task, load_windows, train_run


SPECIES = ("zea", "sol", "sor")
SETTINGS = {"zea": ("qv", "ppi_only"),
            "sol": ("qv", "ppi_tf"),
            "sor": ("qv", "ppi_only")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", nargs="+", choices=SPECIES, default=list(SPECIES))
    parser.add_argument("--operators", nargs="+", choices=OPERATORS, default=list(OPERATORS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 456, 1024])
    parser.add_argument("--tissues", nargs="+", choices=("leaf", "root"),
                        default=["leaf", "root"])
    parser.add_argument("--graph-mode", choices=("hgnt", "graph_no_edges",
                                                   "randomized_graph"),
                        default="hgnt")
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
                        default=HERE / "Results_PlantCAD2_Extra_Operators")
    args = parser.parse_args()
    args.plant_expression_source = "external"
    os.environ["PLANT_EXPRESSION_SOURCE"] = "external"
    torch.set_num_threads(4)
    for species in args.species:
        fusion, relation = SETTINGS[species]
        for seed in args.seeds:
            task = build_task(species, seed,
                              args.output_dir / "splits" / species / f"seed_{seed}")
            graph = (single_relation(task["graph"], "ppi")
                     if relation == "ppi_only" else task["graph"])
            task["graph"] = graph
            cache = load_windows("plantcad2", species, task["genes"],
                                 task["reference"], args.features_dir)
            for tissue in args.tissues:
                for operator in args.operators:
                    name = f"plantcad2_{operator}_{fusion}_{relation}"
                    factory = (lambda input_dim, _mode, dropout, model_seed,
                               op=operator: PlantCAD2ExtraOperator(
                                   input_dim, op, fusion, dropout, model_seed,
                                   graph, len(task["genes"])))
                    result = train_run(
                        args, name, species, tissue, seed, args.graph_mode, task, cache,
                        model_factory=factory,
                        experiment_config={"graph_operator": operator,
                                           "graph_fusion": fusion,
                                           "graph_relation": relation,
                                           "graph_mode": args.graph_mode,
                                           "pna_internal_width": 128 if operator == "pna1" else None,
                                           "appnp_steps": 5 if operator == "appnp5" else None})
                    print(f"DONE {species}/{tissue}/{name}/seed={seed} "
                          f"val={result['best_val_mse']:.6f}", flush=True)


if __name__ == "__main__":
    main()
