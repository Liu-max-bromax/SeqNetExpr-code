#!/usr/bin/env python3
"""Test audited PPI and TF relations separately with species-specific PlantCAD2 heads."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from run_plantcad2_graph_grid import PlantCAD2Variant, VARIANTS, smoke_test
from train_backbone_comparison import HERE, build_task, load_windows, summarize, train_run


VARIANT_BY_SPECIES = {"zea": "gcn2_qv", "sol": "gcn2_qv",
                      "ara": "gcn_qv", "sor": "gcn2_qv"}
RELATIONS = ("ppi_only", "tf_only")


def single_relation(graph, kept):
    result = {}
    for name, (edges, weights) in graph.items():
        result[name] = ((edges, weights) if name == kept else
                        (edges[:, :0], weights[:0]))
    assert result[kept][0].shape[1] == graph[kept][0].shape[1]
    assert result[("tf" if kept == "ppi" else "ppi")][0].numel() == 0
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", nargs="+", choices=tuple(VARIANT_BY_SPECIES),
                        default=list(VARIANT_BY_SPECIES))
    parser.add_argument("--variants", nargs="+", choices=VARIANTS,
                        help="Override the validation-selected variant for each species")
    parser.add_argument("--relations", nargs="+", choices=RELATIONS,
                        default=list(RELATIONS))
    parser.add_argument("--graph-mode", choices=("hgnt", "graph_no_edges",
                                                  "randomized_graph"), default="hgnt")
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
                        default=HERE / "Results_PlantCAD2_PerSpecies_Relation")
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()
    smoke_test()
    edge = torch.tensor([[0, 1], [1, 2]])
    pair = {name: (edge, torch.ones(2)) for name in ("ppi", "tf")}
    for relation in RELATIONS:
        single_relation(pair, relation.removesuffix("_only"))
    if args.smoke_test:
        print("PlantCAD2 relation grid smoke test passed", flush=True)
        return
    torch.set_num_threads(4)
    os.environ["PLANT_EXPRESSION_SOURCE"] = "external"
    args.plant_expression_source = "external"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {key: getattr(args, key) for key in (
        "seeds", "epochs", "patience", "lr_patience", "learning_rate",
        "weight_decay", "dropout", "min_lr", "feature_normalization")}
    config.update({"features_dir": str(args.features_dir.resolve()),
                   "variant_by_species": VARIANT_BY_SPECIES,
                   "variants_override": args.variants,
                   "relations": args.relations,
                   "graph_source": "audited PPI/TF, one relation retained"})
    config_path = args.output_dir / "run_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        previous = json.loads(config_path.read_text())
        if not (previous.get("variants_override") is None and
                previous.get("relations", list(RELATIONS)) == list(RELATIONS) and
                {k: v for k, v in config.items() if k not in ("variants_override", "relations")}
                == {k: v for k, v in previous.items() if k not in ("variants_override", "relations")}):
            raise ValueError(f"Training configuration differs from {config_path}")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    for species in args.species:
        for seed in args.seeds:
            task = build_task(species, seed, args.output_dir / "splits" / species / f"seed_{seed}")
            cache = load_windows("plantcad2", species, task["genes"], task["reference"],
                                 args.features_dir)
            full_graph = task["graph"]
            for tissue in ("leaf", "root"):
                for variant in args.variants or [VARIANT_BY_SPECIES[species]]:
                    for relation in args.relations:
                        kept = relation.removesuffix("_only")
                        task["graph"] = single_relation(full_graph, kept)
                        model_name = f"plantcad2_{variant}_{relation}"
                        factory = (lambda input_dim, _mode, dropout, model_seed, v=variant:
                                   PlantCAD2Variant(input_dim, "hgnt", dropout, model_seed, v))
                        train_run(args, model_name, species, tissue, seed,
                                  args.graph_mode, task, cache,
                                  model_factory=factory,
                                  experiment_config={"graph_operator_fusion": variant,
                                                     "graph_relation": relation,
                                                     "other_relation_removed": True,
                                                     "graph_mode": args.graph_mode})
                        summarize(args.output_dir)
            task["graph"] = full_graph
    print("Finished PlantCAD2 relation grid", flush=True)


if __name__ == "__main__":
    main()
