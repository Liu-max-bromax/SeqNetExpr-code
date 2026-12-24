#!/usr/bin/env python3
"""Matched no-graph/graph PlantCAD2 trials with 768- and 1024-d node widths."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from torch import nn

from run_plantcad2_graph_grid import convolution
from train_backbone_comparison import (
    HERE, PlantStyleQV, WindowAggregator, build_task, initialized, load_windows,
    summarize, train_run, training,
)


VARIANT = {"sol": "gcn2_qv", "ara": "gcn_qv", "sor": "gcn2_qv_ppi_only"}


class WiderCAD(nn.Module):
    def __init__(self, input_dim, mode, dropout, seed, width, operator):
        super().__init__()
        self.aggregate = WindowAggregator(input_dim, hidden_dim=width, seed=seed)
        if mode == "sequence_only":
            self.downstream = initialized(lambda: training.DeepRegressor(width, dropout),
                                          seed + 201)
        elif mode == "hgnt":
            self.downstream = initialized(lambda: PlantStyleQV(width, width, dropout),
                                          seed + 202)
            self.downstream.projection = nn.Identity()
            self.downstream.convolutions = nn.ModuleDict({
                relation: initialized(lambda: convolution(operator, width), seed + 303 + i)
                for i, relation in enumerate(("ppi", "tf"))
            })
        else:
            raise ValueError(mode)
        self.mode = mode

    def forward(self, windows, graph):
        x = self.aggregate(windows["x"], windows["gene_index"], windows["region"],
                           windows["n_genes"])
        if self.mode == "sequence_only":
            return self.downstream(x).reshape(-1)
        return self.downstream(x, graph, None).reshape(-1)


def smoke_test():
    torch.manual_seed(2)
    windows = {"x": torch.randn(6, 16), "gene_index": torch.arange(6),
               "region": torch.full((6,), 2), "n_genes": 6}
    edge = torch.tensor([[0, 1], [1, 2]])
    graph = {r: (edge, torch.ones(2)) for r in ("ppi", "tf")}
    for width in (768, 1024):
        for mode in ("sequence_only", "hgnt"):
            model = WiderCAD(16, mode, 0.3, 42, width, "gcn2")
            prediction = model(windows, graph)
            assert prediction.shape == (6,) and torch.isfinite(prediction).all()
            prediction.square().mean().backward()
            assert model.aggregate.project[0].weight.grad is not None
            if mode == "hgnt":
                assert model.downstream.convolutions["ppi"].layers[0].lin.weight.grad is not None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", nargs="+", choices=tuple(VARIANT), default=list(VARIANT))
    parser.add_argument("--tissues", nargs="+", choices=("leaf", "root"), default=["leaf", "root"])
    parser.add_argument("--widths", nargs="+", type=int, default=[768, 1024])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 456, 1024])
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr_patience", type=int, default=5)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--feature_normalization", choices=("train_zscore",), default="train_zscore")
    parser.add_argument("--plant_expression_source", choices=("external",), default="external")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--features_dir", type=Path, default=HERE / "features_masked_unk_v2")
    parser.add_argument("--output_dir", type=Path, default=HERE / "Results_PlantCAD2_Wider_Graph")
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()
    smoke_test()
    if args.smoke_test:
        print("Wider PlantCAD2 graph smoke test passed", flush=True)
        return
    if any(width <= 512 or width % 4 for width in args.widths):
        parser.error("Widths must be multiples of four and exceed the 512-d baseline")
    torch.set_num_threads(4)
    os.environ["PLANT_EXPRESSION_SOURCE"] = "external"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {"species": args.species, "tissues": args.tissues, "widths": args.widths,
              "seeds": args.seeds, "epochs": args.epochs, "patience": args.patience,
              "learning_rate": args.learning_rate, "weight_decay": args.weight_decay,
              "dropout": args.dropout, "features_dir": str(args.features_dir.resolve()),
              "variants": VARIANT, "comparison": "matched width-specific no-graph and graph"}
    config_path = args.output_dir / "run_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(f"Existing run configuration differs: {config_path}")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    for species in args.species:
        variant = VARIANT[species]
        operator = variant.split("_")[0]
        for seed in args.seeds:
            task = build_task(species, seed, args.output_dir / "splits" / species / f"seed_{seed}")
            cache = load_windows("plantcad2", species, task["genes"], task["reference"],
                                 args.features_dir)
            for tissue in args.tissues:
                for width in args.widths:
                    for mode in ("sequence_only", "hgnt"):
                        experiment_task = task
                        if mode == "hgnt" and species == "sor":
                            empty = torch.empty((2, 0), dtype=torch.long)
                            experiment_task = {**task, "graph": {**task["graph"],
                                "tf": (empty, torch.empty(0))}}
                        name = f"plantcad2_w{width}" + (f"_{variant}" if mode == "hgnt" else "")
                        factory = lambda input_dim, model_mode, dropout, model_seed, width=width, operator=operator: WiderCAD(
                            input_dim, model_mode, dropout, model_seed, width, operator)
                        result = train_run(
                            args, name, species, tissue, seed, mode, experiment_task, cache,
                            model_factory=factory,
                            experiment_config={"node_width": width,
                                               "graph_variant": variant if mode == "hgnt" else None,
                                               "graph": "PPI-only" if mode == "hgnt" and species == "sor"
                                               else "PPI/TF" if mode == "hgnt" else "none"},
                        )
                        path = (args.output_dir / name / species / tissue / mode /
                                f"seed_{seed}" / "result.json")
                        result["configuration"].update({"node_width": width,
                                                        "graph_variant": variant if mode == "hgnt" else None,
                                                        "graph": "PPI-only" if mode == "hgnt" and species == "sor"
                                                        else "PPI/TF" if mode == "hgnt" else "none"})
                        path.write_text(json.dumps(result, indent=2) + "\n")
                        summarize(args.output_dir)
    print("Finished PlantCAD2 wider graph comparison", flush=True)


if __name__ == "__main__":
    main()
