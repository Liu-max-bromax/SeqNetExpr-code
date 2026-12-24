#!/usr/bin/env python3
"""Frozen PlantCAD2: isolate GATv2 graph-branch width and head-count effects."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

if (__name__ == "__main__" and "--smoke_test" not in sys.argv
        and "cpu" not in sys.argv and not Path("/dev/nvidia0").exists()):
    raise SystemExit("CUDA GPU is not visible; no training was started")

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATv2Conv

HERE = Path(__file__).resolve().parent


VARIANTS = {
    "d512_h4": (512, 4, 128),
    "d512_h8": (512, 8, 64),
    "d768_h4": (768, 4, 192),
    "d768_h8": (768, 8, 96),
    "d768_h8_wide": (768, 8, 192),
}


class ProjectedGAT(nn.Module):
    def __init__(self, graph_width: int, heads: int, head_width: int):
        super().__init__()
        self.input = nn.Identity() if graph_width == 512 else nn.Linear(512, graph_width)
        self.conv = GATv2Conv(graph_width, head_width, heads=heads, concat=True,
                              add_self_loops=True, dropout=0.0)
        output_width = heads * head_width
        self.output = nn.Identity() if output_width == 512 else nn.Linear(output_width, 512)

    def forward(self, x, edge_index):
        graph_input = F.gelu(self.input(x)) if not isinstance(self.input, nn.Identity) else x
        return self.output(self.conv(graph_input, edge_index))


class GraphWidthHeads(nn.Module):
    def __init__(self, input_dim, mode, dropout, seed, variant):
        super().__init__()
        if mode != "hgnt" or variant not in VARIANTS:
            raise ValueError((mode, variant))
        from train_backbone_comparison import PlantStyleQV, WindowAggregator, initialized

        self.aggregate = WindowAggregator(input_dim, hidden_dim=512, seed=seed)
        self.downstream = initialized(lambda: PlantStyleQV(512, 512, dropout), seed + 202)
        self.downstream.projection = nn.Identity()
        if variant != "d512_h4":
            graph_width, heads, head_width = VARIANTS[variant]
            self.downstream.convolutions = nn.ModuleDict({
                relation: initialized(
                    lambda: ProjectedGAT(graph_width, heads, head_width), seed + 303 + index)
                for index, relation in enumerate(("ppi", "tf"))
            })

    def forward(self, windows, graphs):
        sequence = self.aggregate(windows["x"], windows["gene_index"],
                                  windows["region"], windows["n_genes"])
        return self.downstream(sequence, graphs, None).reshape(-1)


def smoke_test(variants):
    torch.manual_seed(11)
    windows = {"x": torch.randn(8, 16),
               "gene_index": torch.tensor([0, 0, 1, 2, 2, 3, 4, 4]),
               "region": torch.full((8,), 2, dtype=torch.long), "n_genes": 5}
    edge = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    graph = {name: (edge, torch.ones(edge.shape[1])) for name in ("ppi", "tf")}
    for variant in variants:
        model = GraphWidthHeads(16, "hgnt", 0.3, 42, variant)
        prediction = model(windows, graph)
        assert prediction.shape == (5,) and torch.isfinite(prediction).all(), variant
        prediction.square().mean().backward()
        assert model.aggregate.project[0].weight.grad is not None, variant
        conv = model.downstream.convolutions["ppi"]
        layer = conv if variant == "d512_h4" else conv.conv
        assert layer.lin_l.weight.grad is not None, variant
        print(f"{variant}: total={sum(p.numel() for p in model.parameters())} "
              f"graph_branch={sum(p.numel() for p in model.downstream.convolutions.parameters())}",
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", nargs="+", choices=("zea", "sol", "ara", "sor"), default=["ara"])
    parser.add_argument("--tissues", nargs="+", choices=("leaf", "root"), default=["leaf"])
    parser.add_argument("--variants", nargs="+", choices=tuple(VARIANTS), default=list(VARIANTS))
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
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--features_dir", type=Path, default=HERE / "features_masked_unk_v2")
    parser.add_argument("--output_dir", type=Path, default=HERE / "Results_PlantCAD2_Graph_Width_Heads")
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if not args.smoke_test and args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA GPU is not visible; run later rather than starting a slow CPU trial")
    if args.smoke_test:
        smoke_test((args.variants[0],))
        return
    from train_backbone_comparison import build_task, load_windows, summarize, train_run

    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Duplicate seeds")
    os.environ["PLANT_EXPRESSION_SOURCE"] = "external"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {"species": args.species, "tissues": args.tissues,
              "variants": args.variants, "seeds": args.seeds,
              "epochs": args.epochs, "patience": args.patience,
              "learning_rate": args.learning_rate, "weight_decay": args.weight_decay,
              "dropout": args.dropout, "feature_normalization": args.feature_normalization,
              "plant_expression_source": args.plant_expression_source,
              "features_dir": str(args.features_dir.resolve()),
              "model": "frozen PlantCAD2; 512-d window aggregator and QV fusion; graph branch varies"}
    path = args.output_dir / "run_config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError(f"Configuration differs from existing output: {path}")
    path.write_text(json.dumps(config, indent=2) + "\n")
    for species in args.species:
        for seed in args.seeds:
            task = build_task(species, seed, args.output_dir / "splits" / species / f"seed_{seed}")
            cache = load_windows("plantcad2", species, task["genes"], task["reference"],
                                 args.features_dir)
            for tissue in args.tissues:
                for variant in args.variants:
                    graph_width, heads, head_width = VARIANTS[variant]
                    factory = lambda dim, mode, dropout, s, variant=variant: GraphWidthHeads(
                        dim, mode, dropout, s, variant)
                    train_run(args, f"plantcad2_graph_{variant}", species, tissue, seed,
                              "hgnt", task, cache, model_factory=factory,
                              experiment_config={"encoder_frozen": True, "graph_operator": "gatv2",
                                                 "graph_depth": 1, "graph_width": graph_width,
                                                 "graph_heads": heads,
                                                 "graph_head_width": head_width,
                                                 "sequence_and_fusion_width": 512})
                    summarize(args.output_dir)


if __name__ == "__main__":
    main()
