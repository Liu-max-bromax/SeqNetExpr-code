"""Paired rice pooling ablations with fixed labels, splits and graph settings."""

import argparse
from pathlib import Path

import torch

from train_rice_graph_search import train_one as train_graph
from train_rice_hgnt import (HERE, load_graph, train_one as train_sequence)


POOLINGS = ("max", "mean_repeat", "mean_max", "region_mean")
VARIANTS = ("gcn2_ntquery", "sage1_ntquery", "sage2_gate")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--poolings", nargs="+", choices=POOLINGS, default=list(POOLINGS))
    parser.add_argument("--variants", nargs="+", choices=VARIANTS,
                        default=list(VARIANTS))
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
    parser.add_argument("--output-dir", type=Path,
                        default=HERE / "Results_Rice_Pooling")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    args.save_checkpoints = False
    output_root = args.output_dir
    for pooling in args.poolings:
        source = "embeddings" if pooling == "mean_repeat" else pooling
        path = HERE / f"prepared/embeddings/rice_agro_{source}.pt"
        cache = torch.load(path, map_location="cpu", weights_only=False)
        if pooling == "region_mean" and cache.get("region_boundary") != "exact_3000bp_after_original_head_tail_token_truncation":
            raise ValueError("Region feature cache has not been boundary-corrected")
        genes = list(cache["gene_ids"])
        x = cache["x"].float().contiguous()
        if (pooling != "mean_repeat" and cache.get("pooling") != pooling) or x.shape[0] != len(genes):
            raise ValueError(f"Invalid cache: {path}")
        if pooling == "mean_repeat":
            x = torch.cat((x, x), dim=1)
        if len(genes) != len(set(genes)) or not torch.isfinite(x).all():
            raise ValueError(f"Invalid feature values or gene IDs: {path}")
        index = {gene: i for i, gene in enumerate(genes)}
        graphs = {"ppi": load_graph(HERE / "prepared/string700_gene_edges.tsv", index, True),
                  "tf": load_graph(HERE / "prepared/plantregmap_tf_target_edges.tsv", index, False)}
        print(f"Pooling={pooling}, shape={tuple(x.shape)}", flush=True)
        for tissue in args.tissues:
            for seed in args.seeds:
                args.output_dir = output_root / pooling
                train_sequence("sequence", tissue, seed, genes, x, graphs, args)
            for variant in args.variants:
                for seed in args.seeds:
                    train_graph(variant, tissue, seed, genes, x, graphs, args)


if __name__ == "__main__":
    main()
