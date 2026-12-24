"""Train-only feature-standardized controls for the rice pooling study."""

import argparse
from pathlib import Path

import torch

from train_rice_graph_search import train_one as train_graph
from train_rice_hgnt import (HERE, load_graph, load_target_data,
                             train_one as train_sequence)


POOLINGS = ("mean", "mean_repeat", "mean_max", "region_mean")
VARIANTS = ("gcn2_ntquery", "sage1_ntquery", "sage2_gate")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--poolings", nargs="+", choices=POOLINGS,
                        default=list(POOLINGS))
    parser.add_argument("--variants", nargs="+", choices=VARIANTS,
                        default=["gcn2_ntquery", "sage2_gate"])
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
                        default=HERE / "Results_Rice_Pooling_Zscore")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    args.save_checkpoints = False
    output_root = args.output_dir
    for pooling in args.poolings:
        source = "embeddings" if pooling in ("mean", "mean_repeat") else pooling
        path = HERE / f"prepared/embeddings/rice_agro_{source}.pt"
        cache = torch.load(path, map_location="cpu", weights_only=False)
        genes = list(cache["gene_ids"])
        x = cache["x"].float().contiguous()
        if pooling == "mean_repeat":
            x = torch.cat((x, x), dim=1)
        if len(genes) != len(set(genes)) or x.shape[0] != len(genes):
            raise ValueError(f"Invalid feature cache: {path}")
        if pooling == "region_mean" and cache.get("region_boundary") != "exact_3000bp_after_original_head_tail_token_truncation":
            raise ValueError("Region features have not been boundary-corrected")
        index = {gene: i for i, gene in enumerate(genes)}
        graphs = {"ppi": load_graph(HERE / "prepared/string700_gene_edges.tsv", index, True),
                  "tf": load_graph(HERE / "prepared/plantregmap_tf_target_edges.tsv", index, False)}
        for tissue in args.tissues:
            for seed in args.seeds:
                _, splits, _ = load_target_data(tissue, seed, index)
                train = x[splits["train"]]
                mean = train.mean(0)
                std = train.std(0, unbiased=False).clamp_min(1e-4)
                transformed = ((x - mean) / std).contiguous()
                if not torch.isfinite(transformed).all():
                    raise ValueError(f"Non-finite standardized features: {pooling}/{seed}")
                args.output_dir = output_root / pooling
                print(f"Pooling={pooling} tissue={tissue} seed={seed} "
                      f"shape={tuple(transformed.shape)}", flush=True)
                train_sequence("sequence", tissue, seed, genes, transformed, graphs, args)
                for variant in args.variants:
                    train_graph(variant, tissue, seed, genes, transformed, graphs, args)


if __name__ == "__main__":
    main()
