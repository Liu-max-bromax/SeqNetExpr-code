#!/usr/bin/env python3
"""Validate completed frozen-window caches and summarize window counts."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from extract_window_embeddings import HERE, load_sequences


def audit(directory, species):
    config = json.loads((directory / "config.json").read_text())
    expected, _ = load_sequences(species)
    if len(expected) != config["n_genes"]:
        raise ValueError("Config gene count differs from current sequence inputs")
    ids, distributions = [], Counter()
    dimensions = set()
    max_token_windows = 0
    for path in sorted(directory.glob("chunk_*.pt")):
        chunk = torch.load(path, map_location="cpu", weights_only=False)
        genes, x, offsets, intervals = (chunk["gene_ids"], chunk["window_x"],
                                        chunk["offsets"], chunk["window_bp"])
        if offsets.numel() != len(genes) + 1 or offsets[0] != 0 or offsets[-1] != len(x):
            raise ValueError(f"Invalid offsets: {path}")
        if len(intervals) != len(x) or not torch.isfinite(x).all():
            raise ValueError(f"Invalid features or intervals: {path}")
        dimensions.add(x.shape[1])
        for index in range(len(genes)):
            spans = intervals[offsets[index]:offsets[index + 1]].tolist()
            if not spans or spans[0][0] != 0 or spans[-1][1] != 6000:
                raise ValueError(f"Incomplete 6 kb windows: {path}/{genes[index]}")
            if any(spans[i][1] != spans[i + 1][0] for i in range(len(spans) - 1)):
                raise ValueError(f"Overlapping or gapped windows: {path}/{genes[index]}")
            distributions[len(spans)] += 1
            max_token_windows = max(max_token_windows, len(spans))
        ids.extend(genes)
    if ids != expected or len(dimensions) != 1:
        raise ValueError(f"{directory}: incomplete/misaligned genes or mixed dimensions")
    report = {"model": config["model"], "species": species,
              "n_genes": len(ids), "embedding_dim": dimensions.pop(),
              "windows_per_gene": dict(sorted(distributions.items())),
              "max_windows_per_gene": max_token_windows,
              "complete_6kb_coverage": True, "gene_order_match": True,
              "feature_source": str(directory)}
    (directory / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--species", nargs="+", required=True,
                        choices=("human", "mouse", "zea", "sol", "ara", "sor", "crayfish"))
    parser.add_argument("--features_dir", type=Path,
                        default=HERE / "features_masked_unk_v2")
    args = parser.parse_args()
    for species in args.species:
        audit(args.features_dir / args.model / species, species)


if __name__ == "__main__":
    main()
