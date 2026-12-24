#!/usr/bin/env python3
"""Audited protein-coding expression task with one full STRING PPI graph."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from train_refseq_protein_coding_baselines import chromosome_split, load_targets


HERE = Path(__file__).resolve().parent
NETWORK = HERE / "Results_STRING_PPI_Only/network"
TARGET_EMBEDDINGS = HERE / "refseq_sequence_cache/crayfish_embeddings/crayfish_embeddings.pt"
NEIGHBOR_EMBEDDINGS = HERE / "refseq_sequence_cache/string_ppi_neighbor_embeddings/crayfish_embeddings.pt"


def load_reference(genes: list[str]) -> torch.Tensor:
    caches = [torch.load(path, map_location="cpu", weights_only=False)
              for path in (TARGET_EMBEDDINGS, NEIGHBOR_EMBEDDINGS)]
    if any(cache.get("assembly") != "GCF_040958095.1" for cache in caches):
        raise ValueError("NT caches are not from the audited RefSeq assembly")
    embeddings = {}
    for cache in caches:
        for gene, x in zip(cache["gene_ids"], cache["x"]):
            if gene in embeddings:
                raise ValueError(f"Duplicate NT embedding: {gene}")
            embeddings[gene] = x
    missing = set(genes) - embeddings.keys()
    if missing:
        raise ValueError(f"Missing frozen NT features for {len(missing)} graph nodes")
    return torch.stack([embeddings[gene] for gene in genes]).float()


def load_task(seed: int) -> dict:
    targets = load_targets()
    target_ids = targets.gene_id.tolist()
    with (NETWORK / "graph_node_manifest.csv").open(newline="") as handle:
        manifest = list(csv.DictReader(handle))
    genes = [row["gene_id"] for row in manifest]
    if genes[:len(target_ids)] != target_ids or len(genes) != len(set(genes)):
        raise ValueError("PPI graph node manifest does not match target gene order")
    if any(row["is_target"] != ("1" if i < len(target_ids) else "0")
           for i, row in enumerate(manifest)):
        raise ValueError("PPI graph target flags disagree with target genes")
    with (NETWORK / "ppi_edges.tsv").open(newline="") as handle:
        edges = list(csv.DictReader(handle, delimiter="\t"))
    a = np.array([int(row["source"]) for row in edges], dtype=np.int64)
    b = np.array([int(row["target"]) for row in edges], dtype=np.int64)
    if len(a) != 103832 or np.any(a >= len(genes)) or np.any(b >= len(genes)):
        raise ValueError("PPI edge cache count or endpoints changed")
    edge_index = torch.tensor(np.stack((np.concatenate((a, b)),
                                        np.concatenate((b, a)))), dtype=torch.long)
    graph = {"ppi": (edge_index, torch.ones(edge_index.shape[1], dtype=torch.float32))}
    split, chromosomes = chromosome_split(targets, seed)
    labels = torch.full((len(genes),), float("nan"), dtype=torch.float32)
    labels[:len(target_ids)] = torch.tensor(targets.label.to_numpy(np.float32))
    audit = json.loads((NETWORK / "audit.json").read_text())
    audit["split_chromosomes"] = chromosomes
    audit["split_sizes"] = {name: len(rows) for name, rows in split.items()}
    return {"genes": genes, "reference": load_reference(genes),
            "labels_raw": labels,
            "indices": {name: torch.tensor(rows, dtype=torch.long) for name, rows in split.items()},
            "graph": graph, "audit": audit}
