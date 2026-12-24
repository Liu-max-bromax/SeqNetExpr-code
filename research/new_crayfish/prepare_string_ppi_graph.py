#!/usr/bin/env python3
"""Build an unweighted RefSeq gene graph from the archived STRING upload."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path

from train_refseq_protein_coding_baselines import load_targets


HERE = Path(__file__).resolve().parent
V2 = HERE.parent / "cross_species_v2/network_sources"
LINKS = V2 / "raw/crayfish_string_STRG0B06IKE_v12.5/STRG0B06IKE.protein.links.v12.5.txt.gz"
MAPPING = V2 / "processed/crayfish_string_upload/representative_protein_gene_map.tsv"
DEFAULT_OUTPUT = HERE / "Results_STRING_PPI_Only/network"


def build(links: Path, mapping: Path, output: Path, minimum_score: int) -> None:
    if not 0 <= minimum_score <= 1000:
        raise ValueError("STRING score must be between 0 and 1000")
    targets = load_targets().gene_id.tolist()
    target_set = set(targets)
    with mapping.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    protein_to_gene = {row["protein_id"]: row["gene_id"] for row in rows}
    if len(protein_to_gene) != len(rows):
        raise ValueError("Duplicate representative protein IDs")
    if target_set - set(protein_to_gene.values()):
        raise ValueError("A target gene lacks a representative protein")

    edges: dict[tuple[str, str], int] = {}
    counts = Counter()
    with gzip.open(links, "rt") as handle:
        header = handle.readline().split()
        if header != ["protein1", "protein2", "combined_score"]:
            raise ValueError(f"Unexpected STRING header: {header}")
        for line in handle:
            counts["input_rows"] += 1
            left, right, score_text = line.split()
            score = int(score_text)
            if score < minimum_score:
                continue
            counts["above_threshold_rows"] += 1
            a = protein_to_gene.get(left.removeprefix("STRG0B06IKE."))
            b = protein_to_gene.get(right.removeprefix("STRG0B06IKE."))
            if a is None or b is None:
                counts["unmapped_rows"] += 1
                continue
            if a == b:
                counts["self_rows"] += 1
                continue
            key = tuple(sorted((a, b)))
            edges[key] = max(score, edges.get(key, 0))
    external = sorted({gene for edge in edges for gene in edge if gene not in target_set})
    genes = targets + external
    output.mkdir(parents=True, exist_ok=True)
    with (output / "graph_node_manifest.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["node_index", "gene_id", "is_target"])
        writer.writerows((i, gene, int(gene in target_set)) for i, gene in enumerate(genes))
    index = {gene: i for i, gene in enumerate(genes)}
    with (output / "ppi_edges.tsv").open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["source", "target", "score"])
        writer.writerows((index[a], index[b], score) for (a, b), score in sorted(edges.items()))
    degree = Counter(gene for edge in edges for gene in edge)
    audit = {"source": str(links), "mapping": str(mapping), "score_threshold": minimum_score,
             "string_upload": "STRG0B06IKE", "string_version": "12.5",
             "assembly": "GCF_040958095.1", "target_nodes": len(targets),
             "non_target_neighbor_nodes": len(external), "total_nodes": len(genes),
             "undirected_edges": len(edges), "covered_target_nodes": sum(gene in degree for gene in targets),
             "covered_non_target_nodes": sum(gene in degree for gene in external),
             "edge_weight_used_in_model": False, **counts}
    (output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--links", type=Path, default=LINKS)
    parser.add_argument("--mapping", type=Path, default=MAPPING)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--minimum_score", type=int, default=700)
    args = parser.parse_args()
    build(args.links, args.mapping, args.output, args.minimum_score)


if __name__ == "__main__":
    main()
