#!/usr/bin/env python3
"""Pair every protein-coding target with one neighbor from the audited strict PPI graph."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pyfaidx import Fasta

from prepare_updated_baseline_inputs import BASE_MAP, GENOMES, OUTPUT, parse_relevant_gtf, target_manifest
from train_HGNT_new_graphs import HERE, V2


GRAPH_DIR = V2 / "network_sources" / "processed" / "graphs"


def one_hot(sequence):
    if len(sequence) != 3000:
        raise ValueError("Expected 3kb DNA input")
    encoded = BASE_MAP[np.frombuffer(sequence.upper().encode("ascii"), dtype=np.uint8)]
    valid = encoded >= 0
    result = np.zeros((4, 3000), dtype=np.uint8)
    result[encoded[valid], np.flatnonzero(valid)] = 1
    return torch.from_numpy(result)


def extract_old_3kb(genome, location):
    chrom, start0, end, strand = location
    start = start0 + 1
    try:
        if strand == "+":
            promoter = str(genome[chrom][start - 1000:start + 500])
            terminator = str(genome[chrom][end - 500:end + 1000])
            sequence = promoter + terminator
        else:
            promoter = str(genome[chrom][end - 500:end + 1000].reverse.complement)
            terminator = str(genome[chrom][start - 1000:start + 500].reverse.complement)
            sequence = promoter + terminator
        return one_hot(sequence.upper().ljust(3000, "N")[:3000])
    except (KeyError, IndexError, ValueError):
        return torch.zeros((4, 3000), dtype=torch.uint8)


def load_sequence_bank(species, target_ids, ppi_endpoint_ids):
    old_path = HERE / "precomputed_sequences" / f"{species}_sequences.pt"
    old = torch.load(old_path, map_location="cpu", weights_only=False)
    old_ids = [str(gene).split(".")[0] for gene in old["target_genes"]]
    required = ppi_endpoint_ids | set(target_ids)
    bank = {gene: old["sequences"][i].to(torch.uint8) for i, gene in enumerate(old_ids) if gene in required}
    if species == "human":
        updated = torch.load(OUTPUT / "human_3kb_targets.pt", map_location="cpu", weights_only=False)
        for gene, sequence in zip(updated["target_genes"], updated["sequences"]):
            bank[gene] = sequence.to(torch.uint8)
    missing_context = ppi_endpoint_ids - set(bank) - set(target_ids)
    if missing_context:
        print(f"{species}: extracting {len(missing_context)} additional PPI-context 3kb sequences", flush=True)
        locations, _, _ = parse_relevant_gtf(species, missing_context)
        genome = Fasta(str(GENOMES[species]), sequence_always_upper=True)
        for gene in sorted(missing_context):
            bank[gene] = extract_old_3kb(genome, locations[gene])
    if set(target_ids) - set(bank):
        raise ValueError("Some prediction targets lack 3kb sequences")
    return bank, len(missing_context)


def prepare(species, output_dir, overwrite=False):
    destination = output_dir / f"{species}_deepcba_pairs.pt"
    if destination.exists() and not overwrite:
        print(f"Already exists: {destination}", flush=True)
        return
    manifest = target_manifest(species)
    target_ids = manifest["gene_id"].tolist()
    graph_path = GRAPH_DIR / f"{species}_ppi_strict.pt"
    graph = torch.load(graph_path, map_location="cpu", weights_only=False)
    if graph.get("contains_expression_derived_edges", True) or graph.get("contains_coexpression_edges", True):
        raise ValueError("DeepCBA requires the audited external PPI graph")
    graph_ids = [str(gene).split(".")[0] for gene in graph["gene_ids"]]
    if len(graph_ids) != len(set(graph_ids)):
        raise ValueError("Duplicate PPI graph gene IDs")
    neighbors = defaultdict(set)
    for a, b in graph["edge_index"].T.tolist():
        left, right = graph_ids[a], graph_ids[b]
        if left != right:
            neighbors[left].add(right)
            neighbors[right].add(left)
    endpoints = set(neighbors)
    bank, extracted_context = load_sequence_bank(species, target_ids, endpoints)
    paired = torch.empty((len(target_ids), 4, 6000), dtype=torch.uint8)
    chosen = []
    self_count = 0
    for index, gene in enumerate(target_ids):
        eligible = sorted(neighbor for neighbor in neighbors.get(gene, ()) if neighbor in bank)
        selected = eligible[0] if eligible else gene
        self_count += selected == gene
        paired[index, :, :3000] = bank[gene]
        paired[index, :, 3000:] = bank[selected]
        chosen.append(selected)
        if (index + 1) % 4000 == 0:
            print(f"{species}: paired {index + 1:,}/{len(target_ids):,} genes", flush=True)
    audit = {
        "species": species, "target_count": len(target_ids),
        "ppi_neighbor_count": len(target_ids) - self_count,
        "self_copy_count": self_count, "extra_context_sequences_extracted": extracted_context,
        "neighbor_rule": "lexicographically smallest available PPI neighbor; self if none",
        "ppi_source": str(graph_path), "data_augmentation": False,
        "graph_visibility": "full source PPI topology for all chromosome splits; no expression-derived edges",
    }
    torch.save({"sequences": paired, "target_genes": target_ids, "neighbor_genes": chosen, "audit": audit}, destination)
    pd.DataFrame({"target_gene": target_ids, "neighbor_gene": chosen}).to_csv(output_dir / f"{species}_deepcba_neighbor_manifest.csv", index=False)
    (output_dir / f"{species}_deepcba_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", choices=("human", "mouse", "all"), default="all")
    parser.add_argument("--output_dir", type=Path, default=OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    species_list = ("human", "mouse") if args.species == "all" else (args.species,)
    for species in species_list:
        prepare(species, args.output_dir, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
