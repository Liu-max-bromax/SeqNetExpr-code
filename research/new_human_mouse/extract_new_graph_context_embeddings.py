#!/usr/bin/env python3
"""Extract NT features for connected PPI/TF graph nodes absent from the base cache."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from pathlib import Path

import torch
from pyfaidx import Fasta


HERE = Path(__file__).resolve().parent
V2 = HERE.parent / "cross_species_v2"
sys.path.insert(0, str(V2))

from build_human_mouse_sequences import GENOMES, extract_sequence, parse_genes
from extract_human_nt_embeddings_v2 import embed_sequences, load_model
from strict_data import canonical_id, embedding_path
from v2_config import GRAPH_DIR, GTF_PATHS


OUTPUT_DIR = HERE / "processed_features" / "new_graph_context"


def graph_endpoints(species):
    genes = set()
    for relation in ("ppi", "tf"):
        graph = torch.load(GRAPH_DIR / f"{species}_{relation}_strict.pt", map_location="cpu", weights_only=False)
        if graph.get("contains_expression_derived_edges", True):
            raise ValueError(f"{species}/{relation}: expression-derived edges are not allowed")
        genes.update(canonical_id(graph["gene_ids"][index], species) for index in torch.unique(graph["edge_index"]).tolist())
    return genes


def missing_endpoints(species):
    base = torch.load(embedding_path(species), map_location="cpu", weights_only=False)
    ids = base.get("gene_ids", base.get("target_genes"))
    if ids is None or len(ids) != base["x"].shape[0]:
        raise ValueError(f"{species}: malformed base embedding cache")
    available = {canonical_id(gene, species) for gene in ids}
    if len(available) != len(ids):
        raise ValueError(f"{species}: duplicate canonical embedding IDs")
    return sorted(graph_endpoints(species) - available)


def write_sequences(species, genes, path):
    annotation = parse_genes(GTF_PATHS[species], set(genes))
    missing = set(genes) - set(annotation)
    if missing:
        raise ValueError(f"{species}: {len(missing)} graph edge endpoints lack GTF coordinates: {sorted(missing)[:8]}")
    genome = Fasta(str(GENOMES[species]), as_raw=False, sequence_always_upper=True)
    with gzip.open(path, "wt") as handle:
        handle.write("gene_id\tchromosome\tstart\tend\tstrand\tsequence\n")
        for gene in genes:
            info = annotation[gene]
            sequence = extract_sequence(genome, info)
            handle.write(f"{gene}\t{info['chromosome']}\t{info['start']}\t{info['end']}\t{info['strand']}\t{sequence}\n")


def read_sequences(path):
    with gzip.open(path, "rt") as handle:
        if next(handle).rstrip("\n") != "gene_id\tchromosome\tstart\tend\tstrand\tsequence":
            raise ValueError(f"{path}: unexpected sequence columns")
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 6 or len(fields[-1]) != 6000:
                raise ValueError(f"{path}: invalid sequence row")
            yield fields[0], fields[-1]


def run_species(species, args):
    genes = missing_endpoints(species)
    print(f"{species}: {len(genes)} connected graph nodes missing NT features", flush=True)
    if not genes:
        return
    annotation = parse_genes(GTF_PATHS[species], set(genes))
    if len(annotation) != len(genes):
        raise ValueError(f"{species}: {len(genes)-len(annotation)} connected nodes cannot be extracted")
    if args.audit_only:
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sequence_path = OUTPUT_DIR / f"{species}_new_graph_context_6kb.tsv.gz"
    output_path = OUTPUT_DIR / f"{species}_nt_embeddings.pt"
    chunk_dir = OUTPUT_DIR / f"{species}_chunks"
    chunk_dir.mkdir(exist_ok=True)
    if output_path.exists():
        existing = torch.load(output_path, map_location="cpu", weights_only=False)
        if existing["gene_ids"] != genes or existing["x"].shape[0] != len(genes):
            raise ValueError(f"{output_path}: existing cache does not match the graph endpoints")
        print(f"{species}: validated existing {output_path}", flush=True)
        return
    if not sequence_path.exists():
        genome = Fasta(str(GENOMES[species]), as_raw=False, sequence_always_upper=True)
        with gzip.open(sequence_path, "wt") as handle:
            handle.write("gene_id\tchromosome\tstart\tend\tstrand\tsequence\n")
            for gene in genes:
                info = annotation[gene]
                sequence = extract_sequence(genome, info)
                handle.write(f"{gene}\t{info['chromosome']}\t{info['start']}\t{info['end']}\t{info['strand']}\t{sequence}\n")
    rows = list(read_sequences(sequence_path))
    if [gene for gene, _ in rows] != genes:
        raise ValueError(f"{sequence_path}: gene list changed")

    tokenizer = model = None
    chunks = []
    for chunk_index in range(math.ceil(len(genes) / args.chunk_size)):
        left = chunk_index * args.chunk_size
        subset = rows[left:left + args.chunk_size]
        chunk_path = chunk_dir / f"chunk_{chunk_index:04d}.pt"
        if chunk_path.exists():
            chunk = torch.load(chunk_path, map_location="cpu", weights_only=False)
            if chunk["gene_ids"] != [gene for gene, _ in subset] or chunk["x"].shape != (len(subset), 2560):
                raise ValueError(f"{chunk_path}: stale or invalid chunk")
        else:
            if model is None:
                tokenizer, model = load_model(args.device)
            matrix = embed_sequences(tokenizer, model, [sequence for _, sequence in subset], args.batch_size, 1000, args.device)
            if matrix.shape != (len(subset), 2560) or not torch.isfinite(matrix).all():
                raise ValueError(f"{species}: invalid NT embedding chunk {chunk_index}")
            chunk = {"gene_ids": [gene for gene, _ in subset], "x": matrix}
            torch.save(chunk, chunk_path)
        chunks.append(chunk)
        print(f"{species}: {min(left + len(subset), len(genes))}/{len(genes)} features ready", flush=True)

    matrix = torch.cat([chunk["x"] for chunk in chunks], dim=0)
    result = {
        "gene_ids": genes, "x": matrix, "species": species,
        "model": "Nucleotide-Transformer-2.5b",
        "sequence_source": str(sequence_path),
        "pooling": "attention-mask mean of final hidden layer",
        "max_length": 1000,
    }
    torch.save(result, output_path)
    (OUTPUT_DIR / f"{species}_audit.json").write_text(json.dumps({
        "species": species, "connected_nodes_missing_from_base": len(genes),
        "extracted_nodes": len(genes), "sequence_length": 6000,
        "regions": {"tss": [-2000, 1000], "tts": [-1000, 2000]},
        "sequence_path": str(sequence_path), "feature_path": str(output_path),
    }, indent=2) + "\n")
    print(f"{species}: saved {matrix.shape} -> {output_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", choices=("human", "mouse", "all"), default="all")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--chunk_size", type=int, default=256)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--audit_only", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.chunk_size < 1:
        parser.error("batch and chunk sizes must be positive")
    for species in (("human", "mouse") if args.species == "all" else (args.species,)):
        run_species(species, args)


if __name__ == "__main__":
    main()
