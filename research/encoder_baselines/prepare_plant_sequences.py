#!/usr/bin/env python3
"""Prepare one shared 6 kb plant input per gene for frozen encoder comparisons."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

import torch
from pyfaidx import Fasta


HERE = Path(__file__).resolve().parent
PLANT = HERE.parent / "new_plant"
sys.path.insert(0, str(PLANT))
from go_to_agro_embedding import DATA_CONFIG, extract_sequence, parse_gtf_for_genes
from plant_paths import data_path


def prepare(species, output_dir):
    cache_path = PLANT / "Results_Plant_AgroNT/embeddings" / f"{species}_agro_embeddings.pt"
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    if cache.get("embedding_type") != "AgroNT":
        raise ValueError(f"Unexpected baseline cache: {cache_path}")
    genes = [str(gene) for gene in cache["gene_ids"]]
    if len(genes) != len(set(genes)):
        raise ValueError(f"Duplicate gene IDs in {cache_path}")
    config = DATA_CONFIG[species]
    gtf = Path(data_path(config["gene_model"]))
    genome_path = Path(data_path(config["genome"]))
    annotation = parse_gtf_for_genes(str(gtf), genes)
    if annotation["gene_id"].duplicated().any():
        raise ValueError(f"Duplicate GTF gene IDs for {species}")
    by_gene = annotation.set_index("gene_id")
    missing = set(genes) - set(by_gene.index)
    if missing:
        raise ValueError(f"{species}: {len(missing)} baseline genes lack GTF coordinates")
    path = output_dir / f"{species}_shared_6kb.tsv.gz"
    if path.exists():
        with gzip.open(path, "rt") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            observed = [row["gene_id"] for row in reader]
        if observed != genes:
            raise ValueError(f"Existing {path} does not match baseline gene order")
        print(f"{species}: verified existing {path} ({len(genes)} genes)", flush=True)
        return
    genome = Fasta(str(genome_path), as_raw=True, sequence_always_upper=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    high_n = 0
    ambiguous_genes = 0
    ambiguous_bases = 0
    with gzip.open(temporary, "wt") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("gene_id", "chromosome", "start", "end", "strand", "sequence"))
        for index, gene in enumerate(genes, 1):
            info = by_gene.loc[gene]
            sequence = extract_sequence(genome, info)
            if len(sequence) != 6000 or set(sequence) - set("ACGTRYSWKMBDHVN"):
                raise ValueError(f"Invalid 6 kb DNA sequence for {gene}")
            high_n += sequence.count("N") > 3000
            n_ambiguous = sum(base not in "ACGTN" for base in sequence)
            ambiguous_genes += n_ambiguous > 0
            ambiguous_bases += n_ambiguous
            writer.writerow((gene, info["chromosome"], info["start"],
                             info["end"], info["strand"], sequence))
            if index % 10000 == 0:
                print(f"{species}: {index}/{len(genes)} sequences", flush=True)
    temporary.replace(path)
    audit = {"species": species, "n_genes": len(genes), "sequence_length": 6000,
             "region_order": "TSS 3 kb then TTS 3 kb, strand-oriented",
             "region_rule": "same as new_plant/go_to_agro_embedding.py",
             "reference_gene_cache": str(cache_path), "gtf": str(gtf),
             "genome": str(genome_path), "high_n_count": high_n,
             "iupac_ambiguous_genes": ambiguous_genes,
             "iupac_ambiguous_bases": ambiguous_bases,
             "shared_between_tissues": True, "path": str(path)}
    (output_dir / f"{species}_sequence_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", nargs="+", choices=DATA_CONFIG,
                        default=list(DATA_CONFIG))
    parser.add_argument("--output_dir", type=Path, default=HERE / "sequences")
    args = parser.parse_args()
    for species in args.species:
        prepare(species, args.output_dir)


if __name__ == "__main__":
    main()
