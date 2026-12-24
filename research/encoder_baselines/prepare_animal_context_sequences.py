#!/usr/bin/env python3
"""Regenerate only animal graph-node DNA sequences absent from the base 6 kb table."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
ALL = HERE.parent
V2 = ALL / "cross_species_v2"
sys.path.insert(0, str(V2))
from build_human_mouse_sequences import GENOMES, extract_sequence, parse_genes
from v2_config import GTF_PATHS
from pyfaidx import Fasta


def prepare(species):
    node_path = (ALL / "new_human_mouse/Results_HGNT_SequenceQuery_Softmax_300Epoch"
                 / species / "seed_42/data/graph_node_manifest.csv")
    with node_path.open() as handle:
        genes = [row["gene_id"] for row in csv.DictReader(handle)]
    base_path = V2 / "sequences" / f"{species}_canonical_6kb.tsv.gz"
    with gzip.open(base_path, "rt") as handle:
        base_ids = {row["gene_id"].split(".")[0]
                    for row in csv.DictReader(handle, delimiter="\t")}
    missing = sorted(set(genes) - base_ids)
    if not missing:
        print(f"{species}: all graph nodes have 6 kb DNA in base cache", flush=True)
        return
    output = HERE / "sequences" / f"{species}_new_graph_context_6kb.tsv.gz"
    if output.exists():
        with gzip.open(output, "rt") as handle:
            existing = [row["gene_id"] for row in csv.DictReader(handle, delimiter="\t")]
        if existing != missing:
            raise ValueError(f"{output}: existing gene list differs from required context nodes")
        print(f"{species}: verified {len(existing)} existing context sequences", flush=True)
        return
    annotation = parse_genes(GTF_PATHS[species], set(missing))
    if set(annotation) != set(missing):
        raise ValueError(f"{species}: {len(set(missing)-set(annotation))} nodes lack annotation")
    genome = Fasta(str(GENOMES[species]), as_raw=False, sequence_always_upper=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(output.suffix + ".tmp")
    with gzip.open(temp, "wt") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("gene_id", "chromosome", "start", "end", "strand", "sequence"))
        for gene in missing:
            info = annotation[gene]
            sequence = extract_sequence(genome, info)
            if len(sequence) != 6000:
                raise ValueError(f"Invalid length for {gene}")
            writer.writerow((gene, info["chromosome"], info["start"],
                             info["end"], info["strand"], sequence))
    temp.replace(output)
    audit = {"species": species, "node_manifest": str(node_path),
             "base_sequences": str(base_path), "missing_nodes_extracted": len(missing),
             "gtf": str(GTF_PATHS[species]), "genome": str(GENOMES[species]),
             "sequence_rule": "cross_species_v2/build_human_mouse_sequences.py",
             "output": str(output)}
    (output.parent / f"{species}_context_sequence_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", choices=("human", "mouse"), default="mouse")
    args = parser.parse_args()
    prepare(args.species)


if __name__ == "__main__":
    main()
