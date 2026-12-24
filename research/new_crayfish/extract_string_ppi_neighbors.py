#!/usr/bin/env python3
"""Extract same-assembly 6 kb inputs for unlabeled STRING PPI neighbors."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

from pyfaidx import Fasta

from extract_refseq_dual_sequences import WINDOWS, extract_oriented_windows


HERE = Path(__file__).resolve().parent
V2 = HERE.parent / "cross_species_v2/network_sources/raw/crayfish_refseq"
MANIFEST = HERE / "Results_STRING_PPI_Only/network/graph_node_manifest.csv"
GFF = V2 / "GCF_040958095.1_FALCON_Pclarkii_2.0_genomic.gff.gz"
FASTA = V2 / "GCF_040958095.1_FALCON_Pclarkii_2.0_genomic.fna"
OUTPUT = HERE / "refseq_sequence_cache/string_ppi_neighbor_sequences_6000.tsv.gz"


def attributes(text: str) -> dict[str, str]:
    return dict(item.split("=", 1) for item in text.split(";") if "=" in item)


def extract(manifest: Path, gff: Path, fasta: Path, output: Path) -> None:
    with manifest.open(newline="") as handle:
        external = {row["gene_id"] for row in csv.DictReader(handle) if row["is_target"] == "0"}
    if not external:
        raise ValueError("No external PPI neighbor genes in graph manifest")
    coordinates = {}
    with gzip.open(gff, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9 or fields[2] != "gene":
                continue
            gene = attributes(fields[8]).get("ID")
            if gene in external:
                if gene in coordinates:
                    raise ValueError(f"Duplicate GFF gene: {gene}")
                coordinates[gene] = {"gene_id": gene, "refseq_accession": fields[0],
                                     "start": int(fields[3]), "end": int(fields[4]),
                                     "strand": fields[6]}
    if set(coordinates) != external:
        raise ValueError(f"Missing GFF coordinates for {len(external - set(coordinates))} neighbors")
    genome = Fasta(str(fasta), as_raw=True, sequence_always_upper=True, rebuild=False)
    if output.exists():
        with gzip.open(output, "rt") as handle:
            records = list(csv.DictReader(handle, delimiter="\t"))
        existing = {row["gene_id"] for row in records}
        if (existing == external and len(records) == len(external)
                and all(len(row["sequence"]) == 6000 for row in records)):
            print(f"Verified existing {output}: {len(existing)} complete neighbors", flush=True)
            return
        raise ValueError(f"Existing file has wrong gene set: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    padded = 0
    with gzip.open(output, "wt", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["gene_id", "sequence"])
        for gene in sorted(external):
            sequence, padding = extract_oriented_windows(genome, coordinates[gene], WINDOWS["6kb"])
            writer.writerow([gene, sequence])
            padded += int(padding > 0)
    audit = {"assembly": "GCF_040958095.1", "gff": str(gff), "fasta": str(fasta),
             "window": "TSS(2kb upstream+1kb downstream)+TTS(1kb upstream+2kb downstream)",
             "non_target_genes": len(external), "genes_with_contig_padding": padded,
             "output": str(output)}
    output.with_suffix(".audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--gff", type=Path, default=GFF)
    parser.add_argument("--fasta", type=Path, default=FASTA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    extract(args.manifest, args.gff, args.fasta, args.output)


if __name__ == "__main__":
    main()
