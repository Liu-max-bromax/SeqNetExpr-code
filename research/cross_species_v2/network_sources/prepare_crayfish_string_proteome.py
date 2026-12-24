#!/usr/bin/env python3
"""Prepare one RefSeq protein per annotated crayfish protein-coding gene."""

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW = HERE / "raw" / "crayfish_refseq"
PREFIX = "GCF_040958095.1_FALCON_Pclarkii_2.0"
GFF = RAW / f"{PREFIX}_genomic.gff.gz"
PROTEINS = RAW / f"{PREFIX}_protein.faa.gz"
MANIFEST = ROOT / "gene_manifests" / "crayfish.csv"
OUTPUT = HERE / "processed" / "crayfish_string_upload"


def attributes(field):
    return dict(item.split("=", 1) for item in field.split(";") if "=" in item)


def main():
    targets = set()
    with MANIFEST.open(newline="") as handle:
        for row in csv.DictReader(handle):
            targets.add(row["gene_id"])

    coding = set()
    protein_genes = defaultdict(set)
    with gzip.open(GFF, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9 or fields[2] not in {"gene", "CDS"}:
                continue
            attrs = attributes(fields[8])
            if fields[2] == "gene" and attrs.get("gene_biotype") == "protein_coding":
                coding.add(attrs["ID"])
            elif fields[2] == "CDS" and attrs.get("gene") and attrs.get("protein_id"):
                protein_genes[attrs["protein_id"]].add("gene-" + attrs["gene"])

    unique_protein_genes = {
        protein: next(iter(genes))
        for protein, genes in protein_genes.items()
        if len(genes) == 1 and next(iter(genes)) in coding
    }
    ambiguous = sum(len(genes) > 1 for genes in protein_genes.values())
    representatives = {}

    def consider(protein, chunks):
        gene = unique_protein_genes.get(protein)
        if gene is None:
            return
        sequence = "".join(chunks).rstrip("*")
        if not sequence:
            return
        current = representatives.get(gene)
        if current is None or len(sequence) > len(current[1]):
            representatives[gene] = (protein, sequence)

    with gzip.open(PROTEINS, "rt") as handle:
        protein, chunks = None, []
        for line in handle:
            if line.startswith(">"):
                if protein is not None:
                    consider(protein, chunks)
                protein = line[1:].split(None, 1)[0]
                chunks = []
            else:
                chunks.append(line.strip())
        if protein is not None:
            consider(protein, chunks)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    fasta = OUTPUT / "crayfish_complete_representative_proteins.fa"
    mapping = OUTPUT / "representative_protein_gene_map.tsv"
    with fasta.open("w") as fa, mapping.open("w", newline="") as table:
        writer = csv.writer(table, delimiter="\t")
        writer.writerow(["protein_id", "gene_id", "target_gene", "length_aa"])
        for gene in sorted(representatives):
            protein, sequence = representatives[gene]
            fa.write(f">{protein}\n{sequence}\n")
            writer.writerow([protein, gene, int(gene in targets), len(sequence)])

    report = {
        "source_gff": str(GFF),
        "source_protein_fasta": str(PROTEINS),
        "annotated_protein_coding_genes": len(coding),
        "representative_proteins": len(representatives),
        "target_genes_in_proteome": len(set(representatives) & targets),
        "non_target_genes_in_proteome": len(set(representatives) - targets),
        "annotated_genes_missing_protein": len(coding - set(representatives)),
        "ambiguous_protein_to_gene_ids": ambiguous,
        "fasta": str(fasta),
        "mapping": str(mapping),
    }
    (OUTPUT / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
