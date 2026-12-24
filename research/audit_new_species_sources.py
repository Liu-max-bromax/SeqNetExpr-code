"""Audit EBI TPM IDs against versioned Ensembl protein-coding genes."""

import csv
import gzip
import json
import re
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree


ROOT = Path(__file__).resolve().parent


def read_tpm(path):
    with path.open(newline="") as handle:
        rows = csv.reader(handle, delimiter="\t")
        header = next(rows)
        ids = {row[0] for row in rows if row}
    return header[2:], ids


def gff_genes(path):
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9 or fields[2] != "gene":
                continue
            attrs = dict(part.split("=", 1) for part in fields[8].split(";") if "=" in part)
            yield fields[0], attrs.get("gene_id", ""), attrs.get("biotype", "")


def gtf_genes(path):
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9 or fields[2] != "gene":
                continue
            attrs = dict(re.findall(r'(\w+) "([^"]+)"', fields[8]))
            yield fields[0], attrs.get("gene_id", ""), attrs.get("gene_biotype", "")


def groups(path):
    tree = ElementTree.parse(path)
    return {item.attrib["id"]: item.attrib.get("label", "")
            for item in tree.iter("assay_group")}


def audit(name, accession, annotation, parser, chromosomes):
    base = ROOT / name / "raw"
    ebi = base / "ebi"
    cols, expression_ids = read_tpm(ebi / f"{accession}-tpms.tsv")
    coding = {gene for chrom, gene, kind in parser(base / annotation)
              if kind == "protein_coding" and chrom in chromosomes}
    all_genes = {gene for _, gene, _ in parser(base / annotation)}
    by_chr = Counter(chrom for chrom, gene, kind in parser(base / annotation)
                     if kind == "protein_coding" and chrom in chromosomes)
    return {
        "species": name,
        "accession": accession,
        "expression_gene_ids": len(expression_ids),
        "annotation_gene_ids": len(all_genes),
        "autosomal_protein_coding": len(coding),
        "coding_with_tpm": len(coding & expression_ids),
        "coding_without_tpm": len(coding - expression_ids),
        "tpm_without_annotation": len(expression_ids - all_genes),
        "autosomal_coding_by_chromosome": dict(sorted(by_chr.items(), key=lambda x: int(x[0]))),
        "tpm_groups": {col: groups(ebi / f"{accession}-configuration.xml").get(col)
                       for col in cols},
    }


if __name__ == "__main__":
    results = [
        audit("new_rice", "E-MTAB-2037",
              "ensembl_plants_63/Oryza_sativa.IRGSP-1.0.63.gff3.gz",
              gff_genes, {str(i) for i in range(1, 13)}),
        audit("new_zebrafish", "E-ERAD-475",
              "ensembl_116/Danio_rerio.GRCz11.116.gtf.gz",
              gtf_genes, {str(i) for i in range(1, 26)}),
    ]
    print(json.dumps(results, ensure_ascii=False, indent=2))
