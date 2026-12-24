"""Prepare auditable labels and STRING gene edges for rice and zebrafish.

Only canonical autosomal protein-coding genes receive prediction labels.
Other annotated genes may remain as graph neighbours when they can be mapped.
"""

import argparse
import csv
import gzip
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree


ROOT = Path(__file__).resolve().parent


def open_text(path):
    return gzip.open(path, "rt") if path.suffix == ".gz" else path.open()


def gff_attributes(value):
    return dict(part.split("=", 1) for part in value.split(";") if "=" in part)


def gtf_attributes(value):
    return dict(re.findall(r'(\w+) "([^"]+)"', value))


def annotation(path, fmt, chromosomes):
    genes = {}
    proteins = defaultdict(set)
    with open_text(path) as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            row = line.rstrip("\n").split("\t")
            if len(row) != 9 or row[0] not in chromosomes:
                continue
            attrs = gff_attributes(row[8]) if fmt == "gff3" else gtf_attributes(row[8])
            gene = attrs.get("gene_id")
            if row[2] == "gene" and gene:
                genes[gene] = (row[0], attrs.get("biotype") or attrs.get("gene_biotype"))
            if row[2] == "CDS" and gene and attrs.get("protein_id"):
                proteins[attrs["protein_id"]].add(gene)
    return genes, {p: next(iter(g)) for p, g in proteins.items() if len(g) == 1}


def assay_groups(path):
    return {item.attrib["id"]: item.attrib["label"]
            for item in ElementTree.parse(path).iter("assay_group")}


def build_labels(base, accession, genes, selected=None):
    ebi = base / "raw/ebi"
    groups = assay_groups(ebi / f"{accession}-configuration.xml")
    if selected is None:
        selected = list(groups)
    source = ebi / f"{accession}-tpms.tsv"
    out = base / "prepared"
    out.mkdir(exist_ok=True)
    dest = out / "candidate_labels.tsv"
    counts = Counter()
    with source.open(newline="") as input_handle, dest.open("w", newline="") as output_handle:
        reader = csv.DictReader(input_handle, delimiter="\t")
        writer = csv.writer(output_handle, delimiter="\t")
        # Keep the historical column name for existing training scripts; EBI's third value is a median.
        writer.writerow(["gene_id", "chromosome", *[f"log2_mean_tpm_plus_1__{groups[g]}" for g in selected]])
        for row in reader:
            gene = row["GeneID"]
            if gene not in genes or genes[gene][1] != "protein_coding":
                continue
            values = []
            for group in selected:
                parts = row[group].split(",")
                if len(parts) != 5:
                    raise ValueError(f"Unexpected EBI summary for {gene}, {group}: {row[group]}")
                median = float(parts[2])
                if not math.isfinite(median) or median < 0:
                    raise ValueError(f"Invalid TPM for {gene}, {group}: {median}")
                values.append(f"{math.log2(median + 1):.8g}")
            writer.writerow([gene, genes[gene][0], *values])
            counts[genes[gene][0]] += 1
    return {"file": str(dest.relative_to(ROOT)), "genes": sum(counts.values()),
            "by_chromosome": dict(sorted(counts.items(), key=lambda x: int(x[0]))),
            "groups": {g: groups[g] for g in selected}}


def rice_aliases(path, known_genes):
    mapping = defaultdict(set)
    with gzip.open(path, "rt") as handle:
        next(handle)
        for line in handle:
            protein, alias, source = line.rstrip("\n").split("\t", 2)
            if alias in known_genes and source == "UniProt_GN_OrderedLocusNames":
                mapping[protein].add(alias)
    return {p: next(iter(g)) for p, g in mapping.items() if len(g) == 1}


def string_edges(path, protein_to_gene, genes, out_path, cutoff=700):
    edges = set()
    stats = Counter()
    with gzip.open(path, "rt") as handle:
        next(handle)
        for line in handle:
            a, b, score = line.split()
            stats["all_rows"] += 1
            if int(score) < cutoff:
                continue
            stats["above_cutoff_rows"] += 1
            a, b = protein_to_gene.get(a), protein_to_gene.get(b)
            if not a or not b or a not in genes or b not in genes or a == b:
                continue
            edges.add(tuple(sorted((a, b))))
    out_path.parent.mkdir(exist_ok=True)
    with out_path.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["gene_a", "gene_b"])
        writer.writerows(sorted(edges))
    nodes = set().union(*edges) if edges else set()
    stats.update(unique_edges=len(edges), graph_nodes=len(nodes),
                 target_nodes=sum(genes[n][1] == "protein_coding" for n in nodes),
                 other_annotated_nodes=sum(genes[n][1] != "protein_coding" for n in nodes),
                 mapped_proteins=len(protein_to_gene))
    return dict(stats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--species", choices=["rice", "zebrafish", "all"], default="all")
    args = parser.parse_args()
    configs = {
        "rice": (ROOT / "new_rice", "E-MTAB-2037", "gff3",
                 "ensembl_plants_63/Oryza_sativa.IRGSP-1.0.63.gff3.gz", 12, "39947"),
        "zebrafish": (ROOT / "new_zebrafish", "E-ERAD-475", "gtf",
                      "ensembl_116/Danio_rerio.GRCz11.116.gtf.gz", 25, "7955"),
    }
    for species, (base, accession, fmt, ann, n_chrom, taxon) in configs.items():
        if args.species not in ("all", species):
            continue
        genes, proteins = annotation(base / "raw" / ann, fmt, {str(i) for i in range(1, n_chrom + 1)})
        selected = ["g2", "g5"] if species == "rice" else None
        report = {"species": species, "annotation_genes": len(genes),
                  "labels": build_labels(base, accession, genes, selected)}
        if species == "rice":
            proteins = rice_aliases(base / f"raw/string_v12/{taxon}.protein.aliases.v12.0.txt.gz", genes)
        else:
            proteins = {f"{taxon}.{protein}": gene for protein, gene in proteins.items()}
        report["string_700"] = string_edges(
            base / f"raw/string_v12/{taxon}.protein.links.v12.0.txt.gz",
            proteins, genes, base / "prepared/string700_gene_edges.tsv")
        with (base / "prepared/prepare_report.json").open("w") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
