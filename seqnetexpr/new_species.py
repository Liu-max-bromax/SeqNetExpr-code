"""Check a new species or stage its 6 kb sequences. No encoder or model runs."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import re
import shutil

from research.build_new_species_splits import SEEDS, split_chromosomes
from .coordinates import GENES, gene_table, staging, write_sequences

EDGES = {"ppi.tsv": ["gene_a", "gene_b"], "tf.tsv": ["tf_gene", "target_gene"]}


def table(path, header=None):
    with path.open(encoding="utf-8-sig", newline="") as src:
        reader = csv.reader(src, delimiter="\t")
        columns = next(reader, [])
        if not columns or len(columns) != len(set(columns)) or (header and columns != header):
            raise ValueError(f"{path.name}: expected {header or 'unique column names'}")
        if not header:
            if columns[0] != "gene_id" or len(columns) < 2 or any(
                    not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", c) for c in columns[1:]):
                raise ValueError("labels.tsv: expected gene_id and named expression output columns")
            if "chromosome" in columns:
                raise ValueError("Put chromosome in genes.tsv only")
            yield columns
        for i, row in enumerate(reader, 2):
            if len(row) != len(columns) or any(not v or any(c.isspace() for c in v) for v in row):
                raise ValueError(f"{path.name}:{i}: wrong field count, missing value or whitespace")
            yield row


def check_inputs(folder):
    genes = gene_table(table(folder / "genes.tsv", GENES))
    records = table(folder / "labels.tsv")
    names = next(records)[1:]
    labels = {}
    for gene, *values in records:
        if gene not in genes or gene in labels:
            raise ValueError(f"Missing gene or duplicate label: {gene}")
        if any(not math.isfinite(float(v)) or float(v) < 0 for v in values):
            raise ValueError(f"Expected finite, nonnegative log-scale values for {gene}")
        labels[gene] = values
    edges = {}
    endpoints = set()
    for filename, header in EDGES.items():
        src = folder / filename
        if filename == "tf.tsv" and not src.exists():
            continue
        seen = set()
        for left, right in table(src, header):
            if left not in genes or right not in genes or left == right:
                raise ValueError(f"{filename}: unknown endpoint or self-edge {left}, {right}")
            pair = tuple(sorted((left, right))) if filename == "ppi.tsv" else (left, right)
            if pair in seen:
                raise ValueError(f"{filename}: repeated edge {pair}")
            seen.add(pair)
            endpoints.update(pair)
        if not seen:
            raise ValueError(f"{filename}: empty network")
        edges[filename] = len(seen)
    chromosomes = {genes[g][0] for g in labels}
    if len(chromosomes) < 3:
        raise ValueError("At least three target chromosomes are needed for three disjoint sets")
    # Preserve the archive's numeric order. Other labels get deterministic lexical ranks.
    ordered = sorted(chromosomes, key=lambda c: (0, int(c), c) if c.isdecimal() else (1, 0, c))
    rank = {c: str(i) for i, c in enumerate(ordered, 1)}
    partitions = {}
    for seed in SEEDS:
        split = split_chromosomes(list(rank.values()), seed)
        assignments = {ordered[int(i) - 1]: key for key, group in split.items() for i in group}
        parts = Counter(assignments[genes[g][0]] for g in labels)
        if min(parts[k] for k in ("train", "val", "test")) < 2:
            raise ValueError(f"Seed {seed}: fewer than two targets in a partition")
        partitions[seed] = assignments
    report = dict(nodes=len(genes), targets=len(labels), outputs=names, edge_counts=edges,
                  unlabeled_nodes=len(genes) - len(labels), isolated_targets=len(labels.keys() - endpoints),
                  chromosome_order=ordered, assignments=partitions)
    return genes, names, labels, report


def write_tsv(path, header, rows):
    with path.open("x", encoding="utf8", newline="") as dest:
        writer = csv.writer(dest, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def prepare(folder, fasta, output):
    genes, names, labels, report = check_inputs(folder)
    with staging(output) as staged:
        report.update(write_sequences(genes, fasta, staged))
        write_tsv(staged / "candidate_labels.tsv",
                  ["gene_id", "chromosome", *("log2_tpm_plus_1__" + n for n in names)],
                  ((g, genes[g][0], *labels[g]) for g in genes if g in labels))
        for seed, assignment in report["assignments"].items():
            write_tsv(staged / f"target_split_seed_{seed}.tsv", ["gene_id", "chromosome", "split"],
                      ((g, genes[g][0], assignment[genes[g][0]]) for g in genes if g in labels))
        for filename in report["edge_counts"]:
            shutil.copyfile(folder / filename, staged / filename)
        (staged / "input_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Directory of normalized TSV files")
    parser.add_argument("--genome", type=Path, help="Genomic FASTA, plain or gzipped")
    parser.add_argument("--out", type=Path, help="New prepared directory")
    args = parser.parse_args(argv)
    if (args.genome is None) != (args.out is None):
        parser.error("Supply --genome and --out together, or omit both to check only the tables")
    if args.out is None:
        report = check_inputs(args.input)[-1]
    else:
        report = prepare(args.input, args.genome, args.out)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
