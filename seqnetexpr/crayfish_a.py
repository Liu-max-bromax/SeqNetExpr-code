"""Prepare cohort A labels from restricted inputs, without running a model."""

import argparse
import csv
import gzip
from collections import Counter
from pathlib import Path

import numpy as np


N_SAMPLES = 400
N_TARGETS = 36_167


def sample_ids(vcf):
    """Read only the VCF header. Never infer membership from column order."""
    with vcf.open("rb") as fh:
        compressed = fh.read(2) == b"\x1f\x8b"
    opener = gzip.open if compressed else open
    with opener(vcf, "rt", encoding="utf-8-sig") as fh:
        for line in fh:
            if line.startswith("##"):
                continue
            fields = line.rstrip("\r\n").split("\t")
            if fields[:9] != "#CHROM POS ID REF ALT QUAL FILTER INFO FORMAT".split():
                raise ValueError("Expected the VCF sample header")
            ids = fields[9:]
            if (len(ids) != N_SAMPLES or len(set(ids)) != N_SAMPLES
                    or any(not s or s != s.strip() for s in ids)):
                raise ValueError("Expected exactly 400 distinct cohort A sample IDs")
            return ids
    raise ValueError("Missing VCF sample header")


def gene_key(name):
    # Preserve the study's transcript/version normalization and pooling order.
    return name.replace("gene-", "").replace("rna-", "").split(".")[0].strip()


def target_genes(coordinates):
    with coordinates.open(encoding="utf-8-sig", newline="") as fh:
        rows = csv.DictReader(fh, delimiter="\t")
        targets = [(r["gene_id"], r["chromosome"]) for r in rows
                   if r["biotype"] == "protein_coding"]
    if (len(targets) != N_TARGETS or len({g for g, _ in targets}) != N_TARGETS
            or any(not gene_key(g) or not c.isdecimal() for g, c in targets)
            or len({c for _, c in targets}) != 94):
        raise ValueError("Unexpected crayfish A protein-coding target manifest")
    return targets


def expression_labels(matrix, vcf, targets):
    ids = sample_ids(vcf)
    wanted = {gene_key(g) for g, _ in targets}
    sums, counts = {}, Counter()
    with matrix.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh, delimiter="\t")
        header = next(reader, [])
        if not header or header[0] != "Gene ID":
            raise ValueError("Expected a tab-delimited annotated TPM matrix")
        names = Counter(header[4:])
        if any(names[s] != 1 for s in ids):
            raise ValueError("Every VCF sample must occur exactly once in the TPM matrix")
        index = {s: i for i, s in enumerate(header[4:], start=4)}
        columns = [index[s] for s in ids]
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"Malformed expression row {reader.line_num}")
            key = gene_key(row[0])
            if key not in wanted:
                continue
            try:
                tpm = np.asarray([row[i] for i in columns], dtype=np.float64)
            except ValueError:
                raise ValueError(f"Invalid TPM at row {reader.line_num}") from None
            if not np.isfinite(tpm).all() or (tpm < 0).any():
                raise ValueError(f"Invalid TPM at row {reader.line_num}")
            if key in sums:
                sums[key] += tpm
            else:
                sums[key] = tpm
            counts[key] += 1
    if sums.keys() != wanted:
        raise ValueError("Missing expression for one or more target genes")
    labels = {key: float(np.log2(1.0 + value / counts[key]).mean())
              for key, value in sums.items()}
    return [(g, c, labels[gene_key(g)]) for g, c in targets]


def prepare(matrix, vcf, coordinates, output):
    if output.suffix.lower() not in {".tsv", ".csv"}:
        raise ValueError("Use a new .tsv or .csv file")
    targets = target_genes(coordinates)
    records = expression_labels(matrix, vcf, targets)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as fh:
        if output.suffix.lower() == ".csv":
            # Existing research loaders read a two-column CSV.
            writer = csv.writer(fh, lineterminator="\n")
            writer.writerow(["gene_id", "label"])
            writer.writerows((g, y) for g, _, y in records)
        else:
            writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
            writer.writerow(["gene_id", "chromosome", "log2_mean_tpm_plus_1"])
            writer.writerows(records)
    print(f"crayfish_a: {N_SAMPLES} matched individuals, {len(records)} labels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("matrix", "vcf", "coordinates", "output"):
        parser.add_argument("--" + field, required=True, type=Path)
    prepare(**vars(parser.parse_args()))
