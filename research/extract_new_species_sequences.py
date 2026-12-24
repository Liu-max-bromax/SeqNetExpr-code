"""Extract strand-aware TSS/TTS 6 kb DNA for annotated nuclear genes."""

import argparse
import csv
import gzip
import re
from pathlib import Path

from pyfaidx import Fasta


ROOT = Path(__file__).resolve().parent
COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def attributes(value, fmt):
    if fmt == "gff3":
        return dict(part.split("=", 1) for part in value.split(";") if "=" in part)
    return dict(re.findall(r'(\w+) "([^"]+)"', value))


def genes(path, fmt, chromosomes):
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9 or fields[2] != "gene" or fields[0] not in chromosomes:
                continue
            gene = attributes(fields[8], fmt).get("gene_id")
            if gene:
                yield gene, fields[0], int(fields[3]), int(fields[4]), fields[6]


def region(genome, chrom, anchor, lo, hi, strand):
    length = len(genome[chrom])
    start, end = (anchor + lo, anchor + hi) if strand == "+" else (anchor - hi, anchor - lo)
    left_pad, right_pad = max(0, -start), max(0, end - length)
    sequence = "N" * left_pad + str(genome[chrom][max(0, start):min(length, end)]).upper() + "N" * right_pad
    if strand == "-":
        sequence = sequence.translate(COMPLEMENT)[::-1]
    if len(sequence) != hi - lo:
        raise ValueError(f"Wrong region length for {chrom}:{anchor}, got {len(sequence)}")
    return sequence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--species", choices=["rice", "zebrafish"], required=True)
    args = parser.parse_args()
    config = {
        "rice": ("new_rice", "ensembl_plants_63/Oryza_sativa.IRGSP-1.0.63.gff3.gz",
                 "ensembl_plants_63/Oryza_sativa.IRGSP-1.0.dna.toplevel.fa", "gff3", 12),
        "zebrafish": ("new_zebrafish", "ensembl_116/Danio_rerio.GRCz11.116.gtf.gz",
                      "ensembl_116/Danio_rerio.GRCz11.dna.primary_assembly.fa", "gtf", 25),
    }
    dirname, ann, fasta, fmt, n_chrom = config[args.species]
    base = ROOT / dirname
    genome = Fasta(str(base / "raw" / fasta), as_raw=True, sequence_always_upper=True)
    output = base / "prepared"
    output.mkdir(exist_ok=True)
    count = 0
    with gzip.open(output / "all_annotated_genes_6kb.fa.gz", "wt", compresslevel=4) as fasta_out, \
            (output / "all_annotated_genes_6kb_metadata.tsv").open("w", newline="") as meta_out:
        writer = csv.writer(meta_out, delimiter="\t")
        writer.writerow(["gene_id", "chromosome", "start_1based", "end_1based", "strand"])
        for gene, chrom, start, end, strand in genes(base / "raw" / ann, fmt,
                                                      {str(i) for i in range(1, n_chrom + 1)}):
            tss = start - 1 if strand == "+" else end
            tts = end if strand == "+" else start - 1
            sequence = (region(genome, chrom, tss, -2000, 1000, strand)
                        + region(genome, chrom, tts, -1000, 2000, strand))
            if len(sequence) != 6000:
                raise ValueError(f"Wrong sequence length: {gene}")
            fasta_out.write(f">{gene}\n{sequence}\n")
            writer.writerow([gene, chrom, start, end, strand])
            count += 1
    print(f"{args.species}: {count} genes, 6000 bp each")


if __name__ == "__main__":
    main()
