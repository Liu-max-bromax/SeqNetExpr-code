#!/usr/bin/env python3
"""Extract canonical, strand-aware 6 kb sequence inputs for human and mouse."""

import gzip
import json
import re
from datetime import datetime, timezone

import pandas as pd
from pyfaidx import Fasta

from v2_config import GTF_PATHS, HUMAN_MOUSE_DIR, SPLIT_DIR, V2_DIR


GENOMES = {
    "human": HUMAN_MOUSE_DIR / "GRCh38.primary_assembly.genome.fa",
    "mouse": HUMAN_MOUSE_DIR / "GRCm39.primary_assembly.genome.fa",
}
OUTPUT_DIR = V2_DIR / "sequences"


def parse_genes(path, targets):
    result = {}
    with path.open() as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9 or fields[2] != "gene":
                continue
            match = re.search(r'gene_id "([^\"]+)"', fields[8])
            if not match:
                continue
            gene = match.group(1).split(".")[0]
            if gene in targets:
                result[gene] = {
                    "chromosome": fields[0],
                    "start": int(fields[3]),
                    "end": int(fields[4]),
                    "strand": fields[6],
                    "annotation_gene_id": match.group(1),
                }
    return result


def reverse_complement(sequence):
    return sequence.translate(str.maketrans("ACGTNacgtn", "TGCANtgcan"))[::-1]


def fetch(genome, chromosome, start, end):
    chromosome_length = len(genome[chromosome])
    left_pad = max(0, -start)
    right_pad = max(0, end - chromosome_length)
    clipped_start = max(0, start)
    clipped_end = min(chromosome_length, end)
    sequence = "N" * left_pad + str(genome[chromosome][clipped_start:clipped_end]).upper() + "N" * right_pad
    expected = end - start
    if len(sequence) != expected:
        raise ValueError(f"{chromosome}:{start}-{end}: expected {expected}, got {len(sequence)}")
    return sequence


def extract_sequence(genome, info):
    tss0 = info["start"] - 1 if info["strand"] == "+" else info["end"]
    tts0 = info["end"] if info["strand"] == "+" else info["start"] - 1
    if info["strand"] == "+":
        tss = fetch(genome, info["chromosome"], tss0 - 2000, tss0 + 1000)
        tts = fetch(genome, info["chromosome"], tts0 - 1000, tts0 + 2000)
    else:
        tss = reverse_complement(fetch(genome, info["chromosome"], tss0 - 1000, tss0 + 2000))
        tts = reverse_complement(fetch(genome, info["chromosome"], tts0 - 2000, tts0 + 1000))
    sequence = tss + tts
    if len(sequence) != 6000:
        raise ValueError(f"Unexpected sequence length {len(sequence)}")
    return sequence


def build_species(species):
    split = pd.read_csv(SPLIT_DIR / f"{species}.csv", dtype={"gene_id": str})
    genes = split["gene_id"].tolist()
    annotation = parse_genes(GTF_PATHS[species], set(genes))
    if len(annotation) != len(genes):
        missing = set(genes) - set(annotation)
        raise ValueError(f"{species}: annotation missing {len(missing)} canonical genes")
    genome = Fasta(str(GENOMES[species]), as_raw=False, sequence_always_upper=True)
    output = OUTPUT_DIR / f"{species}_canonical_6kb.tsv.gz"
    strand_counts = {"+": 0, "-": 0}
    with gzip.open(output, "wt") as handle:
        handle.write("gene_id\tchromosome\tstart\tend\tstrand\tsequence\n")
        for gene in genes:
            info = annotation[gene]
            sequence = extract_sequence(genome, info)
            strand_counts[info["strand"]] += 1
            handle.write(
                f"{gene}\t{info['chromosome']}\t{info['start']}\t{info['end']}\t{info['strand']}\t{sequence}\n"
            )
    metadata = {
        "species": species,
        "n_genes": len(genes),
        "sequence_length": 6000,
        "regions": {
            "tss": {"upstream_bp": 2000, "downstream_bp": 1000},
            "tts": {"upstream_bp": 1000, "downstream_bp": 2000},
        },
        "negative_strand_reverse_complemented": True,
        "coordinate_convention": "GTF 1-based inclusive converted to Python 0-based half-open",
        "canonical_gene_id": "Ensembl stable gene ID without annotation version",
        "strand_counts": strand_counts,
        "source_gtf": str(GTF_PATHS[species]),
        "source_genome": str(GENOMES[species]),
        "output": str(output),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (OUTPUT_DIR / f"{species}_canonical_6kb.metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summaries = [build_species(species) for species in ("human", "mouse")]
    (OUTPUT_DIR / "human_mouse_sequence_summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    for summary in summaries:
        print(summary["species"], summary["n_genes"], summary["strand_counts"], summary["output"])


if __name__ == "__main__":
    main()
