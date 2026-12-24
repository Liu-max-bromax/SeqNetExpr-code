"""Run the established frozen-window extractor on audited rice sequences."""

import argparse
import gzip
import sys
from pathlib import Path

import torch


HERE = Path(__file__).resolve().parent
ENCODER_DIR = HERE.parent / "encoder_baselines"
sys.path.insert(0, str(ENCODER_DIR))
import extract_window_embeddings as extractor  # noqa: E402


FASTA = HERE / "prepared/all_annotated_genes_6kb.fa.gz"
CACHE = HERE / "prepared/embeddings/rice_agro_embeddings.pt"


def fasta_records(path):
    with gzip.open(path, "rt") as handle:
        gene, sequence = None, []
        for line in handle:
            if line.startswith(">"):
                if gene is not None:
                    yield gene, "".join(sequence)
                gene, sequence = line[1:].strip().split()[0], []
            else:
                sequence.append(line.strip().upper())
        if gene is not None:
            yield gene, "".join(sequence)


def rice_sequences(species):
    if species != "rice":
        raise ValueError(species)
    source = dict(fasta_records(FASTA))
    reference = torch.load(CACHE, map_location="cpu", weights_only=False)
    genes = list(reference["gene_ids"])
    if len(genes) != len(set(genes)) or len(source) != len(genes):
        raise ValueError("FASTA and AgroNT cache have inconsistent gene IDs")
    if set(source) != set(genes):
        raise ValueError("FASTA gene set differs from AgroNT graph-node set")
    sequences = []
    for gene in genes:
        sequence = source[gene]
        if len(sequence) != 6000 or set(sequence) - set("ACGTRYSWKMBDHVN"):
            raise ValueError(f"Invalid 6kb rice sequence: {gene}")
        sequences.append("".join(base if base in "ACGTN" else "N" for base in sequence))
    return genes, sequences


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=extractor.PATHS)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--limit-genes", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", type=Path,
                        default=HERE / "prepared/backbone_windows")
    args = parser.parse_args()
    if args.batch_size < 1 or args.chunk_size < 1 or args.limit_genes < 0:
        parser.error("Invalid batch, chunk, or gene limit")
    extractor.source_paths = lambda species: [FASTA] if species == "rice" else []
    extractor.load_sequences = rice_sequences
    extractor.run(argparse.Namespace(
        species="rice", model=args.model, batch_size=args.batch_size,
        chunk_size=args.chunk_size, limit_genes=args.limit_genes,
        output_dir=args.output_dir, device=args.device))


if __name__ == "__main__":
    main()
