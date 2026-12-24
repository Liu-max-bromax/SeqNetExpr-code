"""Derive 1.5 kb TSS + 1.5 kb TTS views from the canonical 6 kb cache."""

import argparse
import gzip
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--species", choices=["rice", "zebrafish"], required=True)
    args = parser.parse_args()
    base = ROOT / f"new_{args.species}" / "prepared"
    source = base / "all_annotated_genes_6kb.fa.gz"
    dest = base / "all_annotated_genes_3kb_standard.fa.gz"
    count = 0
    with gzip.open(source, "rt") as input_handle, gzip.open(dest, "wt", compresslevel=4) as output_handle:
        while header := input_handle.readline():
            sequence = input_handle.readline().strip()
            if not header.startswith(">") or len(sequence) != 6000:
                raise ValueError(f"Malformed sequence at record {count + 1}")
            output_handle.write(header)
            output_handle.write(sequence[1000:2500] + sequence[3500:5000] + "\n")
            count += 1
    print(f"{args.species}: {count} genes, 3000 bp each")


if __name__ == "__main__":
    main()
