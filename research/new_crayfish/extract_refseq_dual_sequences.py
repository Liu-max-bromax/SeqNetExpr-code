#!/usr/bin/env python3
"""Extract assembly-matched 3 kb and 6 kb crayfish sequence caches.

The 3 kb output preserves the legacy ``crayfish_sequences.pt`` schema used by
DeepCRE, Basenji2 and DeepCBA.  The 6 kb output is a compressed sequence table
for subsequent Nucleotide Transformer embedding, avoiding a redundant 4+ GB
one-hot tensor.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pyfaidx import Fasta
from tqdm import tqdm


HERE = Path(__file__).resolve().parent
V2_DIR = HERE.parent / "cross_species_v2"
RAW_DIR = V2_DIR / "network_sources" / "raw" / "crayfish_refseq"

DEFAULT_FASTA_GZ = RAW_DIR / "GCF_040958095.1_FALCON_Pclarkii_2.0_genomic.fna.gz"
DEFAULT_FASTA = RAW_DIR / "GCF_040958095.1_FALCON_Pclarkii_2.0_genomic.fna"
DEFAULT_COORDINATES = V2_DIR / "reports" / "crayfish_refseq_audit" / "matched_task_gene_coordinates.tsv"
DEFAULT_MANIFEST = V2_DIR / "gene_manifests" / "crayfish.csv"
DEFAULT_OUTPUT = HERE / "refseq_sequence_cache"

# (TSS upstream, TSS downstream, TTS upstream, TTS downstream)
WINDOWS = {
    "3kb": (1000, 500, 500, 1000),
    "6kb": (2000, 1000, 1000, 2000),
}

COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def reverse_complement(sequence: str) -> str:
    return sequence.translate(COMPLEMENT)[::-1].upper()


def extract_interval(genome: Fasta, accession: str, start: int, end: int) -> tuple[str, int]:
    """Extract a zero-based half-open interval and pad contig-edge overflow."""
    contig_length = len(genome[accession])
    left_pad = max(0, -start)
    right_pad = max(0, end - contig_length)
    bounded_start = max(0, start)
    bounded_end = min(contig_length, end)
    sequence = "N" * left_pad + str(genome[accession][bounded_start:bounded_end]) + "N" * right_pad
    return sequence.upper(), left_pad + right_pad


def extract_oriented_windows(genome: Fasta, row: dict, windows: tuple[int, int, int, int]) -> tuple[str, int]:
    """Return TSS then TTS context in transcriptional orientation."""
    tss_up, tss_down, tts_up, tts_down = windows
    accession = row["refseq_accession"]
    start = int(row["start"])
    end = int(row["end"])
    strand = row["strand"]

    if strand == "+":
        # GFF is 1-based inclusive; these are zero-based boundary coordinates.
        tss_boundary = start - 1
        tts_boundary = end
        tss, tss_pad = extract_interval(genome, accession, tss_boundary - tss_up, tss_boundary + tss_down)
        tts, tts_pad = extract_interval(genome, accession, tts_boundary - tts_up, tts_boundary + tts_down)
    elif strand == "-":
        tss_boundary = end
        tts_boundary = start - 1
        tss_raw, tss_pad = extract_interval(genome, accession, tss_boundary - tss_down, tss_boundary + tss_up)
        tts_raw, tts_pad = extract_interval(genome, accession, tts_boundary - tts_down, tts_boundary + tts_up)
        tss = reverse_complement(tss_raw)
        tts = reverse_complement(tts_raw)
    else:
        raise ValueError(f"Unsupported strand {strand!r} for {row['gene_id']}")

    sequence = tss + tts
    expected = sum(windows)
    if len(sequence) != expected:
        raise RuntimeError(f"{row['gene_id']}: expected {expected} bp, got {len(sequence)}")
    return sequence, tss_pad + tts_pad


def one_hot_legacy(sequence: str) -> torch.Tensor:
    """Match the legacy A,T,G,C channel order and float32 dtype."""
    encoded = np.frombuffer(sequence.encode("ascii"), dtype=np.uint8)
    tensor = torch.zeros((4, len(sequence)), dtype=torch.float32)
    for channel, base in enumerate((ord("A"), ord("T"), ord("G"), ord("C"))):
        positions = np.flatnonzero(encoded == base)
        if positions.size:
            tensor[channel, torch.from_numpy(positions)] = 1.0
    return tensor


def load_ordered_records(manifest_path: Path, coordinates_path: Path) -> list[dict]:
    manifest = pd.read_csv(manifest_path, dtype=str)
    coordinates = pd.read_csv(coordinates_path, sep="\t", dtype=str)
    if "gene_id" not in manifest or "gene_id" not in coordinates:
        raise ValueError("Manifest and coordinates must both contain gene_id")
    if manifest["gene_id"].duplicated().any() or coordinates["gene_id"].duplicated().any():
        raise ValueError("Duplicate gene_id detected in manifest or coordinates")

    coordinate_map = coordinates.set_index("gene_id").to_dict("index")
    missing = [gene for gene in manifest["gene_id"] if gene not in coordinate_map]
    if missing:
        raise ValueError(f"{len(missing)} manifest genes lack audited RefSeq coordinates")

    records = []
    for gene_id in manifest["gene_id"]:
        record = {"gene_id": gene_id, **coordinate_map[gene_id]}
        records.append(record)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fasta", type=Path, default=DEFAULT_FASTA)
    parser.add_argument("--fasta_gz", type=Path, default=DEFAULT_FASTA_GZ)
    parser.add_argument("--coordinates", type=Path, default=DEFAULT_COORDINATES)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_3kb_dir = args.output_dir / "processed_sequence"
    output_3kb_dir.mkdir(parents=True, exist_ok=True)
    output_3kb = output_3kb_dir / "crayfish_sequences.pt"
    output_6kb = args.output_dir / "crayfish_sequences_6000.tsv.gz"
    metadata_path = args.output_dir / "extraction_metadata.json"

    if not args.fasta.exists():
        if not args.fasta_gz.exists():
            raise FileNotFoundError(f"Neither {args.fasta} nor {args.fasta_gz} exists")
        raise FileNotFoundError(
            f"Indexed extraction requires an uncompressed FASTA. Run:\n"
            f"  gzip -dk {args.fasta_gz}"
        )
    if (output_3kb.exists() or output_6kb.exists()) and not args.overwrite:
        raise FileExistsError("Output cache already exists; use --overwrite to replace it")

    records = load_ordered_records(args.manifest, args.coordinates)
    genome = Fasta(str(args.fasta), as_raw=True, sequence_always_upper=True, rebuild=False)

    sequences_3kb = []
    gene_info = []
    edge_padded_genes = set()
    high_n_genes = []

    with gzip.open(output_6kb, "wt", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["gene_id", "sequence"])
        for row in tqdm(records, desc="Extract RefSeq 3 kb + 6 kb"):
            seq_3kb, pad_3kb = extract_oriented_windows(genome, row, WINDOWS["3kb"])
            seq_6kb, pad_6kb = extract_oriented_windows(genome, row, WINDOWS["6kb"])
            if pad_3kb or pad_6kb:
                edge_padded_genes.add(row["gene_id"])
            if seq_6kb.count("N") > len(seq_6kb) // 2:
                high_n_genes.append(row["gene_id"])

            sequences_3kb.append(one_hot_legacy(seq_3kb))
            writer.writerow([row["gene_id"], seq_6kb])
            gene_info.append({
                "gene_id": row["gene_id"],
                "chromosome": f"chr{row['chromosome']}",
                "refseq_accession": row["refseq_accession"],
                "start": int(row["start"]),
                "end": int(row["end"]),
                "strand": row["strand"],
            })

    tensor_3kb = torch.stack(sequences_3kb)
    gene_ids = [row["gene_id"] for row in records]
    generated_at = datetime.now(timezone.utc).isoformat()
    torch.save({
        "sequences": tensor_3kb,
        "gene_info": gene_info,
        "target_genes": gene_ids,
        "species": "crayfish",
        "assembly": "GCF_040958095.1",
        "annotation": "NCBI RefSeq GCF_040958095.1-RS_2024_10",
        "promoter_upstream": WINDOWS["3kb"][0],
        "promoter_downstream": WINDOWS["3kb"][1],
        "terminator_upstream": WINDOWS["3kb"][2],
        "terminator_downstream": WINDOWS["3kb"][3],
        "total_length": 3000,
        "success_count": len(gene_ids),
        "failed_count": 0,
        "timestamp": generated_at,
    }, output_3kb)

    metadata = {
        "generated_at": generated_at,
        "assembly": "GCF_040958095.1",
        "annotation": "NCBI RefSeq GCF_040958095.1-RS_2024_10",
        "gene_count": len(gene_ids),
        "gene_order_source": str(args.manifest),
        "coordinate_source": str(args.coordinates),
        "fasta_source": str(args.fasta),
        "outputs": {
            "comparison_models_3kb": str(output_3kb),
            "hgnt_nt_input_6kb": str(output_6kb),
        },
        "windows": {
            "3kb": {"tss_upstream": 1000, "tss_downstream": 500, "tts_upstream": 500, "tts_downstream": 1000},
            "6kb": {"tss_upstream": 2000, "tss_downstream": 1000, "tts_upstream": 1000, "tts_downstream": 2000},
        },
        "strand_aware": True,
        "edge_padded_gene_count": len(edge_padded_genes),
        "high_n_gene_count": len(high_n_genes),
        "high_n_genes": high_n_genes,
        "three_kb_tensor_shape": list(tensor_3kb.shape),
        "three_kb_tensor_dtype": str(tensor_3kb.dtype),
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")

    print(f"3 kb cache: {output_3kb} {tuple(tensor_3kb.shape)} {tensor_3kb.dtype}")
    print(f"6 kb NT input: {output_6kb}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
