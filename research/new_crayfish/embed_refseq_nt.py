#!/usr/bin/env python3
"""Encode the audited RefSeq 6 kb crayfish cache for HGNT."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForMaskedLM, AutoTokenizer


HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE / "refseq_sequence_cache" / "crayfish_sequences_6000.tsv.gz"
DEFAULT_MODEL = HERE.parent / "pretrain_model" / "Nucleotide-Transformer"
DEFAULT_OUTPUT = HERE / "refseq_sequence_cache" / "crayfish_embeddings"


def load_sequences(path: Path) -> tuple[list[str], list[str]]:
    opener = gzip.open if path.suffix == ".gz" else open
    gene_ids, sequences = [], []
    with opener(path, "rt", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not reader.fieldnames or not {"gene_id", "sequence"}.issubset(reader.fieldnames):
            raise ValueError("Input must contain gene_id and sequence columns")
        for row in reader:
            sequence = row["sequence"].upper()
            if len(sequence) != 6000:
                raise ValueError(f"{row['gene_id']}: expected 6000 bp, got {len(sequence)}")
            gene_ids.append(row["gene_id"])
            sequences.append(sequence)
    if len(gene_ids) != len(set(gene_ids)):
        raise ValueError("Duplicate gene IDs in sequence cache")
    return gene_ids, sequences


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence_cache", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_tokens", type=int, default=1000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.batch_size < 1:
        raise ValueError("batch_size must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "crayfish_embeddings.pt"
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"{output_path} exists; use --overwrite to replace it")

    gene_ids, sequences = load_sequences(args.sequence_cache)
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    dtype = torch.float32 if device == "cpu" else torch.float16
    print(f"Sequences: {len(gene_ids)} x 6000 bp")
    print(f"Device: {device}; batch size: {args.batch_size}")

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), trust_remote_code=False)
    model = AutoModelForMaskedLM.from_pretrained(
        str(args.model_path),
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=False,
    ).to(device).eval()

    embedding_batches = []
    with torch.inference_mode():
        for offset in tqdm(range(0, len(sequences), args.batch_size), desc="NT embedding"):
            batch = sequences[offset:offset + args.batch_size]
            inputs = tokenizer(
                batch,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=args.max_tokens,
            ).to(device)
            outputs = model(
                inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                encoder_attention_mask=inputs["attention_mask"],
                output_hidden_states=True,
            )
            hidden = outputs.hidden_states[-1]
            mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            embedding_batches.append(pooled.float().cpu())

    embeddings = torch.cat(embedding_batches, dim=0)
    generated_at = datetime.now(timezone.utc).isoformat()
    torch.save({
        "x": embeddings,
        "gene_ids": gene_ids,
        "gene_info": [{"gene_id": gene_id} for gene_id in gene_ids],
        "species": "crayfish",
        "assembly": "GCF_040958095.1",
        "annotation": "NCBI RefSeq GCF_040958095.1-RS_2024_10",
        "model": str(args.model_path),
        "embedding_dim": embeddings.shape[1],
        "num_sequences": len(gene_ids),
        "seq_length": 6000,
        "max_tokens": args.max_tokens,
        "upstream_tss": 2000,
        "downstream_tss": 1000,
        "upstream_tts": 1000,
        "downstream_tts": 2000,
        "sequence_cache": str(args.sequence_cache),
        "timestamp": generated_at,
    }, output_path)
    (args.output_dir / "embedding_metadata.json").write_text(json.dumps({
        "output": str(output_path),
        "shape": list(embeddings.shape),
        "dtype": str(embeddings.dtype),
        "device_used": device,
        "batch_size": args.batch_size,
        "generated_at": generated_at,
    }, indent=2) + "\n")
    print(f"Saved: {output_path} {tuple(embeddings.shape)}")


if __name__ == "__main__":
    main()
