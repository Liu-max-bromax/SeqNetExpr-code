#!/usr/bin/env python3
"""Resume-safe NT-2.5B embedding extraction for canonical human 6 kb sequences."""

import argparse
import gzip
import json
import math
import time
from pathlib import Path

import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from v2_config import V2_DIR


SEQUENCE_PATH = V2_DIR / "sequences/human_canonical_6kb.tsv.gz"
MODEL_PATH = V2_DIR.parent / "pretrain_model/Nucleotide-Transformer"
FEATURE_DIR = V2_DIR / "features"
CHUNK_DIR = FEATURE_DIR / "human_nt_chunks"
OUTPUT_PATH = FEATURE_DIR / "human_nt_embeddings_v2.pt"


def iter_sequence_chunks(path, chunk_size):
    with gzip.open(path, "rt") as handle:
        header = next(handle).rstrip("\n").split("\t")
        gene_column = header.index("gene_id")
        sequence_column = header.index("sequence")
        genes, sequences = [], []
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            genes.append(fields[gene_column])
            sequences.append(fields[sequence_column])
            if len(genes) == chunk_size:
                yield genes, sequences
                genes, sequences = [], []
        if genes:
            yield genes, sequences


def load_model(device):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=False)
    model = AutoModelForMaskedLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        trust_remote_code=False,
    ).to(device).eval()
    return tokenizer, model


def embed_sequences(tokenizer, model, sequences, batch_size, max_length, device):
    outputs_cpu = []
    with torch.inference_mode():
        for start in range(0, len(sequences), batch_size):
            batch = sequences[start : start + batch_size]
            tokens = tokenizer(
                batch,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=max_length,
            ).to(device)
            result = model(
                tokens["input_ids"],
                attention_mask=tokens["attention_mask"],
                encoder_attention_mask=tokens["attention_mask"],
                output_hidden_states=True,
            )
            hidden = result.hidden_states[-1]
            mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            outputs_cpu.append(pooled.float().cpu())
            del result, hidden, mask, pooled, tokens
    return torch.cat(outputs_cpu, dim=0)


def merge_chunks(expected_chunks, expected_genes):
    matrices, gene_ids = [], []
    for chunk_index in range(expected_chunks):
        path = CHUNK_DIR / f"chunk_{chunk_index:04d}.pt"
        if not path.exists():
            return False
        data = torch.load(path, map_location="cpu", weights_only=False)
        matrices.append(data["x"])
        gene_ids.extend(data["gene_ids"])
    matrix = torch.cat(matrices, dim=0)
    if len(gene_ids) != expected_genes or matrix.shape[0] != expected_genes:
        raise ValueError("Chunk merge count mismatch")
    torch.save(
        {
            "x": matrix,
            "gene_ids": gene_ids,
            "species": "human",
            "model": "Nucleotide-Transformer-2.5b",
            "sequence_source": str(SEQUENCE_PATH),
            "pooling": "attention-mask mean of final hidden layer",
            "max_length": 1000,
            "canonical_gene_id": "Ensembl stable gene ID without version",
        },
        OUTPUT_PATH,
    )
    print(f"Merged final cache: {matrix.shape} -> {OUTPUT_PATH}", flush=True)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--chunk_size", type=int, default=256)
    parser.add_argument("--max_length", type=int, default=1000)
    parser.add_argument("--expected_genes", type=int, default=71057)
    parser.add_argument("--max_new_chunks", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--overwrite_chunks", action="store_true")
    args = parser.parse_args()

    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    expected_chunks = math.ceil(args.expected_genes / args.chunk_size)
    if OUTPUT_PATH.exists() and not args.overwrite_chunks:
        print(f"Final cache already exists: {OUTPUT_PATH}")
        return

    tokenizer = model = None
    new_chunks = new_genes = 0
    inference_seconds = 0.0
    total_started = time.perf_counter()
    for chunk_index, (gene_ids, sequences) in enumerate(
        iter_sequence_chunks(SEQUENCE_PATH, args.chunk_size)
    ):
        chunk_path = CHUNK_DIR / f"chunk_{chunk_index:04d}.pt"
        if chunk_path.exists() and not args.overwrite_chunks:
            existing = torch.load(chunk_path, map_location="cpu", weights_only=False)
            if list(existing["gene_ids"]) != gene_ids:
                raise ValueError(f"{chunk_path}: gene order mismatch")
            print(f"Skip completed {chunk_path.name}", flush=True)
            continue
        if args.max_new_chunks is not None and new_chunks >= args.max_new_chunks:
            break
        if model is None:
            print(f"Loading NT-2.5B from {MODEL_PATH}", flush=True)
            tokenizer, model = load_model(torch.device(args.device))
        if args.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        started = time.perf_counter()
        matrix = embed_sequences(
            tokenizer, model, sequences, args.batch_size, args.max_length, torch.device(args.device)
        )
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        torch.save({"x": matrix, "gene_ids": gene_ids}, chunk_path)
        new_chunks += 1
        new_genes += len(gene_ids)
        inference_seconds += elapsed
        peak_gib = torch.cuda.max_memory_allocated() / 1024**3 if args.device.startswith("cuda") else 0.0
        rate = len(gene_ids) / elapsed
        remaining = args.expected_genes - (chunk_index + 1) * args.chunk_size
        print(
            f"Saved {chunk_path.name}: {len(gene_ids)} genes, {elapsed:.1f}s, "
            f"{rate:.2f} genes/s, peak={peak_gib:.2f} GiB, "
            f"estimated remaining={max(0, remaining) / rate / 3600:.2f}h",
            flush=True,
        )

    completed_chunks = sum((CHUNK_DIR / f"chunk_{i:04d}.pt").exists() for i in range(expected_chunks))
    summary = {
        "new_chunks": new_chunks,
        "new_genes": new_genes,
        "inference_seconds": inference_seconds,
        "genes_per_second": new_genes / inference_seconds if inference_seconds else None,
        "completed_chunks": completed_chunks,
        "expected_chunks": expected_chunks,
        "wall_seconds": time.perf_counter() - total_started,
        "batch_size": args.batch_size,
        "chunk_size": args.chunk_size,
    }
    (FEATURE_DIR / "human_nt_extraction_progress.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    if completed_chunks == expected_chunks:
        merge_chunks(expected_chunks, args.expected_genes)


if __name__ == "__main__":
    main()
