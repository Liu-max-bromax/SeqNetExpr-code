#!/usr/bin/env python3
"""Encode RefSeq 6 kb sequences through the NT backbone only."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForMaskedLM, AutoTokenizer

from embed_refseq_nt_encoder import HERE, read_cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence_cache", type=Path, default=HERE / "refseq_sequence_cache/crayfish_sequences_6000.tsv.gz")
    parser.add_argument("--model_path", type=Path, default=HERE.parent / "pretrain_model/Nucleotide-Transformer")
    parser.add_argument("--output_dir", type=Path, default=HERE / "refseq_sequence_cache/crayfish_embeddings")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_tokens", type=int, default=1000)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "crayfish_embeddings.pt"
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"{output} exists; use --overwrite")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for practical NT extraction")

    genes, sequences = read_cache(args.sequence_cache)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), trust_remote_code=False)
    checkpoint_model = AutoModelForMaskedLM.from_pretrained(
        str(args.model_path), torch_dtype=torch.float16,
        low_cpu_mem_usage=True, trust_remote_code=False,
    ).cuda().eval()
    encoder = checkpoint_model.base_model

    batches = []
    with torch.inference_mode():
        for offset in tqdm(range(0, len(sequences), args.batch_size), desc="NT backbone embedding"):
            inputs = tokenizer(
                sequences[offset:offset + args.batch_size], return_tensors="pt",
                padding="max_length", truncation=True, max_length=args.max_tokens,
            ).to("cuda")
            hidden = encoder(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
            ).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            batches.append(((hidden * mask).sum(1) / mask.sum(1).clamp_min(1)).float().cpu())

    embeddings = torch.cat(batches)
    timestamp = datetime.now(timezone.utc).isoformat()
    torch.save({
        "x": embeddings, "gene_ids": genes,
        "gene_info": [{"gene_id": gene} for gene in genes],
        "species": "crayfish", "assembly": "GCF_040958095.1",
        "annotation": "NCBI RefSeq GCF_040958095.1-RS_2024_10",
        "model": str(args.model_path), "encoder_class": type(encoder).__name__,
        "embedding_dim": embeddings.shape[1], "num_sequences": len(genes),
        "seq_length": 6000, "max_tokens": args.max_tokens,
        "upstream_tss": 2000, "downstream_tss": 1000,
        "upstream_tts": 1000, "downstream_tts": 2000,
        "sequence_cache": str(args.sequence_cache), "timestamp": timestamp,
    }, output)
    (args.output_dir / "embedding_metadata.json").write_text(json.dumps({
        "output": str(output), "shape": list(embeddings.shape),
        "dtype": str(embeddings.dtype), "batch_size": args.batch_size,
        "encoder_class": type(encoder).__name__, "generated_at": timestamp,
    }, indent=2) + "\n")
    print(f"Saved: {output} {tuple(embeddings.shape)}")


if __name__ == "__main__":
    main()
