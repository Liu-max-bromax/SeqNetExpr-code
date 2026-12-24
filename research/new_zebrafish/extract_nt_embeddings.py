"""Extract frozen NT-2.5B mean-pooled embeddings for all annotated fish genes."""

import argparse
import gzip
import os
from pathlib import Path

import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer


HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent / "pretrain_model/Nucleotide-Transformer"
FASTA = HERE / "prepared/all_annotated_genes_6kb.fa.gz"
OUT = HERE / "prepared/embeddings/fish_nt_embeddings.pt"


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.batch_size <= 0 or args.chunk_size <= 0 or args.chunk_size % args.batch_size:
        raise ValueError("chunk-size must be a positive multiple of batch-size")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    chunk_dir = OUT.parent / "chunks"
    chunk_dir.mkdir(exist_ok=True)
    records = list(fasta_records(FASTA))
    if args.limit:
        records = records[:args.limit]
    genes = [gene for gene, _ in records]
    if len(genes) != len(set(genes)) or any(len(seq) != 6000 for _, seq in records):
        raise ValueError("Duplicate gene ID or non-6kb sequence")
    if OUT.exists() and not args.limit:
        cache = torch.load(OUT, map_location="cpu", weights_only=False)
        if cache["gene_ids"] == genes and cache["x"].shape == (len(genes), 2560):
            print(f"Already complete: {OUT}", flush=True)
            return
        raise ValueError("Existing output does not match FASTA")
    chunks = [(start, min(start + args.chunk_size, len(records)))
              for start in range(0, len(records), args.chunk_size)]
    pending = []
    for start, end in chunks:
        path = chunk_dir / f"{start:06d}_{end:06d}.pt"
        if path.exists():
            saved = torch.load(path, map_location="cpu", weights_only=False)
            if saved["gene_ids"] != genes[start:end] or saved["x"].shape != (end-start, 2560):
                raise ValueError(f"Stale or corrupt chunk: {path}")
        else:
            pending.append((start, end, path))
    if pending:
        if not torch.cuda.is_available():
            raise RuntimeError("GPU is required for NT-2.5B extraction")
        print(f"Loading NT-2.5B; pending chunks={len(pending)}/{len(chunks)}", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=False)
        model = AutoModelForMaskedLM.from_pretrained(
            MODEL_DIR, torch_dtype=torch.float16, low_cpu_mem_usage=True,
            trust_remote_code=False).cuda().eval()
        for start, end, path in pending:
            parts = []
            with torch.no_grad():
                for pos in range(start, end, args.batch_size):
                    batch = [seq for _, seq in records[pos:min(pos+args.batch_size, end)]]
                    inputs = tokenizer(batch, return_tensors="pt", padding="max_length",
                                       truncation=True, max_length=1000).to("cuda")
                    hidden = model(inputs["input_ids"],
                                   attention_mask=inputs["attention_mask"],
                                   encoder_attention_mask=inputs["attention_mask"],
                                   output_hidden_states=True).hidden_states[-1]
                    mask = inputs["attention_mask"].unsqueeze(-1)
                    pooled = (hidden.float() * mask).sum(1) / mask.sum(1).clamp_min(1)
                    parts.append(pooled.half().cpu())
            payload = {"gene_ids": genes[start:end], "x": torch.cat(parts)}
            temp = path.with_suffix(".tmp")
            torch.save(payload, temp)
            os.replace(temp, path)
            print(f"{end}/{len(genes)} peak_vram={torch.cuda.max_memory_allocated()/2**30:.2f} GiB", flush=True)
    all_x = [torch.load(chunk_dir / f"{start:06d}_{end:06d}.pt",
                        map_location="cpu", weights_only=False)["x"] for start, end in chunks]
    cache = {"gene_ids": genes, "x": torch.cat(all_x), "species": "zebrafish",
             "model": "Nucleotide-Transformer-2.5b",
             "pooling": "masked mean of last hidden layer; includes CLS (matches prior human/mouse)",
             "max_tokens": 1000, "input_bp": 6000}
    if not args.limit:
        temp = OUT.with_suffix(".tmp")
        torch.save(cache, temp)
        os.replace(temp, OUT)
        print(f"Complete: {OUT}, shape={tuple(cache['x'].shape)}", flush=True)
    else:
        print(f"Smoke test complete: {len(genes)} genes", flush=True)


if __name__ == "__main__":
    main()
