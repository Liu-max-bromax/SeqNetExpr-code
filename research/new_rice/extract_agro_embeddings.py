"""Extract frozen AgroNT mean-pooled features for every rice graph node."""

import argparse
import csv
import gzip
import json
import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer


HERE = Path(__file__).resolve().parent
MODEL = HERE.parent / "pretrain_model/agro-nucleotide-transformer-1b"
MAX_TOKENS = 1024
STRATEGY = "official_6mer_balanced_head_tail_v1"


def read_metadata():
    path = HERE / "prepared/all_annotated_genes_6kb_metadata.tsv"
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def sequence_batches(path, batch_size, skip=0, limit=None):
    with gzip.open(path, "rt") as handle:
        index = 0
        batch = []
        while header := handle.readline():
            sequence = handle.readline().strip()
            if not header.startswith(">") or len(sequence) != 6000:
                raise ValueError(f"Malformed sequence at row {index}")
            if limit is not None and index >= limit:
                break
            if index >= skip:
                batch.append((header[1:].strip(), sequence))
                if len(batch) == batch_size:
                    yield batch
                    batch = []
            index += 1
        if batch:
            yield batch


def tokenize(tokenizer, sequences, device):
    encoded = tokenizer(sequences, add_special_tokens=True, padding=False,
                        truncation=False, verbose=False)["input_ids"]
    ids, masks = [], []
    truncated = 0
    for row in encoded:
        if len(row) > MAX_TOKENS:
            row = row[:MAX_TOKENS // 2] + row[-(MAX_TOKENS - MAX_TOKENS // 2):]
            truncated += 1
        padding = MAX_TOKENS - len(row)
        ids.append(row + [tokenizer.pad_token_id] * padding)
        masks.append([1] * len(row) + [0] * padding)
    return (torch.tensor(ids, dtype=torch.long, device=device),
            torch.tensor(masks, dtype=torch.long, device=device), truncated)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    args = parser.parse_args()
    if args.batch_size <= 0 or args.checkpoint_every <= 0:
        raise ValueError("batch-size and checkpoint-every must be positive")
    metadata = read_metadata()
    count = min(len(metadata), args.limit) if args.limit else len(metadata)
    genes = [row["gene_id"] for row in metadata[:count]]
    suffix = f"_smoke{count}" if args.limit else ""
    out = HERE / "prepared/embeddings"
    out.mkdir(exist_ok=True)
    feature_path = out / f"rice_agro_embeddings{suffix}.npy"
    final_path = out / f"rice_agro_embeddings{suffix}.pt"
    progress_path = out / f"rice_agro_embeddings{suffix}.progress.json"
    if final_path.exists():
        print(f"Already complete: {final_path}", flush=True)
        return
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=False)
    model = AutoModelForMaskedLM.from_pretrained(
        MODEL, torch_dtype=torch.float16, low_cpu_mem_usage=True,
        trust_remote_code=False).to("cuda").eval()
    dimension = model.config.hidden_size
    position_limit = model.config.max_position_embeddings - model.config.pad_token_id - 1
    if feature_path.exists() and progress_path.exists():
        progress = json.loads(progress_path.read_text())
        if progress["count"] != count or progress["dimension"] != dimension or progress["strategy"] != STRATEGY:
            raise ValueError("Existing partial features do not match this run")
        next_index = progress["next_index"]
        truncated = progress["truncated"]
        features = np.lib.format.open_memmap(feature_path, mode="r+")
    else:
        next_index, truncated = 0, 0
        features = np.lib.format.open_memmap(feature_path, mode="w+", dtype="float32",
                                             shape=(count, dimension))
    print(f"AgroNT {count} genes x {dimension}, batch={args.batch_size}, resume={next_index}", flush=True)
    source = HERE / "prepared/all_annotated_genes_6kb.fa.gz"
    with torch.inference_mode():
        for batch in sequence_batches(source, args.batch_size, next_index, count):
            ids = [gene for gene, _ in batch]
            if ids != genes[next_index:next_index + len(batch)]:
                raise ValueError(f"Gene order mismatch at {next_index}")
            input_ids, attention_mask, n_truncated = tokenize(
                tokenizer, [sequence for _, sequence in batch], "cuda")
            if int(input_ids.max()) >= model.config.vocab_size:
                raise ValueError("Token ID exceeds model vocabulary")
            if int(attention_mask.sum(dim=1).max()) > position_limit:
                raise ValueError("Token count exceeds model position limit")
            hidden = model.base_model(input_ids=input_ids,
                                      attention_mask=attention_mask).last_hidden_state
            mask = attention_mask.bool()
            for special_id in tokenizer.all_special_ids:
                mask &= input_ids.ne(special_id)
            pooled = ((hidden * mask.unsqueeze(-1)).sum(dim=1)
                      / mask.sum(dim=1).clamp_min(1).unsqueeze(-1))
            features[next_index:next_index + len(batch)] = pooled.float().cpu().numpy()
            next_index += len(batch)
            truncated += n_truncated
            if next_index % args.checkpoint_every < len(batch) or next_index == count:
                features.flush()
                state = {"count": count, "dimension": dimension, "strategy": STRATEGY,
                         "next_index": next_index, "truncated": truncated}
                temp = progress_path.with_suffix(".json.tmp")
                temp.write_text(json.dumps(state))
                os.replace(temp, progress_path)
                print(f"{next_index}/{count} peak_vram={torch.cuda.max_memory_allocated() / 2**30:.2f} GiB",
                      flush=True)
    if not np.isfinite(features).all():
        raise ValueError("Non-finite AgroNT embeddings")
    payload = {"x": torch.from_numpy(np.asarray(features).copy()), "gene_ids": genes,
               "gene_info": metadata[:count], "species": "rice", "tissue": "shared",
               "model": str(MODEL), "embedding_type": "AgroNT",
               "pooling": "mean_without_special_tokens", "embedding_dim": dimension,
               "seq_length": 6000, "max_tokens": MAX_TOKENS,
               "tokenization_strategy": STRATEGY, "truncated_count": truncated}
    temp = final_path.with_suffix(".pt.tmp")
    torch.save(payload, temp)
    os.replace(temp, final_path)
    print(f"Saved {final_path}; shape={tuple(payload['x'].shape)}; truncated={truncated}", flush=True)


if __name__ == "__main__":
    main()
