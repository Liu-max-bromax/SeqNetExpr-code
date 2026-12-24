"""Extract alternative frozen AgroNT summaries without storing token tensors."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from extract_agro_embeddings import (HERE, MAX_TOKENS, MODEL, read_metadata,
                                     sequence_batches, tokenize)


POOLINGS = ("max", "mean_max", "region_mean")


def summarize(hidden, ids, mask, special_ids):
    valid = mask.bool()
    for special_id in special_ids:
        valid &= ids.ne(special_id)
    if not valid.any(dim=1).all():
        raise ValueError("Sequence contains no valid nucleotide tokens")
    lengths = valid.sum(1)
    mean = (hidden.float() * valid.unsqueeze(-1)).sum(1) / lengths.unsqueeze(-1)
    maximum = hidden.float().masked_fill(~valid.unsqueeze(-1), -torch.inf).amax(1)
    position = valid.long().cumsum(1)
    first = valid & (position <= (lengths.unsqueeze(1) + 1) // 2)
    second = valid & ~first
    if not second.any(dim=1).all():
        raise ValueError("Second sequence region has no tokens")
    left = (hidden.float() * first.unsqueeze(-1)).sum(1) / first.sum(1, keepdim=True)
    right = (hidden.float() * second.unsqueeze(-1)).sum(1) / second.sum(1, keepdim=True)
    return {"max": maximum,
            "mean_max": torch.cat((mean, maximum), dim=1),
            "region_mean": torch.cat((left, right), dim=1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    args = parser.parse_args()
    metadata = read_metadata()
    genes = [row["gene_id"] for row in metadata]
    out = HERE / "prepared/embeddings"
    out.mkdir(parents=True, exist_ok=True)
    progress_path = out / "rice_agro_pooling.progress.json"
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=False)
    model = AutoModelForMaskedLM.from_pretrained(
        MODEL, torch_dtype=torch.float16, low_cpu_mem_usage=True,
        trust_remote_code=False).to("cuda").eval()
    dimension = model.config.hidden_size
    count = len(genes)
    if progress_path.exists():
        progress = json.loads(progress_path.read_text())
        if progress["count"] != count or progress["dimension"] != dimension:
            raise ValueError("Partial pooling cache does not match current input")
        next_index = progress["next_index"]
    else:
        next_index = 0
    arrays = {}
    for name, width in (("max", dimension), ("mean_max", 2 * dimension),
                        ("region_mean", 2 * dimension)):
        path = out / f"rice_agro_{name}.npy"
        if next_index and not path.exists():
            raise ValueError(f"Missing partial cache: {path}")
        arrays[name] = np.lib.format.open_memmap(
            path, mode="r+" if next_index else "w+", dtype="float32",
            shape=(count, width))
    print(f"Extracting {POOLINGS} for {count} genes; resume={next_index}", flush=True)
    source = HERE / "prepared/all_annotated_genes_6kb.fa.gz"
    with torch.inference_mode():
        for batch in sequence_batches(source, args.batch_size, next_index):
            if [gene for gene, _ in batch] != genes[next_index:next_index + len(batch)]:
                raise ValueError(f"Gene order mismatch at {next_index}")
            ids, mask, _ = tokenize(tokenizer, [seq for _, seq in batch], "cuda")
            hidden = model.base_model(input_ids=ids, attention_mask=mask).last_hidden_state
            pooled = summarize(hidden, ids, mask, tokenizer.all_special_ids)
            for name in POOLINGS:
                arrays[name][next_index:next_index + len(batch)] = pooled[name].cpu().numpy()
            next_index += len(batch)
            if next_index % args.checkpoint_every < len(batch) or next_index == count:
                for array in arrays.values():
                    array.flush()
                temp = progress_path.with_suffix(".json.tmp")
                temp.write_text(json.dumps({"count": count, "dimension": dimension,
                                            "next_index": next_index}))
                os.replace(temp, progress_path)
                print(f"{next_index}/{count} peak_vram="
                      f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
    for name, array in arrays.items():
        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite {name} features")
        payload = {"x": torch.from_numpy(np.asarray(array).copy()),
                   "gene_ids": genes, "species": "rice", "tissue": "shared",
                   "embedding_type": "AgroNT", "pooling": name,
                   "seq_length": 6000, "max_tokens": MAX_TOKENS,
                   "source_model": str(MODEL)}
        final = out / f"rice_agro_{name}.pt"
        temp = final.with_suffix(".pt.tmp")
        torch.save(payload, temp)
        os.replace(temp, final)
        print(f"Saved {final}: {tuple(payload['x'].shape)}", flush=True)


if __name__ == "__main__":
    main()
