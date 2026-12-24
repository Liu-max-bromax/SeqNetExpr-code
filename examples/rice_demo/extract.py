# Historical teaching example only. Excluded from the paper workflow.
"""Stage 1. Extract frozen features from prepared 6 kb sequences."""

import argparse
import gzip
from pathlib import Path

import torch

from seqnetexpr.weights import ENCODERS, fetch


def read_fasta(path):
    opener = gzip.open if path.suffix == ".gz" else open
    sequences = {}
    gene = None
    with opener(path, "rt", encoding="ascii") as handle:
        for row in handle:
            row = row.strip()
            if not row:
                continue
            if row.startswith(">"):
                parts = row[1:].split()
                if not parts or parts[0] in sequences:
                    raise ValueError("Missing or duplicate FASTA identifier")
                gene = parts[0]
                sequences[gene] = []
            elif gene is None:
                raise ValueError("Missing FASTA header")
            else:
                sequences[gene].append(row.upper())
    if not sequences:
        raise ValueError("Empty FASTA")
    for gene, rows in sequences.items():
        seq = "".join(rows)
        if len(seq) != 6000 or set(seq) - set("ACGTN"):
            raise ValueError(f"Expected 6000 bases from A/C/G/T/N for {gene}")
        sequences[gene] = seq
    return sequences


def agro_tokens(tokenizer, sequences, device):
    batch = tokenizer(sequences, add_special_tokens=True, padding=False,
                      truncation=False, verbose=False)["input_ids"]
    ids, attention = [], []
    for tokens in batch:
        if len(tokens) > 1024:
            tokens = tokens[:512] + tokens[-512:]
        pad = 1024 - len(tokens)
        ids.append(tokens + [tokenizer.pad_token_id] * pad)
        attention.append([1] * len(tokens) + [0] * pad)
    return torch.tensor(ids, device=device), torch.tensor(attention, device=device)


@torch.inference_mode()
def embed(encoder, tokenizer, model, sequences, device):
    if encoder == "agront":
        ids, mask = agro_tokens(tokenizer, sequences, device)
        hidden = model.base_model(input_ids=ids, attention_mask=mask).last_hidden_state
        include = mask.bool()
        for token in tokenizer.all_special_ids:
            include &= ids.ne(token)
    elif encoder == "nt":
        tokens = tokenizer(sequences, return_tensors="pt", padding="max_length",
                           truncation=True, max_length=1000).to(device)
        mask = tokens["attention_mask"]
        hidden = model(tokens["input_ids"], attention_mask=mask, encoder_attention_mask=mask,
                       output_hidden_states=True).hidden_states[-1]
        include = mask.bool()
    else:
        raise ValueError(encoder)
    if not include.any(dim=1).all():
        raise ValueError("No usable tokens for a gene")
    weights = include.unsqueeze(-1).to(hidden.dtype)
    pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1)
    if not torch.isfinite(pooled).all():
        raise ValueError("Non-finite feature")
    return pooled.float().cpu()


def extract(encoder, fasta, output, batch_size, device, offline=False):
    if batch_size < 1 or output.exists():
        raise ValueError("Use a positive batch size and a new output path")
    sequences = read_fasta(fasta)
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    snapshot = fetch(encoder, offline)
    options = dict(trust_remote_code=False, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, **options)
    model = AutoModelForMaskedLM.from_pretrained(
        snapshot, torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32,
        low_cpu_mem_usage=True, use_safetensors=False, **options,
    ).to(device).eval().requires_grad_(False)
    genes = list(sequences)
    blocks = []
    for start in range(0, len(genes), batch_size):
        batch = [sequences[g] for g in genes[start:start + batch_size]]
        blocks.append(embed(encoder, tokenizer, model, batch, device))
    output.parent.mkdir(parents=True, exist_ok=True)
    cache = dict(gene_ids=genes, x=torch.cat(blocks), encoder=encoder,
                 revision=ENCODERS[encoder]["revision"])
    with output.open("xb") as f:
        torch.save(cache, f)
    print(f"Extracted {len(genes)} gene vectors of width {cache['x'].shape[1]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", choices=("nt", "agront"), required=True)
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--offline", action="store_true")
    extract(**vars(parser.parse_args()))
