#!/usr/bin/env python3
"""Audit local DNA encoder checkpoints without altering their source files."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer


ALL = Path(__file__).resolve().parents[1]
PATHS = {
    "dnabert2": ALL / "pretrain_model/DNABERT-2",
    "gena": ALL / "encoder_baselines/weights/gena-lm-bert-base-t2t-multi",
    "hyenadna": ALL / "encoder_baselines/weights/hyenadna-small-32k-seqlen-hf",
    "plantcad2": ALL / "encoder_baselines/weights/plantcad2-small-l24-d0768",
}


def sample_sequence():
    path = ALL / "cross_species_v2/sequences/human_canonical_6kb.tsv.gz"
    with gzip.open(path, "rt") as handle:
        next(handle)
        fields = next(handle).rstrip("\n").split("\t")
    if len(fields) != 6 or len(fields[5]) != 6000:
        raise ValueError(f"Invalid sequence sample: {path}")
    return fields[0], fields[5]


def load_encoder(name, device):
    path = PATHS[name]
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True,
                                               local_files_only=True)
    model = AutoModel.from_pretrained(path, trust_remote_code=True,
                                      local_files_only=True).to(device).eval()
    if name == "gena":
        model = model.bert
    if name == "dnabert2":
        # The bundled Triton kernel is incompatible with the current runtime.
        for module in model.modules():
            if hasattr(module, "p_dropout") and hasattr(module, "Wqkv"):
                module.p_dropout = 0.1
    return tokenizer, model


def last_hidden(name, output):
    if hasattr(output, "last_hidden_state") and output.last_hidden_state is not None:
        return output.last_hidden_state
    if hasattr(output, "hidden_states") and output.hidden_states:
        return output.hidden_states[-1]
    if isinstance(output, tuple) and output and output[0].ndim == 3:
        return output[0]
    raise ValueError(f"{name}: no documented hidden state found in {type(output)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=PATHS, default=list(PATHS))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    gene, sequence = sample_sequence()
    for name in args.models:
        path = PATHS[name]
        config = json.loads((path / "config.json").read_text())
        record = {"model": name, "checkpoint": str(path), "sample_gene": gene,
                  "sample_bp": len(sequence), "config_architecture": config.get("architectures"),
                  "config_max_positions": config.get("max_position_embeddings"),
                  "config_max_seq_len": config.get("max_seq_len"),
                  "checkpoint_bytes": sum(f.stat().st_size for f in path.rglob("*") if f.is_file())}
        try:
            tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True,
                                                       local_files_only=True)
            counts = []
            for part in (sequence, sequence[:3000], sequence[3000:]):
                counts.append(len(tokenizer(part, add_special_tokens=True,
                                            truncation=False)["input_ids"]))
            record["token_counts_6kb_tss_tts"] = counts
            limit = config.get("max_position_embeddings") or config.get("max_seq_len")
            if limit:
                record["full_sequence_fits_config"] = counts[0] <= limit
            tokenizer, model = load_encoder(name, args.device)
            short = sequence[:240]
            encoded = tokenizer(short, return_tensors="pt", add_special_tokens=True,
                                truncation=False)
            if name in ("hyenadna", "plantcad2"):
                encoded = {"input_ids": encoded["input_ids"]}
            encoded = {key: value.to(args.device) for key, value in encoded.items()}
            with torch.inference_mode():
                output = model(**encoded)
                hidden = last_hidden(name, output)
            record["short_forward_shape"] = list(hidden.shape)
            record["short_forward_finite"] = bool(torch.isfinite(hidden).all())
            record["model_parameters"] = sum(p.numel() for p in model.parameters())
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
        print(json.dumps(record, ensure_ascii=False), flush=True)
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
