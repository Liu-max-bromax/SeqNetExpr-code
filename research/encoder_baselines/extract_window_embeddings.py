#!/usr/bin/env python3
"""Extract frozen per-window DNA embeddings with no sequence truncation."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import time
from pathlib import Path

import torch

from audit_checkpoints import ALL, PATHS, last_hidden, load_encoder


HERE = Path(__file__).resolve().parent
ANIMAL_SEQUENCE_DIR = ALL / "cross_species_v2/sequences"
CONTEXT_SEQUENCE_DIR = ALL / "new_human_mouse/processed_features/new_graph_context"
ANIMAL_NODE_DIR = ALL / "new_human_mouse/Results_HGNT_SequenceQuery_Softmax_300Epoch"


def source_paths(species):
    if species == "crayfish":
        return [ALL / "new_crayfish/refseq_sequence_cache/crayfish_sequences_6000.tsv.gz",
                ALL / "new_crayfish/refseq_sequence_cache/string_ppi_neighbor_sequences_6000.tsv.gz"]
    if species in ("human", "mouse"):
        existing_context = CONTEXT_SEQUENCE_DIR / f"{species}_new_graph_context_6kb.tsv.gz"
        generated_context = HERE / "sequences" / f"{species}_new_graph_context_6kb.tsv.gz"
        return [ANIMAL_SEQUENCE_DIR / f"{species}_canonical_6kb.tsv.gz",
                existing_context if existing_context.exists() else generated_context]
    return [HERE / "sequences" / f"{species}_shared_6kb.tsv.gz"]


def load_sequences(species):
    sequences = {}
    for path in source_paths(species):
        with gzip.open(path, "rt") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            if "gene_id" not in reader.fieldnames or "sequence" not in reader.fieldnames:
                raise ValueError(f"Invalid columns in {path}")
            for row in reader:
                gene = row["gene_id"].split(".")[0] if species in ("human", "mouse") else row["gene_id"]
                sequence = row["sequence"].upper()
                if len(sequence) != 6000 or set(sequence) - set("ACGTRYSWKMBDHVN"):
                    raise ValueError(f"Invalid DNA input for {gene} in {path}")
                sequence = "".join(base if base in "ACGTN" else "N" for base in sequence)
                if gene in sequences and sequences[gene] != sequence:
                    raise ValueError(f"Conflicting DNA sequences for {gene}")
                sequences[gene] = sequence
    if species == "crayfish":
        path = ALL / "new_crayfish/Results_STRING_PPI_Only/network/graph_node_manifest.csv"
        with path.open() as handle:
            genes = [row["gene_id"] for row in csv.DictReader(handle)]
    elif species in ("human", "mouse"):
        path = ANIMAL_NODE_DIR / species / "seed_42/data/graph_node_manifest.csv"
        with path.open() as handle:
            genes = [row["gene_id"] for row in csv.DictReader(handle)]
    else:
        cache = torch.load(ALL / "new_plant/Results_Plant_AgroNT/embeddings"
                           / f"{species}_agro_embeddings.pt", map_location="cpu",
                           weights_only=False)
        genes = [str(gene) for gene in cache["gene_ids"]]
    if len(genes) != len(set(genes)) or set(genes) - set(sequences):
        raise ValueError(f"{species}: duplicate IDs or missing DNA for required graph nodes")
    return genes, [sequences[gene] for gene in genes]


def window_parts(sequence, tokenizer, limit, initial_bp):
    parts = []

    def split(part, start):
        ids = tokenizer(part, add_special_tokens=True, truncation=False)["input_ids"]
        if len(ids) <= limit:
            parts.append((start, start + len(part), ids))
            return
        if len(part) < 2:
            raise ValueError("Even one DNA base exceeds the model token limit")
        middle = len(part) // 2
        split(part[:middle], start)
        split(part[middle:], start + middle)

    # Never let a short-model window cross the TSS/TTS junction.
    for region_start in (0, 3000):
        for start in range(region_start, region_start + 3000, initial_bp):
            stop = min(start + initial_bp, region_start + 3000)
            split(sequence[start:stop], start)
    if not parts or parts[0][0] != 0 or parts[-1][1] != 6000:
        raise ValueError("Window partition did not cover all 6 kb")
    if any(parts[i][1] != parts[i + 1][0] for i in range(len(parts) - 1)):
        raise ValueError("Window partition has gaps or overlaps")
    return parts


def pool_batch(name, tokenizer, model, token_lists, device):
    encoded = tokenizer.pad({"input_ids": token_lists}, padding=True,
                            return_tensors="pt")
    lengths = torch.tensor([len(ids) for ids in token_lists], device=device)
    valid = torch.arange(encoded["input_ids"].shape[1], device=device)[None, :] < lengths[:, None]
    ids = encoded["input_ids"].to(device)
    excluded = {token for token in (
        tokenizer.pad_token_id, tokenizer.cls_token_id, tokenizer.sep_token_id,
        tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.mask_token_id,
    ) if token is not None}
    for special in excluded:
        valid &= ids.ne(special)
    if not valid.any(dim=1).all():
        raise ValueError("One window contains no ordinary DNA tokens")
    inputs = {"input_ids": ids}
    if name in ("dnabert2", "gena"):
        inputs["attention_mask"] = encoded["attention_mask"].to(device)
        if "token_type_ids" in encoded:
            inputs["token_type_ids"] = encoded["token_type_ids"].to(device)
    with torch.inference_mode(), torch.autocast(
        device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
    ):
        hidden = last_hidden(name, model(**inputs))
        if hidden.shape[:2] != valid.shape:
            raise ValueError(f"Unexpected {name} hidden shape {tuple(hidden.shape)}")
        pooled = (hidden.float() * valid.unsqueeze(-1)).sum(dim=1)
        pooled /= valid.sum(dim=1, keepdim=True)
    if not torch.isfinite(pooled).all():
        raise ValueError(f"Non-finite {name} window embeddings")
    return pooled.cpu().half()


def run(args):
    species, name = args.species, args.model
    genes, sequences = load_sequences(species)
    if args.limit_genes:
        genes, sequences = genes[:args.limit_genes], sequences[:args.limit_genes]
    tokenizer, model = load_encoder(name, args.device)
    config = json.loads((PATHS[name] / "config.json").read_text())
    if name in ("dnabert2", "gena"):
        limit = min(512, int(config["max_position_embeddings"]))
        initial_bp = 1500 if name == "dnabert2" else 3000
    else:
        limit = int(config.get("max_seq_len", 8192))
        initial_bp = 3000
    output = args.output_dir / name / species
    output.mkdir(parents=True, exist_ok=True)
    signature = hashlib.sha256("\n".join(genes).encode()).hexdigest()
    metadata = {"model": name, "species": species, "n_genes": len(genes),
                "checkpoint": str(PATHS[name]), "gene_id_sha256": signature,
                "source_sequences": [str(path) for path in source_paths(species)],
                "window_rule": "TSS/TTS separate; recursive no-truncation split to token limit"
                if name in ("dnabert2", "gena") else "one full 6 kb window",
                "token_limit": limit, "initial_window_bp": initial_bp,
                "pooling": "masked final-hidden mean; exclude boundaries/pad/mask, retain UNK for N bases",
                "storage": "float16 flat window vectors and gene offsets",
                "encoder_frozen": True,
                "iupac_ambiguity_rule": "map non-ACGTN IUPAC bases to N before tokenization"}
    metadata_path = output / "config.json"
    if metadata_path.exists() and json.loads(metadata_path.read_text()) != metadata:
        raise ValueError(f"Existing output config differs: {metadata_path}")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    device = torch.device(args.device)
    started = time.perf_counter()
    for left in range(0, len(genes), args.chunk_size):
        right = min(left + args.chunk_size, len(genes))
        path = output / f"chunk_{left:06d}_{right:06d}.pt"
        if path.exists():
            saved = torch.load(path, map_location="cpu", weights_only=False)
            if saved["gene_ids"] != genes[left:right]:
                raise ValueError(f"Stale chunk IDs: {path}")
            if right % 1024 == 0 or right == len(genes):
                print(f"{name}/{species}: verified {right}/{len(genes)}", flush=True)
            continue
        parts = [window_parts(seq, tokenizer, limit, initial_bp)
                 if name in ("dnabert2", "gena") else
                 [(0, 6000, tokenizer(seq, add_special_tokens=True,
                                      truncation=False)["input_ids"])]
                 for seq in sequences[left:right]]
        flat = [item for group in parts for item in group]
        if any(len(ids) > limit for _, _, ids in flat):
            raise ValueError("Input exceeds checkpoint limit; refusing silent truncation")
        vectors = []
        for offset in range(0, len(flat), args.batch_size):
            vectors.append(pool_batch(name, tokenizer, model,
                                      [ids for _, _, ids in flat[offset:offset + args.batch_size]],
                                      device))
        matrix = torch.cat(vectors)
        offsets = [0]
        for group in parts:
            offsets.append(offsets[-1] + len(group))
        chunk = {"gene_ids": genes[left:right], "window_x": matrix,
                 "offsets": torch.tensor(offsets, dtype=torch.long),
                 "window_bp": torch.tensor([(start, stop) for start, stop, _ in flat],
                                           dtype=torch.int16),
                 "model": name, "species": species, "token_limit": limit}
        temporary = path.with_suffix(".pt.tmp")
        torch.save(chunk, temporary)
        temporary.replace(path)
        if right % 1024 == 0 or right == len(genes):
            print(f"{name}/{species}: {right}/{len(genes)} genes, "
                  f"{len(flat)} windows in last chunk, "
                  f"{time.perf_counter()-started:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=PATHS)
    parser.add_argument("--species", required=True, nargs="+",
                        choices=("human", "mouse", "zea", "sol", "ara", "sor", "crayfish", "all"))
    parser.add_argument("--output_dir", type=Path, default=HERE / "features_masked_unk_v2")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--chunk_size", type=int, default=64)
    parser.add_argument("--limit_genes", type=int, default=0)
    args = parser.parse_args()
    if args.batch_size < 1 or args.chunk_size < 1 or args.limit_genes < 0:
        parser.error("Batch size and chunk size must be positive; limit must be nonnegative")
    species_list = ("human", "mouse", "zea", "sol", "ara", "sor") if "all" in args.species else args.species
    for species in species_list:
        args.species = species
        run(args)


if __name__ == "__main__":
    main()
