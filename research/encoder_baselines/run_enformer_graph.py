#!/usr/bin/env python3
"""Complete Enformer CAGE features for graph neighbors, then train matched graph/no-graph heads."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import torch
from pyfaidx import Fasta

from train_backbone_comparison import HERE, build_task, summarize, train_run

ALL = HERE.parent
HM = ALL / "new_human_mouse"
V2 = ALL / "cross_species_v2"
sys.path.insert(0, str(V2))
from build_human_mouse_sequences import GENOMES, parse_genes  # noqa: E402
from v2_config import GTF_PATHS  # noqa: E402
sys.path.insert(0, str(HM))
from prepare_enformer_sequences import extract_sequence_around_tss  # noqa: E402


def target_cache(species):
    path = HM / "UpdatedBaselines/enformer_features_cache" / f"{species}_enformer_features.pt"
    data = torch.load(path, map_location="cpu", weights_only=False)
    ids = [str(g).split(".")[0] for g in data["gene_ids"]]
    x = torch.as_tensor(data["features"], dtype=torch.float32)
    if len(set(ids)) != len(ids) or x.shape[0] != len(ids) or not torch.isfinite(x).all():
        raise ValueError(f"Malformed target Enformer cache: {path}")
    return path, ids, x, data


def graph_nodes(species, output_dir):
    task = build_task(species, 42, output_dir / "splits" / species / "seed_42")
    return task["genes"], task["audit"]["target_count"]


def prepare(species, output_dir):
    genes, n_targets = graph_nodes(species, output_dir)
    _, ids, _, _ = target_cache(species)
    if len(ids) != n_targets or set(ids) != set(genes[:n_targets]):
        raise ValueError(f"{species}: target Enformer IDs do not match current graph task")
    missing = [gene for gene in genes if gene not in set(ids)]
    annotation = parse_genes(GTF_PATHS[species], set(missing))
    if len(annotation) != len(missing):
        raise ValueError(f"{species}: {len(missing) - len(annotation)} graph-only genes lack GTF coordinates")
    directory = output_dir / "context" / species
    directory.mkdir(parents=True, exist_ok=True)
    seq_path = directory / "context_sequences.tsv.gz"
    manifest_path = directory / "manifest.json"
    manifest = {"species": species, "gene_ids": missing, "n_target_genes": n_targets,
                "graph_node_count": len(genes), "sequence_length": 196608,
                "output_definition": "original Enformer center-bin species-specific CAGE tracks"}
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError(f"{manifest_path}: graph context changed")
    if not seq_path.exists():
        genome = Fasta(str(GENOMES[species]), as_raw=True, sequence_always_upper=True)
        tmp = seq_path.with_suffix(seq_path.suffix + ".tmp")
        with gzip.open(tmp, "wt") as stream:
            stream.write("gene_id\tsequence\n")
            for gene in missing:
                info = annotation[gene]
                tss = info["start"] if info["strand"] == "+" else info["end"]
                seq = extract_sequence_around_tss(genome, info["chromosome"], tss, info["strand"])
                if len(seq) != 196608:
                    raise ValueError((gene, len(seq)))
                stream.write(f"{gene}\t{seq}\n")
        tmp.replace(seq_path)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{species}: {len(ids)} existing targets; {len(missing)} new context sequences: {seq_path}", flush=True)


def extract(species, output_dir, batch_size, chunk_size, model, device):
    from extract_enformer_features_from_cache import extract_batch
    directory = output_dir / "context" / species
    manifest = json.loads((directory / "manifest.json").read_text())
    genes = manifest["gene_ids"]
    with gzip.open(directory / "context_sequences.tsv.gz", "rt") as stream:
        if next(stream).rstrip("\n") != "gene_id\tsequence":
            raise ValueError("Unexpected context sequence header")
        for start in range(0, len(genes), chunk_size):
            end = min(start + chunk_size, len(genes))
            rows = [next(stream).rstrip("\n").split("\t", 1) for _ in range(end - start)]
            if [row[0] for row in rows] != genes[start:end] or any(len(row[1]) != 196608 for row in rows):
                raise ValueError(f"{species}: context sequence order/length mismatch at {start}")
            path = directory / f"features_{start:05d}_{end:05d}.pt"
            if path.exists():
                saved = torch.load(path, map_location="cpu", weights_only=False)
                if saved["gene_ids"] != genes[start:end]:
                    raise ValueError(f"{path}: gene IDs changed")
                print(f"{species}: reused {path.name}", flush=True)
                continue
            parts = []
            for offset in range(0, len(rows), batch_size):
                seqs = [row[1] for row in rows[offset:offset + batch_size]]
                parts.append(extract_batch(model, species, seqs, device))
            matrix = torch.from_numpy(np.concatenate(parts).astype(np.float32))
            if matrix.shape[0] != end - start or not torch.isfinite(matrix).all():
                raise ValueError(f"{species}: invalid inferred context features")
            tmp = path.with_suffix(".tmp")
            torch.save({"gene_ids": genes[start:end], "features": matrix}, tmp)
            tmp.replace(path)
            print(f"{species}: inferred {end}/{len(genes)} context genes", flush=True)


def graph_features(species, task, output_dir):
    source, ids, x, metadata = target_cache(species)
    directory = output_dir / "context" / species
    manifest = json.loads((directory / "manifest.json").read_text())
    pieces = []
    chunk_size = 64
    # Chunk boundaries come from file names, not a fixed extraction batch size.
    offset = 0
    for path in sorted(directory.glob("features_*.pt")):
        chunk = torch.load(path, map_location="cpu", weights_only=False)
        if chunk["gene_ids"] != manifest["gene_ids"][offset:offset + len(chunk["gene_ids"])]:
            raise ValueError(f"{path}: context order mismatch")
        pieces.append(chunk["features"].float())
        offset += len(chunk["gene_ids"])
    del chunk_size
    if offset != len(manifest["gene_ids"]):
        raise ValueError(f"{species}: only {offset}/{len(manifest['gene_ids'])} graph-only features extracted")
    full_ids = ids + manifest["gene_ids"]
    full_x = torch.cat([x, *pieces], dim=0)
    index = {gene: i for i, gene in enumerate(full_ids)}
    if len(index) != len(full_ids) or set(index) != set(task["genes"]):
        raise ValueError(f"{species}: Enformer features do not cover exactly the graph nodes")
    feature = full_x[torch.tensor([index[gene] for gene in task["genes"]])].contiguous()
    if not torch.isfinite(feature).all() or feature.shape[1] != metadata["num_cage_channels"]:
        raise ValueError(f"{species}: invalid Enformer graph features")
    n = len(task["genes"])
    return {"x": feature, "gene_index": torch.arange(n),
            "region": torch.full((n,), 2, dtype=torch.long),
            "source": f"{source} + {directory} (CAGE center bin)"}


def train(args):
    torch.set_num_threads(4)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {"encoder_output": "Enformer center-bin CAGE tracks",
              "graph_nodes": "targets plus all graph-only context neighbors",
              "epochs": args.epochs,
              "learning_rate": args.learning_rate, "weight_decay": args.weight_decay,
              "dropout": args.dropout, "patience": args.patience,
              "lr_patience": args.lr_patience,
              "feature_normalization": args.feature_normalization,
              "comparison": "matched sequence-only versus full PPI/TF graph head"}
    config_path = args.output_dir / "training_config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text())
        previous.pop("seeds", None)
        previous.pop("modes", None)
        if previous != config:
            raise ValueError(f"Training parameters differ from existing experiment: {config_path}")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    for species in args.species:
        for seed in args.seeds:
            task = build_task(species, seed, args.output_dir / "splits" / species / f"seed_{seed}")
            cache = graph_features(species, task, args.output_dir)
            for mode in args.modes:
                train_run(args, "enformer_cage", species, "expression", seed, mode, task, cache,
                          experiment_config={"encoder_output": "species CAGE center-bin tracks",
                                             "context_nodes": "all graph-only neighbors inferred with same Enformer weights",
                                             "matched_sequence_only_head": True})
                summarize(args.output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "extract", "train"))
    parser.add_argument("--species", nargs="+", choices=("human", "mouse"), default=["human", "mouse"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 456, 1024])
    parser.add_argument("--modes", nargs="+", choices=("sequence_only", "hgnt", "ppi_only", "tf_only", "graph_no_edges", "randomized_graph"), default=["sequence_only", "hgnt"])
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--chunk_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr_patience", type=int, default=5)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--feature_normalization", choices=("train_zscore", "none"), default="train_zscore")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output_dir", type=Path, default=HERE / "Results_Enformer_CAGE_Graph")
    args = parser.parse_args()
    if args.stage == "prepare":
        for species in args.species:
            prepare(species, args.output_dir)
    elif args.stage == "extract":
        from extract_enformer_features_from_cache import load_enformer
        model = load_enformer(args.device)
        for species in args.species:
            extract(species, args.output_dir, args.batch_size, args.chunk_size, model, args.device)
    else:
        train(args)


if __name__ == "__main__":
    main()
