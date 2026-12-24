#!/usr/bin/env python3
"""Run the existing two-relation HGNT on all nuclear protein-coding targets."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch


HERE = Path(__file__).resolve().parent
V2 = HERE.parent / "cross_species_v2"
sys.path.insert(0, str(V2))

from build_splits import get_biotype, get_chromosome, parse_gtf
from chromosome_split import split_chromosomes
from strict_data import StrictTaskData, canonical_id, embedding_path, load_aligned_embeddings
from strict_fusion_patch import apply_patch as apply_fusion_correction
import train_strict_baselines as training
from v2_config import GRAPH_DIR, GTF_PATHS, LABEL_DIR, SPLIT_DIR


def source_record(path, checksum=True):
    record = {"path": str(path), "size_bytes": path.stat().st_size}
    if checksum:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        record["sha256"] = digest.hexdigest()
    return record


def remap_graph(graph, species, node_gene_ids, target_count=None):
    if graph.get("contains_expression_derived_edges", True) or graph.get("contains_coexpression_edges", True):
        raise ValueError("Only audited external PPI/TF networks are allowed")
    source_ids = [canonical_id(gene, species) for gene in graph["gene_ids"]]
    if len(set(source_ids)) != len(source_ids):
        raise ValueError("Duplicate canonical graph IDs")
    if target_count is None:
        target_count = len(node_gene_ids)
    if not 0 < target_count <= len(node_gene_ids):
        raise ValueError("Invalid target count")
    node_index = {gene: index for index, gene in enumerate(node_gene_ids)}
    if len(node_index) != len(node_gene_ids):
        raise ValueError("Duplicate graph node IDs")
    remap = torch.tensor([node_index.get(gene, -1) for gene in source_ids], dtype=torch.long)
    edge_index = graph["edge_index"].long()
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("Malformed edge index")
    if edge_index.numel() and (edge_index.min() < 0 or edge_index.max() >= len(source_ids)):
        raise ValueError("Graph index out of range")
    mapped = remap[edge_index]
    keep = (mapped >= 0).all(dim=0) & (mapped[0] != mapped[1])
    mapped = mapped[:, keep]
    if not graph["directed"]:
        mapped = torch.sort(mapped, dim=0).values
    mapped = torch.unique(mapped, dim=1)
    stored_edges = mapped.shape[1]
    covered_nodes = torch.unique(mapped).numel()
    target_nodes_with_edges = int((torch.unique(mapped) < target_count).sum())
    context_nodes_with_edges = covered_nodes - target_nodes_with_edges
    boundary_edges = int(((mapped[0] < target_count) ^ (mapped[1] < target_count)).sum())
    if not graph["directed"]:
        mapped = torch.cat((mapped, mapped.flip(0)), dim=1)
    context_to_target = (mapped[0] >= target_count) & (mapped[1] < target_count)
    # Confidence was used during source filtering; message passing is unweighted.
    weights = torch.ones(mapped.shape[1], dtype=torch.float32)
    stats = {
        "unique_source_edges_retained": stored_edges,
        "message_edges": mapped.shape[1],
        "nodes_with_edges": covered_nodes,
        "target_nodes_with_edges": target_nodes_with_edges,
        "context_only_nodes_with_edges": context_nodes_with_edges,
        "target_context_boundary_edges": boundary_edges,
        "context_to_target_message_edges": int(context_to_target.sum()),
        "context_nodes_sending_to_targets": int(torch.unique(mapped[0, context_to_target]).numel()),
        "target_node_coverage": target_nodes_with_edges / target_count,
        "source_directed": bool(graph["directed"]),
        "model_edge_weights": "unit",
    }
    return (mapped.contiguous(), weights), stats


def load_task(species, output_dir, context_mode="target_only", split_seed=None):
    if species not in ("human", "mouse"):
        raise ValueError("This entry point is restricted to human and mouse")
    print(f"Loading all nuclear protein-coding targets: {species}", flush=True)
    chromosomes, biotypes = parse_gtf(species)
    label_path = LABEL_DIR / f"{species}.csv"
    labels = pd.read_csv(label_path, dtype={"gene_id": str})
    labels["gene_id"] = labels["gene_id"].map(lambda gene: canonical_id(gene, species))
    if labels["gene_id"].duplicated().any():
        raise ValueError("Duplicate canonical label IDs")
    label_map = dict(zip(labels["gene_id"], labels["label"]))
    targets = {
        gene for gene, value in label_map.items()
        if np.isfinite(value) and get_chromosome(gene, chromosomes) is not None
        and get_biotype(gene, biotypes) == "protein_coding"
    }
    split_path = SPLIT_DIR / f"{species}.csv"
    splits = pd.read_csv(split_path, dtype={"gene_id": str, "chromosome": str, "split": str})
    splits["gene_id"] = splits["gene_id"].map(lambda gene: canonical_id(gene, species))
    if splits["gene_id"].duplicated().any():
        raise ValueError("Duplicate canonical split IDs")
    missing = targets - set(splits["gene_id"])
    if missing:
        raise ValueError(f"{len(missing)} protein-coding targets are missing a chromosome split")
    selected = splits[splits["gene_id"].isin(targets)].copy()
    selected["annotation_chromosome"] = selected["gene_id"].map(lambda gene: get_chromosome(gene, chromosomes))
    if not (selected["chromosome"] == selected["annotation_chromosome"]).all():
        raise ValueError("Split chromosome disagrees with source annotation")
    if split_seed is not None:
        chromosome_groups = split_chromosomes(species, split_seed)
        phase_by_chromosome = {
            chrom: phase
            for phase, group in zip(("train", "val", "test"), chromosome_groups)
            for chrom in group
        }
        selected["split"] = selected["chromosome"].map(phase_by_chromosome)
        if selected["split"].isna().any():
            raise ValueError("Some autosomal targets were not assigned to a seed split")
    if not set(selected["split"]) <= {"train", "val", "test"}:
        raise ValueError("Invalid split phase")
    if selected.groupby("annotation_chromosome")["split"].nunique().max() != 1:
        raise ValueError("A chromosome appears in multiple phases")
    selected["biotype"] = "protein_coding"
    selected["label"] = selected["gene_id"].map(label_map)
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_split_path = split_path
    if split_seed is not None:
        selected_split_path = output_dir / f"chromosome_split_seed_{split_seed}.csv"
        selected[["gene_id", "chromosome", "split"]].to_csv(selected_split_path, index=False)
    genes = selected["gene_id"].tolist()
    indices = {
        phase: torch.tensor(np.flatnonzero(selected["split"].to_numpy() == phase), dtype=torch.long)
        for phase in ("train", "val", "test")
    }
    if any(index.numel() < 2 for index in indices.values()):
        raise ValueError("Insufficient samples in a phase")
    raw_labels = torch.tensor(selected["label"].to_numpy(), dtype=torch.float32)
    train_values = raw_labels[indices["train"]].double()
    mean = float(train_values.mean())
    std = float(train_values.std(unbiased=False))
    if not np.isfinite(std) or std <= 0:
        raise ValueError("Invalid training label standard deviation")
    graph_sources = {
        relation: torch.load(GRAPH_DIR / f"{species}_{relation}_strict.pt", map_location="cpu", weights_only=False)
        for relation in ("ppi", "tf")
    }
    context_feature_path = None
    if context_mode == "target_only":
        node_gene_ids = genes
        embeddings, feature_path = load_aligned_embeddings(species, node_gene_ids)
    elif context_mode in ("all_available_neighbors", "all_graph_neighbors"):
        feature_path = embedding_path(species)
        feature_data = torch.load(feature_path, map_location="cpu", weights_only=False)
        feature_matrix = feature_data["x"].float()
        raw_ids = feature_data.get("gene_ids", feature_data.get("target_genes"))
        if raw_ids is None or len(raw_ids) != feature_matrix.shape[0]:
            raise ValueError(f"{feature_path}: invalid embedding IDs")
        feature_index = {canonical_id(gene, species): index for index, gene in enumerate(raw_ids)}
        if len(feature_index) != len(raw_ids):
            raise ValueError(f"{feature_path}: duplicate canonical embedding IDs")
        if context_mode == "all_graph_neighbors":
            graph_ids = {
                canonical_id(source["gene_ids"][index], species)
                for source in graph_sources.values()
                for index in torch.unique(source["edge_index"]).tolist()
            }
            context_feature_path = HERE / "processed_features" / "new_graph_context" / f"{species}_nt_embeddings.pt"
            if context_feature_path.exists():
                supplemental = torch.load(context_feature_path, map_location="cpu", weights_only=False)
                supplemental_ids = supplemental.get("gene_ids", supplemental.get("target_genes"))
                if supplemental_ids is None or len(supplemental_ids) != supplemental["x"].shape[0]:
                    raise ValueError(f"{context_feature_path}: invalid supplemental embeddings")
                if supplemental["x"].shape[1] != feature_matrix.shape[1]:
                    raise ValueError("Supplemental embedding dimension does not match base cache")
                supplemental_index = {
                    canonical_id(gene, species): index for index, gene in enumerate(supplemental_ids)
                }
                if len(supplemental_index) != len(supplemental_ids) or set(supplemental_index) & set(feature_index):
                    raise ValueError("Duplicate IDs within or across NT embedding caches")
                offset = feature_matrix.shape[0]
                feature_matrix = torch.cat((feature_matrix, supplemental["x"].float()), dim=0)
                feature_index.update({gene: offset + index for gene, index in supplemental_index.items()})
            missing_graph = graph_ids - set(feature_index)
            if missing_graph:
                raise ValueError(
                    f"{species}: {len(missing_graph)} graph edge endpoints lack NT features; "
                    f"run extract_new_graph_context_embeddings.py (examples: {sorted(missing_graph)[:5]})"
                )
            context_genes = sorted(graph_ids - set(genes))
        else:
            graph_ids = {
                canonical_id(gene, species)
                for source in graph_sources.values() for gene in source["gene_ids"]
            }
            context_genes = sorted((set(feature_index) & graph_ids) - set(genes))
        if set(genes) - set(feature_index):
            raise ValueError("Some prediction targets lack NT embeddings")
        node_gene_ids = genes + context_genes
        embedding_rows = torch.tensor([feature_index[gene] for gene in node_gene_ids], dtype=torch.long)
        embeddings = feature_matrix[embedding_rows].contiguous()
    else:
        raise ValueError(f"Unknown context mode: {context_mode}")
    if not torch.isfinite(embeddings).all():
        raise ValueError("Non-finite NT embeddings")
    if len(node_gene_ids) > len(genes):
        raw_labels = torch.cat((raw_labels, torch.full((len(node_gene_ids) - len(genes),), float("nan"))))
    graphs = {}
    graph_audit = {}
    for relation in ("ppi", "tf"):
        graph_path = GRAPH_DIR / f"{species}_{relation}_strict.pt"
        graph = graph_sources[relation]
        pair, stats = remap_graph(graph, species, node_gene_ids, target_count=len(genes))
        if stats["unique_source_edges_retained"] == 0:
            raise ValueError(f"Empty {species} {relation} graph after filtering")
        graphs[relation] = pair
        graph_audit[relation] = {
            **stats, "source_file": source_record(graph_path), "provenance": graph["provenance"]
        }
    normalization = {
        "train_mean": mean, "train_std": std, "ddof": 0,
        "fitted_on": "protein-coding training targets only",
        "feature_path": str(feature_path),
        "context_feature_path": str(context_feature_path) if context_feature_path and context_feature_path.exists() else None,
        "selected_split_path": str(selected_split_path),
        "n_all_nodes": len(node_gene_ids), "n_retained_nodes": len(genes),
    }
    audit = {
        "species": species, "target_scope": "nuclear protein_coding with finite expression",
        "target_count": len(genes), "graph_node_count": len(node_gene_ids),
        "context_only_node_count": len(node_gene_ids) - len(genes),
        "context_mode": context_mode, "embedding_shape": list(embeddings.shape),
        "split_seed": split_seed,
        "split_strategy": "seeded_chromosome_70_15_15" if split_seed is not None else "fixed_manifest",
        "missing_target_embeddings": 0, "target_subsampling": False, "homology_purge": False,
        "graph_visibility": "full_graph_same_in_train_val_test",
        "coexpression": False, "data_augmentation": False,
        "split_counts": {phase: index.numel() for phase, index in indices.items()},
        "split_chromosomes": {
            phase: sorted(set(selected.loc[selected["split"] == phase, "chromosome"]), key=int)
            for phase in indices
        },
        "label_source": source_record(label_path),
        "annotation_source": source_record(GTF_PATHS[species], checksum=False),
        "split_source": source_record(selected_split_path), "normalization": normalization,
        "graphs": graph_audit,
    }
    selected.to_csv(output_dir / "target_manifest.csv", index=False)
    if context_mode in ("all_available_neighbors", "all_graph_neighbors"):
        context_table = pd.DataFrame({
            "gene_id": node_gene_ids,
            "role": ["prediction_target"] * len(genes) + ["context_only"] * (len(node_gene_ids) - len(genes)),
        })
        for relation, (edge_index, _) in graphs.items():
            context_table[f"{relation}_messages_received"] = torch.bincount(
                edge_index[1], minlength=len(node_gene_ids)
            ).numpy()
        context_table.to_csv(output_dir / "graph_node_manifest.csv", index=False)
    (output_dir / "data_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({key: audit[key] for key in ("target_count", "graph_node_count", "context_only_node_count", "split_counts", "split_chromosomes", "embedding_shape")}), flush=True)
    for relation, stats in graph_audit.items():
        print(f"{relation}: {stats['unique_source_edges_retained']:,} edges, {stats['target_nodes_with_edges']:,} connected targets, {stats['context_nodes_sending_to_targets']:,} non-target neighbors sending to targets; unit weights", flush=True)
    data = StrictTaskData(
        task=species, species=species, gene_ids=node_gene_ids, embeddings=embeddings,
        labels_raw=raw_labels, labels_normalized=(raw_labels - mean) / std,
        indices=indices, graph_views={phase: graphs for phase in indices},
        normalization=normalization,
        split_variant="chromosome_seeded" if split_seed is not None else "chromosome",
    )
    return data, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", choices=("human", "mouse", "all"), default="all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr_patience", type=int, default=5)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--context_mode", choices=("target_only", "all_available_neighbors", "all_graph_neighbors"), default="target_only")
    parser.add_argument("--output_dir", type=Path, default=HERE / "Results_HGNT_NewGraphs_ProteinCoding_seed42")
    parser.add_argument("--audit_only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    args.save_checkpoints = True
    if args.seed != 42:
        raise ValueError("This one-run experiment uses seed 42")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    torch.set_num_threads(4)
    apply_fusion_correction(training)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update({"model_implementation": str(V2 / "train_strict_baselines.py"), "full_batch": True, "data_augmentation": False, "graph_visibility": "full_graph", "edge_weights": "unit"})
    (args.output_dir / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    species_list = ("human", "mouse") if args.species == "all" else (args.species,)
    summary = []
    for species in species_list:
        output = args.output_dir / species / "strict_hgnt"
        result_path = output / f"seed_{args.seed}.json"
        if result_path.exists() and not args.overwrite and not args.audit_only:
            result = json.loads(result_path.read_text())
            print(f"Reusing completed result: {result_path}", flush=True)
        else:
            started = time.perf_counter()
            data, audit = load_task(species, output, context_mode=args.context_mode)
            print(f"Data load/audit: {time.perf_counter() - started:.1f}s", flush=True)
            if args.audit_only:
                continue
            torch.cuda.reset_peak_memory_stats(args.device) if args.device.startswith("cuda") else None
            result = training.train_one(data, "strict_hgnt", args.seed, args, output)
            result.update({"data_audit": audit, "graph_visibility": "full_graph", "target_scope": "nuclear protein_coding", "context_mode": args.context_mode})
            result["training"]["data_augmentation"] = False
            result["graph_contract"].update({
                "edge_confidence_used": False, "model_edge_weights": "unit",
                "test_test_edges": True, "validation_validation_edges": True,
                "validation_test_edges": True, "coexpression": False,
                "homology_purged_nodes_removed_from_graph": False,
                "non_target_gene_context": args.context_mode != "target_only",
            })
            if args.device.startswith("cuda"):
                result["peak_gpu_allocated_gib"] = torch.cuda.max_memory_allocated(args.device) / 1024 ** 3
                result["peak_gpu_reserved_gib"] = torch.cuda.max_memory_reserved(args.device) / 1024 ** 3
            result_path.write_text(json.dumps(result, indent=2) + "\n")
        row = {
            "species": species, "seed": args.seed, **result["metrics"],
            "best_epoch": result["best_epoch"], "epochs_ran": result["epochs_ran"],
            "training_seconds": result["total_seconds"],
            "peak_gpu_allocated_gib": result.get("peak_gpu_allocated_gib"),
            "target_genes": result["data_audit"]["target_count"],
            "context_only_nodes": result["data_audit"].get("context_only_node_count", 0),
        }
        summary.append(row)
        pd.DataFrame(summary).to_csv(args.output_dir / "performance_summary.csv", index=False)
        print(f"Completed {species}: R2={row['r2']:.4f}, Pearson={row['pearson']:.4f}, Spearman={row['spearman']:.4f}, epochs={row['epochs_ran']}", flush=True)
    if summary:
        print(pd.DataFrame(summary).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
