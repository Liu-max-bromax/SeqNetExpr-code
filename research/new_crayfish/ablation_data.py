"""Crayfish data adapter for the unified HG-NT ablation engine."""
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ablation_core import SpeciesBundle, align_tensor_by_gene_id  # noqa: E402
from chromosome_filter import load_gene_chromosome_map  # noqa: E402
from train_xr_xiaolongxia import (  # noqa: E402
    EMBEDDING_FILE,
    GCN_PATH,
    INDEX_FILE,
    LABELS_FILE,
    TF_PATH,
    load_expression_data,
    load_gene_index,
    load_network_filtered,
    load_nt_embeddings,
)


NETWORK_COMBINATIONS = {
    "tf_gcn": ["tf", "gcn"],
    "tf_only": ["tf"],
    "gcn_only": ["gcn"],
}


def _load_raw_sequences(target_gene_ids):
    candidates = [
        "processed_sequence/crayfish_sequences.pt",
        "../crayfish/processed_sequence/crayfish_sequences.pt",
    ]
    path = next((candidate for candidate in candidates if os.path.exists(candidate)), None)
    if path is None:
        raise FileNotFoundError("S4 requires processed_sequence/crayfish_sequences.pt")
    data = torch.load(path, map_location="cpu", weights_only=False)
    source_ids = data.get("target_genes") or data.get("gene_ids")
    if source_ids is None or "sequences" not in data:
        raise ValueError(f"Unsupported crayfish sequence cache: {path}")
    return align_tensor_by_gene_id(data["sequences"], source_ids, target_gene_ids)


def load_bundle(require_raw_sequences=False):
    index_gene_ids, _ = load_gene_index(INDEX_FILE)
    embeddings = load_nt_embeddings(EMBEDDING_FILE)
    if index_gene_ids is None or embeddings is None:
        raise FileNotFoundError("Crayfish index or NT embeddings are unavailable")
    embed_index = {str(gene_id): idx for idx, gene_id in enumerate(embeddings["gene_ids"])}
    chrom_map = load_gene_chromosome_map("../crayfish/anno.summary.xls")
    gene_ids = [
        str(gene_id) for gene_id in index_gene_ids
        if str(gene_id) in embed_index and str(chrom_map.get(str(gene_id), "")).startswith("chr")
        and str(chrom_map.get(str(gene_id), ""))[3:].isdigit()
    ]
    if not gene_ids:
        raise ValueError("No numeric-chromosome crayfish genes remain after alignment")
    order = torch.tensor([embed_index[gene_id] for gene_id in gene_ids], dtype=torch.long)
    nt_features = embeddings["embeddings"].index_select(0, order).float().cpu()
    labels, _ = load_expression_data(LABELS_FILE, gene_ids)
    valid_gene_to_idx = {gene_id: idx for idx, gene_id in enumerate(gene_ids)}
    tf_edges = load_network_filtered(TF_PATH, valid_gene_to_idx, "TF")
    gcn_edges = load_network_filtered(GCN_PATH, valid_gene_to_idx, "GCN")
    networks = {
        "tf": tf_edges.long().cpu() if tf_edges is not None else torch.zeros((2, 0), dtype=torch.long),
        "gcn": gcn_edges.long().cpu() if gcn_edges is not None else torch.zeros((2, 0), dtype=torch.long),
    }
    raw = _load_raw_sequences(gene_ids) if require_raw_sequences else None
    bundle = SpeciesBundle(
        species="crayfish",
        gene_ids=gene_ids,
        nt_features=nt_features,
        labels=labels.float().cpu(),
        chromosomes=[str(chrom_map[gene_id])[3:] for gene_id in gene_ids],
        networks=networks,
        raw_sequences=raw,
    )
    bundle.validate()
    return bundle

