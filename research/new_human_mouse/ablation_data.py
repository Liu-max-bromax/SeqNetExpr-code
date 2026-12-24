"""Human/mouse data adapter for the unified HG-NT ablation engine."""
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ablation_core import SpeciesBundle, align_tensor_by_gene_id  # noqa: E402
from chromosome_split import (  # noqa: E402
    get_gene_chromosome,
    is_numeric_autosome,
    load_gene_chromosome_map,
    resolve_data_path,
)
from train_HGNT import (  # noqa: E402
    build_expression_tensor,
    load_expression_data,
    load_network,
    load_nt_embeddings,
)


NETWORK_COMBINATIONS = {
    "ppi_tf_gcn": ["ppi", "tf", "gcn"],
    "ppi_tf": ["ppi", "tf"],
    "ppi_gcn": ["ppi", "gcn"],
    "tf_gcn": ["tf", "gcn"],
    "ppi_only": ["ppi"],
    "tf_only": ["tf"],
    "gcn_only": ["gcn"],
}


def _load_raw_sequences(species, target_gene_ids):
    path = resolve_data_path(os.path.join("precomputed_sequences", f"{species}_sequences.pt"))
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"S4 requires {path}. Run sequence_extractor.py for {species} before the DeepCRE ablation."
        )
    data = torch.load(path, map_location="cpu", weights_only=False)
    source_ids = data.get("target_genes") or data.get("gene_ids")
    if source_ids is None or "sequences" not in data:
        raise ValueError(f"Unsupported 3 kb sequence cache: {path}")
    return align_tensor_by_gene_id(data["sequences"], source_ids, target_gene_ids)


def load_bundle(species, require_raw_sequences=False):
    if species not in {"human", "mouse"}:
        raise ValueError("species must be human or mouse")
    embeddings = load_nt_embeddings(species)
    if embeddings is None:
        raise FileNotFoundError(f"NT embeddings are unavailable for {species}")
    gene_ids = [str(gene_id) for gene_id in embeddings["gene_ids"]]
    expr_dict, _ = load_expression_data(species)
    if expr_dict is None:
        raise FileNotFoundError(f"Labels are unavailable for {species}")
    labels = build_expression_tensor(gene_ids, expr_dict)
    chrom_map = load_gene_chromosome_map(species)
    chromosomes = []
    for gene_id in gene_ids:
        chrom = get_gene_chromosome(gene_id, chrom_map)
        chromosomes.append(chrom if chrom is not None and is_numeric_autosome(chrom, species) else None)
    num_nodes = len(gene_ids)
    networks = {name: load_network(species, name, num_nodes).long().cpu() for name in ["ppi", "tf", "gcn"]}
    raw = _load_raw_sequences(species, gene_ids) if require_raw_sequences else None
    bundle = SpeciesBundle(
        species=species,
        gene_ids=gene_ids,
        nt_features=embeddings["embeddings"].float().cpu(),
        labels=labels.float().cpu(),
        chromosomes=chromosomes,
        networks=networks,
        raw_sequences=raw,
    )
    bundle.validate()
    return bundle

