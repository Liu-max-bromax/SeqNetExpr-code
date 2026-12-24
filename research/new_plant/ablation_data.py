"""Plant data adapter for the unified HG-NT ablation engine."""
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ablation_core import SpeciesBundle, align_tensor_by_gene_id  # noqa: E402
from chromosome_split import is_nuclear_chromosome, normalize_chromosome, parse_gtf_gene_chromosomes  # noqa: E402
from plant_paths import data_path  # noqa: E402
from train_HGNT import (  # noqa: E402
    SPECIES_GTF_MAP,
    load_expression_data,
    load_network,
    load_nt_embeddings,
)


SPECIES = ["zea", "sol", "ara", "sor"]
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
    path = os.path.join("Results_CNN_SSR", "precomputed_sequences", f"{species}_sequences.pt")
    if not os.path.exists(path):
        fallback = data_path(path)
        path = fallback if os.path.exists(fallback) else path
    if not os.path.exists(path):
        raise FileNotFoundError(f"S4 requires the shared 3 kb cache: {path}")
    data = torch.load(path, map_location="cpu", weights_only=False)
    source_ids = data.get("target_genes") or data.get("gene_ids")
    if source_ids is None or "sequences" not in data:
        raise ValueError(f"Unsupported plant sequence cache: {path}")
    return align_tensor_by_gene_id(data["sequences"], source_ids, target_gene_ids)


def load_bundle(species, tissue, require_raw_sequences=False):
    if species not in SPECIES:
        raise ValueError(f"Unknown plant species: {species}")
    if tissue not in {"leaf", "root"}:
        raise ValueError("tissue must be leaf or root")
    embeddings = load_nt_embeddings(species)
    if embeddings is None:
        raise FileNotFoundError(f"NT embeddings are unavailable for {species}")
    gene_ids = [str(gene_id) for gene_id in embeddings["gene_ids"]]
    expr_dict, _ = load_expression_data(species, tissue)
    if expr_dict is None:
        raise FileNotFoundError(f"Expression labels are unavailable for {species} {tissue}")
    labels = torch.tensor([float(expr_dict.get(gene_id, float("nan"))) for gene_id in gene_ids])
    gtf_path = data_path(SPECIES_GTF_MAP[species])
    chrom_map = parse_gtf_gene_chromosomes(gtf_path)
    chromosomes = []
    for gene_id in gene_ids:
        chrom = chrom_map.get(gene_id, chrom_map.get(gene_id.split(".")[0]))
        norm = normalize_chromosome(chrom)
        chromosomes.append(norm if norm and is_nuclear_chromosome(norm, species) else None)
    num_nodes = len(gene_ids)
    networks = {}
    for name in ["ppi", "tf", "gcn"]:
        edge_index = load_network(species, name, num_nodes, gene_ids)
        if edge_index is None:
            raise FileNotFoundError(f"Aligned {name.upper()} network is unavailable for {species}")
        networks[name] = edge_index.long().cpu()
    raw = _load_raw_sequences(species, gene_ids) if require_raw_sequences else None
    bundle = SpeciesBundle(
        species=species,
        tissue=tissue,
        gene_ids=gene_ids,
        nt_features=embeddings["embeddings"].float().cpu(),
        labels=labels.float().cpu(),
        chromosomes=chromosomes,
        networks=networks,
        raw_sequences=raw,
    )
    bundle.validate()
    return bundle

