"""Corrected strict loader entry point separating chromosome codes from homology activity."""

import pandas as pd
import torch

import strict_data as base
from strict_data import StrictTaskData, TASKS, canonical_id, species_for_task
from v2_config import GRAPH_DIR, SPLIT_DIR


def load_graph_views(species, ordered_gene_ids, selected_split_by_gene, retained_gene_ids):
    del selected_split_by_gene
    graphs = {phase: {} for phase in ("train", "val", "test")}
    path = SPLIT_DIR / f"{species}.csv"
    if not path.exists():
        path = SPLIT_DIR / f"{species}_leaf.csv"
    chromosome_split = pd.read_csv(path, dtype={"gene_id": str, "split": str})
    chromosome_split["gene_id"] = chromosome_split["gene_id"].map(
        lambda gene: canonical_id(gene, species)
    )
    split_by_gene = dict(zip(chromosome_split["gene_id"], chromosome_split["split"]))
    split_code = {"train": 0, "val": 1, "test": 2}
    expected = torch.tensor(
        [split_code[split_by_gene[gene]] for gene in ordered_gene_ids], dtype=torch.int8
    )
    active = torch.tensor([gene in retained_gene_ids for gene in ordered_gene_ids], dtype=torch.bool)

    for relation in ("ppi", "tf"):
        graph_path = GRAPH_DIR / f"{species}_{relation}_views.pt"
        view = torch.load(graph_path, map_location="cpu", weights_only=False)
        view_ids = [canonical_id(gene, species) for gene in view["gene_ids"]]
        if view_ids != ordered_gene_ids:
            raise ValueError(f"{graph_path}: graph node order does not match task embedding order")
        if bool(view.get("contains_expression_derived_edges", True)):
            raise ValueError(f"{graph_path}: expression-derived edges are prohibited")
        if not torch.equal(view["node_split"], expected):
            raise ValueError(f"{graph_path}: graph split codes disagree with chromosome manifest")
        for phase in graphs:
            graphs[phase][relation] = base.filter_view_edges(
                view, relation, phase, active, expected
            )
    return graphs


base.load_graph_views = load_graph_views


def load_task(task, split_variant="chromosome_homology"):
    return base.load_task(task, split_variant)
