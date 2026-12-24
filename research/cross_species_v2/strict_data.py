"""Unified, leakage-guarded data loader for week-3 strict baselines."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch

from v2_config import GRAPH_DIR, LABEL_DIR, SPLIT_DIR, V2_DIR


HOMOLOGY_SPLIT_DIR = V2_DIR / "splits_homology"
NORMALIZATION_DIR = V2_DIR / "normalization"
NEW_HUMAN_MOUSE = V2_DIR.parent / "new_human_mouse"
NEW_PLANT = V2_DIR.parent / "new_plant"
FEATURE_DIR = V2_DIR / "features"

TASKS = (
    "human", "mouse",
    "zea_leaf", "zea_root", "sol_leaf", "sol_root",
    "ara_leaf", "ara_root", "sor_leaf", "sor_root",
)


@dataclass
class StrictTaskData:
    task: str
    species: str
    gene_ids: list[str]
    embeddings: torch.Tensor
    labels_raw: torch.Tensor
    labels_normalized: torch.Tensor
    indices: dict[str, torch.Tensor]
    graph_views: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]]
    normalization: dict
    split_variant: str


def species_for_task(task):
    return task.split("_", 1)[0]


def canonical_id(gene_id, species):
    gene_id = str(gene_id)
    return gene_id.split(".")[0] if species in {"human", "mouse"} else gene_id


def embedding_path(species):
    if species == "human":
        return FEATURE_DIR / "human_nt_embeddings_v2.pt"
    if species == "mouse":
        return NEW_HUMAN_MOUSE / "processed_features/mouse_nt_embeddings.pt"
    return NEW_PLANT / f"Results_Plant_AgroNT/embeddings/{species}_agro_embeddings.pt"


def load_aligned_embeddings(species, target_gene_ids):
    path = embedding_path(species)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {species} embedding cache: {path}. "
            "Run extract_human_nt_embeddings_v2.py for the canonical human dataset."
        )
    data = torch.load(path, map_location="cpu", weights_only=False)
    matrix = data["x"].float()
    raw_ids = data.get("gene_ids", data.get("target_genes"))
    if raw_ids is None or len(raw_ids) != matrix.shape[0]:
        raise ValueError(f"{path}: embedding gene IDs are missing or misaligned")
    index = {}
    for row, raw_gene in enumerate(raw_ids):
        gene = canonical_id(raw_gene, species)
        if gene in index:
            raise ValueError(f"{path}: duplicate canonical embedding ID {gene}")
        index[gene] = row
    missing = [gene for gene in target_gene_ids if gene not in index]
    if missing:
        raise ValueError(f"{species}: {len(missing)} task genes lack embeddings; examples={missing[:5]}")
    rows = torch.tensor([index[gene] for gene in target_gene_ids], dtype=torch.long)
    return matrix[rows].contiguous(), path


def split_manifest(task, split_variant):
    if split_variant == "chromosome_homology":
        path = HOMOLOGY_SPLIT_DIR / f"{task}.csv"
    elif split_variant == "chromosome":
        path = SPLIT_DIR / f"{task}.csv"
    else:
        raise ValueError(f"Unknown split variant: {split_variant}")
    if not path.exists():
        raise FileNotFoundError(path)
    return path, pd.read_csv(path, dtype={"gene_id": str, "split": str})


def normalization(task, split_variant):
    path = NORMALIZATION_DIR / f"{task}.{split_variant}.json"
    return pd.read_json(path, typ="series").to_dict()


def filter_view_edges(view, relation, phase, active, expected_split):
    mask_name = {
        "train": "train_induced_mask",
        "val": "val_inductive_mask",
        "test": "test_inductive_mask",
    }[phase]
    edge_index = view["edge_index"][:, view[mask_name]]
    edge_weight = view["edge_weight"][view[mask_name]].float()
    keep = active[edge_index[0]] & active[edge_index[1]]
    edge_index = edge_index[:, keep]
    edge_weight = edge_weight[keep]

    source_split = expected_split[edge_index[0]]
    target_split = expected_split[edge_index[1]]
    if phase == "train":
        if edge_index.numel() and not bool(((source_split == 0) & (target_split == 0)).all()):
            raise ValueError(f"{relation}: forbidden non-train edge in training view")
    elif view["directed"]:
        allowed_target = 1 if phase == "val" else 2
        legal = ((source_split == 0) & (target_split == 0)) | (
            (source_split == 0) & (target_split == allowed_target)
        )
        if edge_index.numel() and not bool(legal.all()):
            raise ValueError(f"{relation}: forbidden directed edge in {phase} view")
    else:
        allowed = 1 if phase == "val" else 2
        legal = ((source_split == 0) & (target_split == 0)) | (
            ((source_split == 0) & (target_split == allowed)) |
            ((source_split == allowed) & (target_split == 0))
        )
        if edge_index.numel() and not bool(legal.all()):
            raise ValueError(f"{relation}: forbidden undirected edge in {phase} view")

    if not view["directed"] and edge_index.numel():
        reverse = edge_index.flip(0)
        edge_index = torch.cat((edge_index, reverse), dim=1)
        edge_weight = torch.cat((edge_weight, edge_weight), dim=0)
    return edge_index.contiguous(), edge_weight.contiguous()


def load_graph_views(species, ordered_gene_ids, split_by_gene, retained_gene_ids):
    graphs = {phase: {} for phase in ("train", "val", "test")}
    expected_code = torch.full((len(ordered_gene_ids),), -1, dtype=torch.int8)
    code = {"train": 0, "val": 1, "test": 2}
    for index, gene in enumerate(ordered_gene_ids):
        if gene in split_by_gene:
            expected_code[index] = code[split_by_gene[gene]]
    active = torch.tensor([gene in retained_gene_ids for gene in ordered_gene_ids], dtype=torch.bool)

    for relation in ("ppi", "tf"):
        path = GRAPH_DIR / f"{species}_{relation}_views.pt"
        view = torch.load(path, map_location="cpu", weights_only=False)
        view_ids = [canonical_id(gene, species) for gene in view["gene_ids"]]
        if view_ids != ordered_gene_ids:
            raise ValueError(f"{path}: graph node order does not match task embedding order")
        if bool(view.get("contains_expression_derived_edges", True)):
            raise ValueError(f"{path}: expression-derived edges are prohibited")
        if not torch.equal(view["node_split"], expected_code):
            raise ValueError(f"{path}: graph split codes disagree with fixed chromosome manifest")
        for phase in graphs:
            graphs[phase][relation] = filter_view_edges(
                view, relation, phase, active, expected_code
            )
    return graphs


def load_task(task, split_variant="chromosome_homology"):
    if task not in TASKS:
        raise ValueError(f"Unsupported strict task: {task}")
    species = species_for_task(task)
    base_split = pd.read_csv(SPLIT_DIR / f"{task}.csv", dtype={"gene_id": str, "split": str})
    base_split["gene_id"] = base_split["gene_id"].map(lambda gene: canonical_id(gene, species))
    ordered_gene_ids = base_split["gene_id"].tolist()
    if len(set(ordered_gene_ids)) != len(ordered_gene_ids):
        raise ValueError(f"{task}: duplicate canonical gene IDs")

    selected_path, selected = split_manifest(task, split_variant)
    selected["gene_id"] = selected["gene_id"].map(lambda gene: canonical_id(gene, species))
    retained = set(selected["gene_id"])
    split_by_gene = dict(zip(selected["gene_id"], selected["split"]))
    if not retained <= set(ordered_gene_ids):
        raise ValueError(f"{task}: strict split is not a subset of chromosome split")

    labels = pd.read_csv(LABEL_DIR / f"{task}.csv", dtype={"gene_id": str})
    labels["gene_id"] = labels["gene_id"].map(lambda gene: canonical_id(gene, species))
    label_map = dict(zip(labels["gene_id"], labels["label"]))
    missing_labels = retained - set(label_map)
    if missing_labels:
        raise ValueError(f"{task}: {len(missing_labels)} retained genes lack labels")
    labels_raw = torch.tensor([label_map[gene] for gene in ordered_gene_ids], dtype=torch.float32)

    stats = normalization(task, split_variant)
    labels_normalized = (labels_raw - float(stats["train_mean"])) / float(stats["train_std"])
    indices = {
        phase: torch.tensor(
            [index for index, gene in enumerate(ordered_gene_ids) if split_by_gene.get(gene) == phase],
            dtype=torch.long,
        )
        for phase in ("train", "val", "test")
    }
    if any(index.numel() == 0 for index in indices.values()):
        raise ValueError(f"{task}: an empty split was produced")

    embeddings, feature_path = load_aligned_embeddings(species, ordered_gene_ids)
    graphs = load_graph_views(species, ordered_gene_ids, split_by_gene, retained)
    stats.update({
        "feature_path": str(feature_path),
        "selected_split_path": str(selected_path),
        "n_all_nodes": len(ordered_gene_ids),
        "n_retained_nodes": len(retained),
    })
    return StrictTaskData(
        task=task,
        species=species,
        gene_ids=ordered_gene_ids,
        embeddings=embeddings,
        labels_raw=labels_raw,
        labels_normalized=labels_normalized,
        indices=indices,
        graph_views=graphs,
        normalization=stats,
        split_variant=split_variant,
    )
