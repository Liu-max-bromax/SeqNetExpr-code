#!/usr/bin/env python3
"""Rebuild canonical human/mouse labels and strict graphs without ID-version loss."""

import gzip
import json
import re
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch

from build_labels import fingerprint
from v2_config import LEGACY_GRAPH_DIR, HUMAN_MOUSE_DIR, LABEL_DIR, LABEL_FORMULA, REPORT_DIR


# Historical rebuild retained for reproducibility; final caches are provenance-locked.
GRAPH_DIR = LEGACY_GRAPH_DIR


CONFIG = {
    "human": {
        "taxid": "9606",
        "expression": "GTEx_Analysis_2025-08-22_v11_RNASeQCv2.4.3_gene_tpm.gct.gz",
        "mart": "mart_export_human.txt",
        "tf_sources": ["tp_data/human.source", "tp_data/ENCODE"],
        "node_map": "tp_data/human.node",
    },
    "mouse": {
        "taxid": "10090",
        "expression": "E-GEOD-70484-query-results.tpmss.tsv",
        "mart": "mart_export_mouse.txt",
        "tf_sources": ["tp_data/mouse.source"],
        "node_map": "tp_data/mouse.node",
    },
}


def clean_id(value):
    if pd.isna(value) or str(value).lower() == "nan":
        return ""
    value = str(value).strip().upper()
    if re.match(r"^\d+\.", value):
        value = value.split(".", 1)[1]
    return value.split(".")[0]


def human_labels(path):
    rows = []
    with gzip.open(path, "rt") as handle:
        version = next(handle).strip()
        dimensions = next(handle).strip()
        columns = next(handle).rstrip("\n").split("\t")
        n_samples = len(columns) - 2
        for line_number, line in enumerate(handle, start=4):
            first = line.find("\t")
            second = line.find("\t", first + 1)
            gene = clean_id(line[:first])
            values = np.fromstring(line[second + 1 :], sep="\t", dtype=np.float64)
            if values.size != n_samples:
                raise ValueError(f"Human row {line_number}: expected {n_samples}, got {values.size}")
            rows.append((gene, float(np.log2(values + 1.0).mean())))
    return pd.DataFrame(rows, columns=["gene_id", "label"]), {
        "n_expression_columns": n_samples,
        "gct_version": version,
        "gct_dimensions": dimensions,
        "missing_value_policy": "GTEx matrix is complete; ordinary mean over all samples",
    }


def mouse_labels(path):
    source = pd.read_csv(path, sep="\t", comment="#")
    values = source.iloc[:, 2:].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    labels = np.nanmean(np.log2(values + 1.0), axis=1)
    frame = pd.DataFrame({"gene_id": source.iloc[:, 0].map(clean_id), "label": labels})
    return frame, {
        "n_expression_columns": values.shape[1],
        "missing_value_policy": "ignore unavailable samples with nanmean; never replace partial observations with zero",
        "n_missing_values": int(np.isnan(values).sum()),
        "n_genes_with_missing_samples": int(np.isnan(values).any(axis=1).sum()),
    }


def save_labels(species, cfg):
    path = HUMAN_MOUSE_DIR / cfg["expression"]
    frame, details = human_labels(path) if species == "human" else mouse_labels(path)
    if frame["gene_id"].duplicated().any():
        raise ValueError(f"{species}: duplicate canonical gene IDs")
    frame = frame[np.isfinite(frame["label"])].reset_index(drop=True)
    frame.to_csv(LABEL_DIR / f"{species}.csv", index=False)
    metadata = {
        "task": species,
        "species": species,
        "tissue": "all",
        "label_formula": LABEL_FORMULA,
        "canonical_gene_id": "Ensembl stable gene ID without annotation version",
        "source_mode": "recomputed_from_complete_raw_expression_gene_set",
        "source": fingerprint(path),
        "n_genes": len(frame),
        "n_removed_nonfinite": 0,
        "label_min": float(frame["label"].min()),
        "label_max": float(frame["label"].max()),
        "label_mean": float(frame["label"].mean()),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        **details,
    }
    (LABEL_DIR / f"{species}.metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return frame, metadata


def protein_gene_map(mart_path):
    mart = pd.read_csv(mart_path, sep="\t")
    proteins = {}
    entrez = {}
    for _, row in mart.iterrows():
        gene = clean_id(row.get("Gene stable ID"))
        if not gene:
            continue
        for column in ("STRING ID", "Protein stable ID"):
            protein = clean_id(row.get(column))
            if protein:
                proteins[protein] = gene
        entrez_id = str(row.get("NCBI gene (formerly Entrezgene) ID", "")).split(".")[0]
        if entrez_id and entrez_id.upper() != "NAN":
            entrez[entrez_id] = gene
    return proteins, entrez


def save_graph(species, relation, genes, weights, directed, source, confidence_status, parameters):
    ordered = sorted(weights)
    payload = {
        "edge_index": torch.tensor(ordered, dtype=torch.long).t().contiguous(),
        "edge_weight": torch.tensor([weights[edge] for edge in ordered], dtype=torch.float32),
        "gene_ids": genes,
        "species": species,
        "relation": relation,
        "directed": directed,
        "source": source,
        "source_version": "STRING v12.0" if relation == "ppi" else "external TF-target source",
        "construction_parameters": parameters,
        "confidence_status": confidence_status,
        "contains_coexpression_edges": False,
        "canonical_gene_id": "Ensembl stable gene ID without annotation version",
    }
    output = GRAPH_DIR / f"{species}_{relation}_strict.pt"
    torch.save(payload, output)
    return len(ordered), output


def build_ppi(species, cfg, genes, protein_to_gene):
    index = {gene: i for i, gene in enumerate(genes)}
    links = HUMAN_MOUSE_DIR / f"{cfg['taxid']}.protein.links.v12.0.min700.onlyAB.txt.gz"
    weights = {}
    with gzip.open(links, "rt") as handle:
        next(handle)
        for line in handle:
            p1, p2, score = line.split()
            g1, g2 = protein_to_gene.get(clean_id(p1)), protein_to_gene.get(clean_id(p2))
            if g1 not in index or g2 not in index or g1 == g2:
                continue
            i, j = index[g1], index[g2]
            pair = (i, j) if i < j else (j, i)
            weights[pair] = max(weights.get(pair, 0.0), float(score) / 1000.0)
    return save_graph(
        species, "ppi", genes, weights, False, [str(links), str(HUMAN_MOUSE_DIR / cfg["mart"])],
        "STRING combined_score normalized to [0,1]",
        {"minimum_combined_score": 700, "self_loops_removed": True, "duplicates": "maximum score"},
    )


def is_gene_symbol(symbol):
    return not any(token in str(symbol).upper() for token in ("MIR", "LET", "SNOR", "SNOA", "RNA", "MIRNA"))


def build_tf(species, cfg, genes, entrez_to_gene):
    index = {gene: i for i, gene in enumerate(genes)}
    bad_entrez = set()
    node_path = HUMAN_MOUSE_DIR / cfg["node_map"]
    if node_path.exists():
        nodes = pd.read_csv(node_path, sep=r"\s+", engine="python", header=None, on_bad_lines="skip")
        for _, row in nodes.iterrows():
            if len(row) >= 2 and not is_gene_symbol(row.iloc[1]):
                bad_entrez.add(str(row.iloc[0]))
    weights = {}
    sources = []
    for relative in cfg["tf_sources"]:
        path = HUMAN_MOUSE_DIR / relative
        if not path.exists():
            continue
        sources.append(str(path))
        with path.open() as handle:
            for line in handle:
                parts = line.split()
                if len(parts) < 2:
                    continue
                e1, e2 = (parts[1], parts[3]) if len(parts) >= 4 else (parts[0], parts[1])
                if e1 in bad_entrez or e2 in bad_entrez:
                    continue
                g1, g2 = entrez_to_gene.get(e1), entrez_to_gene.get(e2)
                if g1 in index and g2 in index and g1 != g2:
                    weights[(index[g1], index[g2])] = 1.0
    sources.extend([str(HUMAN_MOUSE_DIR / cfg["mart"]), str(node_path)])
    return save_graph(
        species, "tf", genes, weights, True, sources,
        "source has no calibrated confidence; unit weights are placeholders",
        {"self_loops_removed": True, "duplicates": "removed", "non_gene_node_filter": True},
    )


def main():
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    summaries = []
    for species, cfg in CONFIG.items():
        print(f"[{species}] rebuilding canonical labels", flush=True)
        labels, metadata = save_labels(species, cfg)
        genes = labels["gene_id"].tolist()
        proteins, entrez = protein_gene_map(HUMAN_MOUSE_DIR / cfg["mart"])
        ppi_edges, ppi_path = build_ppi(species, cfg, genes, proteins)
        tf_edges, tf_path = build_tf(species, cfg, genes, entrez)
        summaries.append({
            "species": species,
            "n_labels": len(labels),
            "n_expression_columns": metadata["n_expression_columns"],
            "ppi_edges": ppi_edges,
            "tf_edges": tf_edges,
            "ppi_output": str(ppi_path),
            "tf_output": str(tf_path),
        })
    pd.DataFrame(summaries).to_csv(REPORT_DIR / "human_mouse_canonical_rebuild.csv", index=False)
    (REPORT_DIR / "human_mouse_canonical_rebuild.json").write_text(json.dumps(summaries, indent=2) + "\n")
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__ == "__main__":
    main()
