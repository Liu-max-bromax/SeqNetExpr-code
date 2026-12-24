#!/usr/bin/env python3
"""Build harmonized mean(log2(TPM+1)) labels for all eleven tasks."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from v2_config import (
    CRAYFISH_DIR,
    HUMAN_MOUSE_DIR,
    LABEL_DIR,
    LABEL_FORMULA,
    PLANT_TASKS,
    REPORT_DIR,
)


def fingerprint(path: Path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    size = path.stat().st_size
    with path.open("rb") as handle:
        digest.update(str(size).encode("ascii"))
        digest.update(handle.read(chunk_size))
        handle.seek(max(0, size - chunk_size))
        digest.update(handle.read(chunk_size))
    return {
        "path": str(path),
        "size_bytes": size,
        "fingerprint_mode": "sha256_size_first_last_1MiB",
        "fingerprint": digest.hexdigest(),
    }


def save_task(task, species, tissue, gene_ids, values, metadata):
    gene_ids = pd.Series(gene_ids, dtype="string")
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if len(gene_ids) != len(values):
        raise ValueError(f"{task}: gene/label length mismatch")
    if gene_ids.duplicated().any():
        raise ValueError(f"{task}: duplicate gene IDs")

    frame = pd.DataFrame({"gene_id": gene_ids, "label": values})
    frame = frame[np.isfinite(frame["label"])].reset_index(drop=True)
    frame.to_csv(LABEL_DIR / f"{task}.csv", index=False)

    task_meta = {
        "task": task,
        "species": species,
        "tissue": tissue,
        "label_formula": LABEL_FORMULA,
        "n_genes": len(frame),
        "n_removed_nonfinite": len(values) - len(frame),
        "label_min": float(frame["label"].min()),
        "label_max": float(frame["label"].max()),
        "label_mean": float(frame["label"].mean()),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        **metadata,
    }
    (LABEL_DIR / f"{task}.metadata.json").write_text(
        json.dumps(task_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return task_meta


def build_human_mouse(species):
    path = HUMAN_MOUSE_DIR / f"processed_labels/{species}_labels.pt"
    obj = torch.load(path, map_location="cpu", weights_only=False)
    genes = [str(g) for g in obj["gene_id"]]
    labels = obj["labels"].detach().cpu().numpy().reshape(-1)
    return save_task(
        species,
        species,
        "all",
        genes,
        labels,
        {
            "source_mode": "verified_legacy_cache_import",
            "source": fingerprint(path),
            "source_formula_verified_by": "week1_audit/label_audit.csv",
            "raw_recomputation_status": "pending_exact_per_gene_validation",
        },
    )


def plant_sample_columns(frame):
    metadata = {"gene_id", "MaxTPM", "logMaxTPM", "category", "label"}
    columns = [column for column in frame.columns if column not in metadata]
    if not columns:
        raise ValueError("No plant expression columns found")
    return columns


def build_plant(task, path):
    species, tissue = task.split("_", 1)
    frame = pd.read_csv(path)
    if "gene_id" not in frame.columns:
        frame = frame.rename(columns={frame.columns[0]: "gene_id"})
    sample_columns = plant_sample_columns(frame)
    matrix = frame[sample_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    labels = np.nanmean(np.log2(matrix + 1.0), axis=1)
    return save_task(
        task,
        species,
        tissue,
        frame["gene_id"].astype(str).tolist(),
        labels,
        {
            "source_mode": "recomputed_from_raw_expression_columns",
            "source": fingerprint(path),
            "n_expression_columns": len(sample_columns),
            "expression_columns": sample_columns,
            "legacy_label_column_ignored": "logMaxTPM",
        },
    )


def clean_crayfish_id(value):
    return str(value).replace("gene-", "").replace("rna-", "").split(".")[0].strip()


def build_crayfish():
    expression_path = CRAYFISH_DIR / "gene.tpm.matrix.annot.xls"
    index_path = CRAYFISH_DIR / "processed_tf/gene_id_index.txt"
    target_genes = [line.strip() for line in index_path.read_text().splitlines() if line.strip()]

    header = pd.read_csv(expression_path, sep="\t", nrows=0).columns.tolist()
    sample_columns = header[4:415]
    use_columns = [header[0], *sample_columns]
    frame = pd.read_csv(expression_path, sep="\t", usecols=use_columns, low_memory=False)
    frame["clean_id"] = frame[header[0]].map(clean_crayfish_id)
    numeric = frame[sample_columns].apply(pd.to_numeric, errors="coerce")
    numeric["clean_id"] = frame["clean_id"]
    numeric = numeric.groupby("clean_id", sort=False).mean()

    target_clean = [clean_crayfish_id(gene) for gene in target_genes]
    aligned = numeric.reindex(target_clean)
    labels = np.nanmean(np.log2(aligned.to_numpy(dtype=np.float64) + 1.0), axis=1)
    return save_task(
        "crayfish",
        "crayfish",
        "all",
        target_genes,
        labels,
        {
            "source_mode": "recomputed_from_all_expression_columns_strict_no_coexpression",
            "source": fingerprint(expression_path),
            "index_source": fingerprint(index_path),
            "n_expression_columns": len(sample_columns),
            "expression_columns": sample_columns,
            "coexpression_allowed_in_main_task": False,
        },
    )


def main():
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    summaries = [build_human_mouse("human"), build_human_mouse("mouse"), build_crayfish()]
    summaries.extend(build_plant(task, path) for task, path in PLANT_TASKS.items())
    (REPORT_DIR / "label_build_summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame(summaries).drop(columns=["source"], errors="ignore").to_csv(
        REPORT_DIR / "label_build_summary.csv", index=False
    )
    print(f"Built {len(summaries)} harmonized label tasks in {LABEL_DIR}")


if __name__ == "__main__":
    main()
