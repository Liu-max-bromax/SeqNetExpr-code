#!/usr/bin/env python3
"""Build an independent CD-cohort label set on the frozen crayfish targets."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ALL = HERE.parents[1]
SOURCE = ALL.parent / "gene.tpm.matrix.annot.xls"
OLD_LABELS = ALL / "cross_species_v2/labels/crayfish.csv"
COORDINATES = ALL / "cross_species_v2/reports/crayfish_refseq_audit/matched_task_gene_coordinates.tsv"
OLD_SPLITS = ALL / "new_crayfish/Results_RefSeq_ProteinCoding_Harmonized"
OUTPUT = HERE / "labels.csv"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    header = pd.read_csv(SOURCE, sep="\t", nrows=0).columns.tolist()
    samples = [column for column in header if re.fullmatch(r"CD\d{3}[FM]", column)]
    if len(samples) != 50 or len(set(samples)) != 50:
        raise ValueError(f"Expected 50 distinct CD expression columns, found {len(samples)}")
    source = pd.read_csv(SOURCE, sep="\t", usecols=["Gene ID", *samples], low_memory=False)
    if source["Gene ID"].duplicated().any():
        raise ValueError("Duplicate raw gene IDs")
    coordinates = pd.read_csv(COORDINATES, sep="\t", dtype={"gene_id": str, "chromosome": str})
    old = pd.read_csv(OLD_LABELS, dtype={"gene_id": str})
    if coordinates.gene_id.duplicated().any() or old.gene_id.duplicated().any():
        raise ValueError("Duplicate target IDs")
    target = coordinates.loc[
        coordinates.biotype.eq("protein_coding") & coordinates.chromosome.str.fullmatch(r"\d+")
    ].merge(old, on="gene_id", how="inner", validate="one_to_one")
    if len(target) != 36167:
        raise ValueError(f"Frozen target count changed: {len(target)}")
    joined = target[["gene_id", "label"]].merge(
        source, left_on="gene_id", right_on="Gene ID", how="left", validate="one_to_one",
        sort=False, indicator=True,
    )
    if not joined["_merge"].eq("both").all() or joined.gene_id.tolist() != target.gene_id.tolist():
        raise ValueError("CD matrix does not cover the frozen targets in order")
    values = joined[samples].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("CD TPM contains missing, nonfinite or negative target values")
    labels = np.log2(values + 1.0).mean(axis=1)
    output = pd.DataFrame({"gene_id": target.gene_id, "label": labels})
    for seed in (42, 456, 1024):
        previous = pd.read_csv(OLD_SPLITS / f"split_seed_{seed}.csv", dtype={"gene_id": str})
        if previous.gene_id.tolist() != output.gene_id.tolist():
            raise ValueError(f"Old seed {seed} target order differs")
    HERE.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUTPUT, index=False)
    audit = {
        "source": str(SOURCE), "source_sha256": sha256(SOURCE),
        "label_formula": "mean(log2(TPM+1)) across 50 CD columns",
        "sample_columns": samples, "target_count": len(output),
        "target_ids_exactly_match_old_task": True,
        "same_target_order_as_old_splits": [42, 456, 1024],
        "all_zero_target_genes": int((values == 0).all(axis=1).sum()),
        "old_new_label_pearson": float(np.corrcoef(joined.label, labels)[0, 1]),
        "new_label_quantiles": dict(zip(
            ("min", "p25", "median", "p75", "p90", "p99", "max"),
            map(float, np.percentile(labels, [0, 25, 50, 75, 90, 99, 100])),
        )),
        "sample_metadata_status": "CD tissue and study provenance pending confirmation",
    }
    (HERE / "label_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in audit.items()
                      if key != "sample_columns"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
