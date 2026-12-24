#!/usr/bin/env python3
"""Build an eight-tissue adult zebrafish target matrix from one Bgee experiment."""

import gzip
import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
FISH = HERE.parent.parent / "new_zebrafish"
EXPERIMENT = "ERP121186"
VALUES = RAW / "Danio_rerio_RNA-Seq_read_counts_TPM.tar.gz"
METADATA = RAW / "Danio_rerio_RNA-Seq_experiments_libraries.tar.gz"


def main():
    with tarfile.open(METADATA, "r:gz") as archive:
        libraries = pd.read_csv(archive.extractfile("Danio_rerio_RNA-Seq_libraries.tsv"), sep="\t", low_memory=False)
    selected = libraries.loc[libraries["Experiment ID"].eq(EXPERIMENT) &
                             libraries["Sex"].eq("male") &
                             libraries["Stage name"].eq("post-juvenile")]
    if len(selected) != 8 or selected["Anatomical entity name"].nunique() != 8:
        raise ValueError("Expected eight distinct adult male tissues")
    library_to_tissue = dict(zip(selected["Library ID"], selected["Anatomical entity name"]))
    with tarfile.open(VALUES, "r:gz") as archive:
        member = archive.extractfile(f"Danio_rerio_RNA-Seq_read_counts_TPM_{EXPERIMENT}.tsv.gz")
        with gzip.GzipFile(fileobj=member) as stream:
            values = pd.read_csv(stream, sep="\t", low_memory=False)
    values = values.loc[values["Library ID"].isin(library_to_tissue)]
    if values.duplicated(["Gene ID", "Library ID"]).any():
        raise ValueError("Duplicate gene/library pair")
    if set(values["Library ID"]) != set(library_to_tissue):
        raise ValueError("Missing selected tissue library")
    targets = pd.read_csv(FISH / "prepared/candidate_labels.tsv", sep="\t",
                          usecols=["gene_id", "chromosome"], dtype=str)
    matrix = values.pivot(index="Gene ID", columns="Library ID", values="TPM")
    ordered_libraries = sorted(library_to_tissue, key=lambda lib: library_to_tissue[lib])
    matrix = matrix.reindex(index=targets.gene_id, columns=ordered_libraries)
    if matrix.isna().any().any() or not np.isfinite(matrix.to_numpy()).all():
        raise ValueError("Incomplete target coverage")
    if (matrix.to_numpy() < 0).any():
        raise ValueError("Negative TPM")
    output = targets.copy()
    for library in ordered_libraries:
        tissue = library_to_tissue[library]
        output[f"log2_tpm_plus_1__{tissue}"] = np.log2(matrix[library].to_numpy() + 1)
    output.to_csv(HERE / "candidate_labels.tsv", sep="\t", index=False)
    audit = {
        "source": "Bgee v15.2 processed bulk RNA-seq; ENA ERP121186",
        "expression_url": "https://www.bgee.org/ftp/current/download/processed_expr_values/rna_seq/Danio_rerio/Danio_rerio_RNA-Seq_read_counts_TPM.tar.gz",
        "metadata_url": "https://www.bgee.org/ftp/current/download/processed_expr_values/rna_seq/Danio_rerio/Danio_rerio_RNA-Seq_experiments_libraries.tar.gz",
        "experiment_url": "https://www.ebi.ac.uk/ena/browser/view/ERP121186",
        "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in (VALUES, METADATA)},
        "label_definition": "Eight separate log2(TPM+1) tissue targets; no cross-tissue averaging",
        "species_assembly": "GRCz11", "targets": len(output),
        "selected_libraries": library_to_tissue,
        "target_overlap": len(output),
    }
    (HERE / "source_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({"targets": len(output), "tissues": library_to_tissue}, indent=2))


if __name__ == "__main__":
    main()
