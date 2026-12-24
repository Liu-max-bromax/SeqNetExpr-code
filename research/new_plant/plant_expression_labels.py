"""Shared continuous expression target for plant training scripts."""

import numpy as np
import pandas as pd
import os
from pathlib import Path


TARGET_COLUMN = "log2_mean_expression"
METADATA_COLUMNS = {"gene_id", "MaxTPM", "logMaxTPM", "category", "label"}


def resolve_expression_file(original_path, species, tissue):
    """Use independently sourced labels only when explicitly requested."""
    source = os.environ.get("PLANT_EXPRESSION_SOURCE", "original")
    if source == "original":
        return original_path
    if source != "external":
        raise ValueError(f"Unknown PLANT_EXPRESSION_SOURCE: {source}")
    path = Path(__file__).resolve().parent / "external_expression" / "processed" / f"{species}_{tissue}_labels.csv"
    if not path.is_file():
        raise FileNotFoundError(f"External labels not built: {path}")
    return str(path)


def prepare_expression_targets(tpm_df):
    """Return each gene's mean of log2(TPM + 1) across tissue samples."""
    if "gene_id" not in tpm_df.columns:
        raise ValueError("Expression table is missing gene_id")
    if TARGET_COLUMN in tpm_df.columns:
        if set(tpm_df.columns) != {"gene_id", TARGET_COLUMN}:
            raise ValueError("Precomputed labels must contain only gene_id and target")
        targets = pd.to_numeric(tpm_df[TARGET_COLUMN], errors="raise")
        if not np.isfinite(targets).all() or (targets < 0).any():
            raise ValueError("Precomputed labels must be finite and nonnegative")
        return pd.DataFrame({"gene_id": tpm_df["gene_id"], TARGET_COLUMN: targets})
    sample_columns = [col for col in tpm_df.columns if col not in METADATA_COLUMNS]
    if not sample_columns:
        raise ValueError("Expression table has no TPM sample columns")
    samples = tpm_df[sample_columns].apply(pd.to_numeric, errors="raise")
    if (samples.dropna() < 0).any().any():
        raise ValueError("TPM values must be nonnegative")
    targets = np.log2(samples + 1).mean(axis=1)
    return pd.DataFrame({"gene_id": tpm_df["gene_id"], TARGET_COLUMN: targets})
