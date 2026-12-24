"""Build independent plant expression labels from cited public TPM studies."""

import argparse
import hashlib
import io
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "ebi_raw"
OUTPUT = ROOT / "processed"
OLD = ROOT.parent / "tpm_counts"

SOURCES = {
    "zea_leaf": ("zea_counts.csv", "E-MTAB-8628", "g8"),
    "zea_root": ("zea_root_counts.csv", "E-MTAB-8628", "g9"),
    "ara_leaf": ("arabidopsis_counts.csv", "E-GEOD-38612", "g3"),
    "ara_root": ("arabidopsis_root_counts.csv", "E-GEOD-38612", "g4"),
    "sor_leaf": ("sbicolor_counts.csv", "E-MTAB-4400", "g6"),
    "sor_root": ("sbicolor_root_counts.csv", "E-MTAB-5956", "g9"),
}


def atlas_group_median(value):
    """Atlas cell: min, lower quartile, median, upper quartile, max."""
    parts = str(value).split(",")
    if len(parts) != 5:
        raise ValueError(f"Expected five Atlas summary values, got {value!r}")
    median = float(parts[2])
    if not np.isfinite(median) or median < 0:
        raise ValueError(f"Invalid TPM median: {value!r}")
    return median


def old_gene_ids(filename):
    frame = pd.read_csv(OLD / filename)
    if frame.gene_id.duplicated().any():
        raise ValueError(f"Duplicate target gene IDs: {filename}")
    runs = set(frame.columns) - {"gene_id", "MaxTPM", "logMaxTPM", "category", "label"}
    return frame.gene_id.astype(str), runs


def atlas_labels(filename, experiment, group):
    genes, old_runs = old_gene_ids(filename)
    config = ET.parse(RAW / f"{experiment}-configuration.xml")
    matches = [g for g in config.findall(".//assay_group") if g.get("id") == group]
    if len(matches) != 1:
        raise ValueError(f"Missing or ambiguous Atlas group: {experiment} {group}")
    label = matches[0].get("label")
    runs = [assay.text for assay in matches[0].findall("assay")]
    overlap = sorted(set(runs) & old_runs)
    if overlap:
        raise ValueError(f"Old samples reused by {experiment} {group}: {overlap}")
    table = pd.read_csv(RAW / f"{experiment}-tpms.tsv", sep="\t", usecols=["GeneID", group], dtype=str)
    if table.GeneID.duplicated().any():
        raise ValueError(f"Duplicate Atlas gene IDs: {experiment}")
    values = table[group].map(atlas_group_median)
    lookup = pd.Series(np.log2(values.to_numpy() + 1), index=table.GeneID)
    targets = genes.map(lookup)
    return pd.DataFrame({"gene_id": genes[targets.notna()], "log2_mean_expression": targets.dropna()}), {
        "source": f"https://www.ebi.ac.uk/gxa/experiments/{experiment}",
        "experiment": experiment,
        "group": group,
        "group_label": label,
        "assay_ids": runs,
        "old_assay_overlap": overlap,
        "label_formula": "log2(Atlas group median TPM + 1)",
        "target_gene_count": len(genes),
        "matched_gene_count": int(targets.notna().sum()),
    }, genes[targets.isna()]


def tomato_labels(tissue):
    filename = "solanum_counts.csv" if tissue == "leaf" else "solanum_root_counts.csv"
    genes, old_runs = old_gene_ids(filename)
    path = RAW / "tomato_Canales2020_supplement2.zip"
    with zipfile.ZipFile(path) as archive:
        sheet = "leaves" if tissue == "leaf" else "roots"
        table = pd.read_excel(io.BytesIO(archive.read("Table S1.xlsx")), sheet_name=sheet)
    sample_cols = [col for col in table if re.fullmatch(r"control_2weeks_replicate[1-3]", col)]
    if len(sample_cols) != 3:
        raise ValueError(f"Expected three tomato untreated controls, found {sample_cols}")
    run_manifest = RAW / "PRJNA629977_read_runs_with_alias.tsv"
    run_table = pd.read_csv(run_manifest, sep="\t")
    study_runs = set(run_table["run_accession"].astype(str))
    if set(run_table["study_accession"]) != {"PRJNA629977"} or len(study_runs) != len(run_table):
        raise ValueError("Invalid Canales 2020 run manifest")
    prefix = "leaves" if tissue == "leaf" else "roots"
    selected_runs = {}
    for sample in sample_cols:
        replicate = re.fullmatch(r"control_2weeks_replicate([1-3])", sample).group(1)
        alias = f"{prefix}_S_w2_R{replicate}"
        selected = run_table.loc[run_table.sample_alias.eq(alias)]
        if len(selected) != 1:
            raise ValueError(f"Expected one ENA run for {alias}, found {len(selected)}")
        selected_runs[sample] = {
            "sample_alias": alias,
            "run_accession": selected.iloc[0].run_accession,
            "sample_accession": selected.iloc[0].sample_accession,
        }
    overlap = sorted(study_runs & old_runs)
    if overlap:
        raise ValueError(f"Canales 2020 reuses old tomato runs: {overlap}")
    # ITAG3.20 transcript names add one isoform suffix to the current gene ID.
    table["gene_id"] = table["ID"].astype(str).str.replace(r"\.\d+$", "", regex=True)
    if table.gene_id.duplicated().any():
        raise ValueError("Transcript-to-gene mapping is not one-to-one")
    values = table[sample_cols].apply(pd.to_numeric, errors="raise")
    if values.isna().any().any() or (values < 0).any().any():
        raise ValueError("Invalid tomato control TPM")
    lookup = pd.Series(np.log2(values + 1).mean(axis=1).to_numpy(), index=table.gene_id)
    targets = genes.map(lookup)
    return pd.DataFrame({"gene_id": genes[targets.notna()], "log2_mean_expression": targets.dropna()}), {
        "source": "https://doi.org/10.1186/s12870-020-02590-2",
        "supplement": "Table S1.xlsx in 12870_2020_2590_MOESM2_ESM.zip",
        "sheet": sheet,
        "samples": sample_cols,
        "study_accession": "PRJNA629977",
        "study_run_manifest": "ebi_raw/PRJNA629977_read_runs_with_alias.tsv",
        "study_run_manifest_sha256": hashlib.sha256(run_manifest.read_bytes()).hexdigest(),
        "study_run_count": len(study_runs),
        "selected_sample_runs": selected_runs,
        "old_assay_overlap": overlap,
        "overlap_audit": "Six supplement controls map uniquely to ENA sample aliases; no study-level run overlap with old expression columns",
        "label_formula": "mean across three untreated two-week controls of log2(TPM + 1)",
        "target_gene_count": len(genes),
        "matched_gene_count": int(targets.notna().sum()),
    }, genes[targets.isna()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, source in SOURCES.items():
        frame, details, missing = atlas_labels(*source)
        frame.to_csv(args.output_dir / f"{name}_labels.csv", index=False)
        missing.to_csv(args.output_dir / f"{name}_unmatched_gene_ids.csv", index=False)
        manifest[name] = details
        print(f"{name}: {details['matched_gene_count']}/{details['target_gene_count']}")
    for tissue in ("leaf", "root"):
        name = f"sol_{tissue}"
        frame, details, missing = tomato_labels(tissue)
        frame.to_csv(args.output_dir / f"{name}_labels.csv", index=False)
        missing.to_csv(args.output_dir / f"{name}_unmatched_gene_ids.csv", index=False)
        manifest[name] = details
        print(f"{name}: {details['matched_gene_count']}/{details['target_gene_count']}")
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
