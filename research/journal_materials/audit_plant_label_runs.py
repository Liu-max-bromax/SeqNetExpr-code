#!/usr/bin/env python3
"""Audit three-seed core baseline coverage for both four-plant label sources."""

import json
from pathlib import Path

import pandas as pd


ALL = Path(__file__).resolve().parent.parent
PLANT = ALL / "new_plant"
SEEDS = (42, 456, 1024)
SPECIES = ("zea", "sol", "ara", "sor")
TISSUES = ("leaf", "root")
SOURCES = {
    "DeepCRE supplemental mean-log label": (PLANT / "Results_LabelMeanLog2", PLANT / "ml_results_plant"),
    "independent external TPM label": (PLANT / "Results_ExternalTPM", PLANT / "Results_ExternalTPM/ML"),
}


def metric_path(root, species, tissue, seed, model):
    tag = f"{species}_{tissue}_chromchromosome_split_test_seed{seed}_metrics.json"
    if model in ("DeepCRE", "PlantCRE"):
        return root / model / "predictions" / tag
    if model == "DeepCBA":
        return root / model / "logs" / f"{species}_{tissue}_chromchromosome_split_test_deepcba_all_seed{seed}.json"
    return root / "HGNT_Agro_GATv2_Dropout10" / species / tissue / f"seed_{seed}/result.json"


def main():
    rows = []
    mismatches = []
    for source, (root, ml_dir) in SOURCES.items():
        ml = pd.read_csv(ml_dir / "all_ml_results_three_seeds.csv")
        for species in SPECIES:
            for tissue in TISSUES:
                for seed in SEEDS:
                    counts = []
                    for model in ("random_forest", "svm", "ridge", "lightgbm", "xgboost"):
                        matches = ml.loc[ml.species.eq(species) & ml.tissue.eq(tissue) &
                                         ml.seed.eq(seed) & ml.model_type.eq(model)]
                        present = len(matches) == 1
                        if present:
                            counts.append(int(matches.iloc[0].test_size))
                        rows.append({"source": source, "species": species, "tissue": tissue,
                                     "seed": seed, "model": model, "present": present,
                                     "test_genes": counts[-1] if present else None})
                    for model in ("DeepCRE", "PlantCRE", "DeepCBA", "HGNT"):
                        path = metric_path(root, species, tissue, seed, model)
                        present = path.exists()
                        n = None
                        if present:
                            result = json.loads(path.read_text())
                            metric = result.get("metrics", result)
                            n = int(metric["num_samples"])
                            counts.append(n)
                        rows.append({"source": source, "species": species, "tissue": tissue,
                                     "seed": seed, "model": model, "present": present,
                                     "test_genes": n})
                    if len(set(counts)) > 1:
                        mismatches.append((source, species, tissue, seed, sorted(set(counts))))
    frame = pd.DataFrame(rows)
    target = Path(__file__).resolve().parent / "plant_two_label_coverage.csv"
    frame.to_csv(target, index=False)
    summary = frame.groupby(["source", "model"]).present.agg(["sum", "count"])
    print(summary.to_string())
    print(f"Test-count mismatches: {len(mismatches)}")
    for mismatch in mismatches:
        print("  ", mismatch)
    if not frame.present.all():
        print("Missing core runs:", frame.loc[~frame.present].to_string(index=False))


if __name__ == "__main__":
    main()
