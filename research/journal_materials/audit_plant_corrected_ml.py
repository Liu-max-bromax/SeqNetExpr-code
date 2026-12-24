"""Check corrected ML test counts against sequence/HGNT counts for both labels."""

from pathlib import Path

import pandas as pd

from audit_plant_label_runs import PLANT, SEEDS, metric_path
import json


HERE = Path(__file__).resolve().parent
SOURCES = {
    "original": PLANT / "Results_LabelMeanLog2",
    "external": PLANT / "Results_ExternalTPM",
}


def main():
    rows = []
    for source, root in SOURCES.items():
        for species in ("sol", "ara"):
            path = HERE / "plant_ml_complete_runs" / f"{source}_{species}" / "all_ml_results_three_seeds.csv"
            if not path.exists():
                raise FileNotFoundError(path)
            ml = pd.read_csv(path)
            for tissue in ("leaf", "root"):
                features = pd.read_csv(
                    HERE / "plant_ml_complete_features" / f"{species}_{tissue}_features.csv",
                    usecols=["gene_id", "Chromosome"], dtype=str)
                if source == "external":
                    labels = pd.read_csv(
                        PLANT / "external_expression/processed" / f"{species}_{tissue}_labels.csv",
                        usecols=["gene_id"], dtype=str)
                    features = features[features.gene_id.isin(set(labels.gene_id))]
                for seed in SEEDS:
                    expected_path = metric_path(root, species, tissue, seed, "HGNT")
                    expected = json.loads(expected_path.read_text())["metrics"]["num_samples"]
                    prediction_path = expected_path.parent / "test_predictions.csv"
                    predicted_ids = pd.read_csv(prediction_path, usecols=["gene_id"], dtype=str).gene_id
                    deep_ids_match = True
                    for method in ("DeepCRE", "PlantCRE", "DeepCBA"):
                        filename = (f"{species}_{tissue}_chromchromosome_split_test_"
                                    + (f"deepcba_all_seed{seed}.csv" if method == "DeepCBA"
                                       else f"seed{seed}_predictions.csv"))
                        other_ids = pd.read_csv(root / method / "predictions" / filename,
                                                usecols=["gene_id"], dtype=str).gene_id
                        deep_ids_match &= (set(other_ids) == set(predicted_ids) and
                                           len(other_ids) == len(predicted_ids))
                    subset = ml.loc[ml.species.eq(species) & ml.tissue.eq(tissue) & ml.seed.eq(seed)]
                    if len(subset) != 5:
                        raise ValueError(f"Incomplete ML methods: {source}/{species}/{tissue}/{seed}")
                    for _, model in subset.iterrows():
                        test_chromosomes = set(str(model.test_chromosomes).split(","))
                        expected_ml_ids = set(features.loc[
                            features.Chromosome.isin(test_chromosomes), "gene_id"])
                        exact_match = (expected_ml_ids == set(predicted_ids) and
                                       len(expected_ml_ids) == len(predicted_ids))
                        rows.append({"source": source, "species": species, "tissue": tissue,
                                     "seed": seed, "model": model.model_type,
                                     "ml_test_genes": int(model.test_size),
                                     "deep_test_genes": int(expected),
                                     "same_count": int(model.test_size) == int(expected),
                                     "same_gene_ids": exact_match,
                                     "all_deep_gene_ids_match": deep_ids_match})
    table = pd.DataFrame(rows)
    table.to_csv(HERE / "plant_corrected_ml_coverage.csv", index=False)
    print(f"Matched test counts: {table.same_count.sum()}/{len(table)}")
    print(f"Matched test gene IDs: {table.same_gene_ids.sum()}/{len(table)}")
    print(f"Matched deep-model gene IDs: {table.all_deep_gene_ids_match.sum()}/{len(table)}")
    if not (table.same_count.all() and table.same_gene_ids.all() and
            table.all_deep_gene_ids_match.all()):
        raise ValueError("Corrected ML still differs from deep-model test genes")


if __name__ == "__main__":
    main()
