"""Extend plant ML features to the same gene IDs used by sequence baselines."""

import sys
from pathlib import Path

import pandas as pd
import torch


HERE = Path(__file__).resolve().parent
PLANT = HERE.parent / "new_plant"
OUTPUT = HERE / "plant_ml_complete_features"
sys.path.insert(0, str(PLANT))
from extract_basic_feature import SPECIES_CONFIG, extract_gene_features  # noqa: E402


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for species in ("zea", "sol", "ara", "sor"):
        cache = torch.load(
            PLANT / "Results_CNN_SSR/precomputed_sequences" / f"{species}_sequences.pt",
            map_location="cpu", weights_only=False, mmap=True,
        )
        target_genes = set(cache["target_genes"])
        original = pd.read_csv(PLANT / "generated_features" / f"{species}_leaf_features.csv")
        if original.gene_id.duplicated().any():
            raise ValueError(f"Duplicate old ML feature gene IDs: {species}")
        missing = sorted(target_genes - set(original.gene_id))
        if missing:
            cfg = SPECIES_CONFIG[species]
            extra = extract_gene_features(
                str(PLANT / cfg["genome"]), str(PLANT / cfg["gene_model"]),
                missing, protein_coding_only=False,
            )
            if set(extra.gene_id) != set(missing):
                raise ValueError(f"Could not extend every {species} target: {set(missing) - set(extra.gene_id)}")
            extra = extra[original.columns]
            complete = pd.concat((original, extra), ignore_index=True)
        else:
            complete = original
        if set(complete.gene_id) != target_genes or complete.gene_id.duplicated().any():
            raise ValueError(f"Feature/sequence target mismatch: {species}")
        for tissue in ("leaf", "root"):
            destination = OUTPUT / f"{species}_{tissue}_features.csv"
            complete.to_csv(destination, index=False)
        print(f"{species}: original={len(original)} added={len(missing)} total={len(complete)}")


if __name__ == "__main__":
    main()
