"""Write the established chromosome-level three-seed split manifests."""

import csv
import json
import random
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SEEDS = (42, 456, 1024)


def split_chromosomes(chromosomes, seed):
    unique = sorted(set(chromosomes), key=int)
    shuffled = unique[:]
    random.Random(seed).shuffle(shuffled)
    n_train = max(1, round(len(unique) * 0.70))
    n_val = max(1, round(len(unique) * 0.15))
    if n_train + n_val >= len(unique):
        n_train, n_val = max(1, len(unique) - 2), 1
    return {
        "train": sorted(shuffled[:n_train], key=int),
        "val": sorted(shuffled[n_train:n_train + n_val], key=int),
        "test": sorted(shuffled[n_train + n_val:], key=int),
    }


def main():
    for name in ("rice", "zebrafish"):
        base = ROOT / f"new_{name}" / "prepared"
        with (base / "candidate_labels.tsv").open(newline="") as handle:
            labels = [(row["gene_id"], row["chromosome"])
                      for row in csv.DictReader(handle, delimiter="\t")]
        for seed in SEEDS:
            chromosome_sets = split_chromosomes([chrom for _, chrom in labels], seed)
            lookup = {chrom: partition for partition, chroms in chromosome_sets.items()
                      for chrom in chroms}
            counts = Counter(lookup[chrom] for _, chrom in labels)
            manifest = {"species": name, "seed": seed, "ratio_by_chromosome": [0.70, 0.15, 0.15],
                        "chromosomes": chromosome_sets, "target_gene_counts": dict(counts),
                        "graph_visibility": "full prior graph; labels only are partitioned"}
            with (base / f"chromosome_split_seed_{seed}.json").open("w") as handle:
                json.dump(manifest, handle, indent=2)
            with (base / f"target_split_seed_{seed}.tsv").open("w", newline="") as handle:
                writer = csv.writer(handle, delimiter="\t")
                writer.writerow(["gene_id", "chromosome", "split"])
                writer.writerows((gene, chrom, lookup[chrom]) for gene, chrom in labels)
            print(name, seed, dict(counts))


if __name__ == "__main__":
    main()
