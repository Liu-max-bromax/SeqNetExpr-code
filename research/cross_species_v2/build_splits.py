#!/usr/bin/env python3
"""Build one fixed chromosome split manifest independent of training seeds."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone

import pandas as pd

from v2_config import (
    CRAYFISH_DIR,
    GENE_BIOTYPE_FILTERS,
    GTF_PATHS,
    LABEL_DIR,
    MAX_AUTOSOME,
    SPLIT_DIR,
    SPLIT_SEED,
    TRAINING_SEEDS,
)


TASK_SPECIES = {
    "human": "human",
    "mouse": "mouse",
    "crayfish": "crayfish",
    "zea_leaf": "zea",
    "zea_root": "zea",
    "sol_leaf": "sol",
    "sol_root": "sol",
    "ara_leaf": "ara",
    "ara_root": "ara",
    "sor_leaf": "sor",
    "sor_root": "sor",
}


def normalize_chromosome(value, species):
    text = str(value).strip().lower()
    text = re.sub(r"^(chr|chromosome)", "", text)
    match = re.fullmatch(r"0*(\d+)", text)
    if not match:
        return None
    number = int(match.group(1))
    return str(number) if 1 <= number <= MAX_AUTOSOME[species] else None


def parse_gtf(species):
    mapping = {}
    biotypes = {}
    with GTF_PATHS[species].open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9 or parts[2] != "gene":
                continue
            match = re.search(r'gene_id "([^"]+)"', parts[8])
            if not match:
                continue
            gene = match.group(1)
            chrom = normalize_chromosome(parts[0], species)
            biotype_match = re.search(r'(?:gene_type|gene_biotype) "([^"]+)"', parts[8])
            biotype = biotype_match.group(1) if biotype_match else None
            for key in {gene, gene.split(".")[0]}:
                mapping.setdefault(key, chrom)
                biotypes.setdefault(key, biotype)
    return mapping, biotypes


def parse_crayfish():
    path = CRAYFISH_DIR / "anno.summary.xls"
    frame = pd.read_csv(path, sep="\t", usecols=["GeneID"])
    mapping = {}
    for raw in frame["GeneID"].astype(str):
        parts = raw.split(":")
        if len(parts) >= 3:
            mapping.setdefault(parts[0], normalize_chromosome(parts[2], "crayfish"))
    return mapping, {}


def annotation_map(species):
    return parse_crayfish() if species == "crayfish" else parse_gtf(species)


def get_chromosome(gene, mapping):
    gene = str(gene)
    return mapping.get(gene, mapping.get(gene.split(".")[0]))


def get_biotype(gene, biotypes):
    gene = str(gene)
    return biotypes.get(gene, biotypes.get(gene.split(".")[0]))


def tie_breaker(chromosome):
    value = f"{SPLIT_SEED}:{chromosome}".encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def assign_chromosomes(chromosome_counts):
    total = sum(chromosome_counts.values())
    targets = {"train": total * 0.70, "val": total * 0.15, "test": total * 0.15}
    assigned_counts = {key: 0 for key in targets}
    assigned_chromosomes = {key: [] for key in targets}

    items = sorted(
        chromosome_counts.items(),
        key=lambda item: (-item[1], tie_breaker(item[0])),
    )
    for chromosome, count in items:
        deficits = {key: targets[key] - assigned_counts[key] for key in targets}
        destination = max(("train", "val", "test"), key=lambda key: (deficits[key], key == "train"))
        assigned_chromosomes[destination].append(chromosome)
        assigned_counts[destination] += count

    if any(not values for values in assigned_chromosomes.values()):
        raise ValueError("Chromosome allocation produced an empty split")
    return assigned_chromosomes, assigned_counts, targets


def build_species_assignment(species, tasks):
    all_genes = set()
    for task in tasks:
        all_genes.update(pd.read_csv(LABEL_DIR / f"{task}.csv", usecols=["gene_id"])["gene_id"].astype(str))
    mapping, biotypes = annotation_map(species)
    allowed_biotypes = GENE_BIOTYPE_FILTERS.get(species)
    gene_chromosomes = {}
    filter_reasons = Counter()
    for gene in all_genes:
        chromosome = get_chromosome(gene, mapping)
        biotype = get_biotype(gene, biotypes)
        if allowed_biotypes and biotype not in allowed_biotypes:
            gene_chromosomes[gene] = None
            filter_reasons["non_target_biotype"] += 1
        elif chromosome is None:
            gene_chromosomes[gene] = None
            filter_reasons["non_autosomal_or_unmapped"] += 1
        else:
            gene_chromosomes[gene] = chromosome
    counts = Counter(chrom for chrom in gene_chromosomes.values() if chrom is not None)
    assignments, assigned_counts, targets = assign_chromosomes(counts)
    chromosome_to_split = {
        chromosome: split
        for split, chromosomes in assignments.items()
        for chromosome in chromosomes
    }
    return (
        gene_chromosomes,
        chromosome_to_split,
        assignments,
        assigned_counts,
        targets,
        filter_reasons,
        sorted(allowed_biotypes) if allowed_biotypes else None,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--species", nargs="+", choices=sorted(set(TASK_SPECIES.values())))
    args = parser.parse_args()
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    tasks_by_species = defaultdict(list)
    for task, species in TASK_SPECIES.items():
        tasks_by_species[species].append(task)

    all_summaries = []
    for species, tasks in tasks_by_species.items():
        if args.species and species not in args.species:
            continue
        (
            gene_chromosomes,
            chromosome_to_split,
            assignments,
            assigned_counts,
            targets,
            filter_reasons,
            allowed_biotypes,
        ) = build_species_assignment(species, tasks)
        for task in sorted(tasks):
            labels = pd.read_csv(LABEL_DIR / f"{task}.csv")
            labels["gene_id"] = labels["gene_id"].astype(str)
            labels["chromosome"] = labels["gene_id"].map(gene_chromosomes)
            labels["split"] = labels["chromosome"].map(chromosome_to_split)
            retained = labels[labels["split"].notna()].copy()
            retained = retained[["gene_id", "chromosome", "split"]]
            retained.to_csv(SPLIT_DIR / f"{task}.csv", index=False)

            counts = retained["split"].value_counts().to_dict()
            summary = {
                "task": task,
                "species": species,
                "split_id": "chromosome_count_balanced_v2_seed42",
                "split_seed": SPLIT_SEED,
                "training_seeds": list(TRAINING_SEEDS),
                "training_seeds_change_split": False,
                "train_chromosomes": sorted(assignments["train"], key=int),
                "val_chromosomes": sorted(assignments["val"], key=int),
                "test_chromosomes": sorted(assignments["test"], key=int),
                "n_input_labels": len(labels),
                "n_retained_autosomal": len(retained),
                "n_filtered_non_autosomal_or_unmapped": len(labels) - len(retained),
                "gene_biotype_filter": allowed_biotypes,
                "n_filtered_non_target_biotype": int(filter_reasons["non_target_biotype"]),
                "n_filtered_non_autosomal_or_unmapped_only": int(
                    filter_reasons["non_autosomal_or_unmapped"]
                ),
                "n_train": int(counts.get("train", 0)),
                "n_val": int(counts.get("val", 0)),
                "n_test": int(counts.get("test", 0)),
                "created_utc": datetime.now(timezone.utc).isoformat(),
            }
            (SPLIT_DIR / f"{task}.metadata.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            all_summaries.append(summary)

    summary_path = SPLIT_DIR / "split_summary.csv"
    if args.species and summary_path.exists():
        previous = pd.read_csv(summary_path)
        previous = previous[~previous["species"].isin(args.species)]
        all_summaries = previous.to_dict(orient="records") + all_summaries
    pd.DataFrame(all_summaries).to_csv(summary_path, index=False)
    print(f"Built {len(all_summaries)} fixed chromosome manifests in {SPLIT_DIR}")


if __name__ == "__main__":
    main()
