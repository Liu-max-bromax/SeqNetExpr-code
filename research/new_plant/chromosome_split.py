"""Shared plant chromosome filtering and split helpers."""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

SPECIES_MAX_CHROM = {
    "ara": 5,
    "arabidopsis": 5,
    "arabidopsis_thaliana": 5,
    "zea": 10,
    "zea_mays": 10,
    "sol": 12,
    "solanum": 12,
    "solanum_lycopersicum": 12,
    "sor": 10,
    "sbicolor": 10,
    "sorghum": 10,
    "sorghum_bicolor": 10,
}

ROMAN_TO_NUM = {
    "i": "1", "ii": "2", "iii": "3", "iv": "4", "v": "5", "vi": "6",
    "vii": "7", "viii": "8", "ix": "9", "x": "10", "xi": "11", "xii": "12",
}

INVALID_PATTERNS = (
    "scaffold", "contig", "supercontig", "random", "unplaced", "unlocalized",
    "chloroplast", "chloro", "plastid", "pt", "mitochond", "mito", "mt", "mtdna",
    "lambda", "sc", "ctg", "unknown", "un_", "chrsy", "chrc", "chrm",
)


def normalize_chromosome(chromosome):
    if chromosome is None:
        return None
    chrom = str(chromosome).strip()
    if not chrom:
        return None
    lower = chrom.lower().replace(" ", "")
    if lower in {"c", "m", "mt", "pt", "cp", "chloroplast", "mitochondria", "mitochondrion"}:
        return None
    if any(pat in lower for pat in INVALID_PATTERNS):
        # Keep pure numeric strings such as "10" from being rejected by "sc" etc.
        if not re.fullmatch(r"(?:chr|chromosome)?0*\d+", lower):
            return None
    lower = re.sub(r"^(?:chr|chromosome)", "", lower)
    if lower in ROMAN_TO_NUM:
        return ROMAN_TO_NUM[lower]
    match = re.fullmatch(r"0*(\d+)", lower)
    if match:
        return str(int(match.group(1)))
    return None


def is_nuclear_chromosome(chromosome, species):
    norm = normalize_chromosome(chromosome)
    if norm is None:
        return False
    max_chrom = SPECIES_MAX_CHROM.get(str(species).lower())
    if max_chrom is None:
        max_chrom = 20
    try:
        value = int(norm)
    except ValueError:
        return False
    return 1 <= value <= max_chrom


def split_chromosomes(chromosomes: Sequence[str], seed=42, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15):
    unique = sorted({str(c) for c in chromosomes}, key=lambda x: int(x))
    if not unique:
        raise ValueError("没有可用于划分的核染色体")
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("train/val/test 比例之和必须为 1")

    rng = random.Random(seed)
    shuffled = unique[:]
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = max(1, round(n * train_ratio))
    n_val = max(1, round(n * val_ratio)) if n >= 3 else max(0, n - n_train)
    if n_train + n_val >= n and n >= 3:
        n_train = max(1, n - 2)
        n_val = 1
    n_test = n - n_train - n_val
    if n_test <= 0 and n >= 2:
        n_test = 1
        if n_val > 1:
            n_val -= 1
        else:
            n_train -= 1

    train = sorted(shuffled[:n_train], key=lambda x: int(x))
    val = sorted(shuffled[n_train:n_train + n_val], key=lambda x: int(x))
    test = sorted(shuffled[n_train + n_val:], key=lambda x: int(x))
    return train, val, test


def chromosome_split_indices(chromosome_by_index: Sequence[str], species, seed=42,
                             train_ratio=0.70, val_ratio=0.15, test_ratio=0.15):
    normalized = []
    for chrom in chromosome_by_index:
        norm = normalize_chromosome(chrom)
        normalized.append(norm if norm and is_nuclear_chromosome(norm, species) else None)

    train_chroms, val_chroms, test_chroms = split_chromosomes(
        [c for c in normalized if c is not None], seed, train_ratio, val_ratio, test_ratio
    )
    chrom_sets = {"train": set(train_chroms), "val": set(val_chroms), "test": set(test_chroms)}
    indices = {"train": [], "val": [], "test": []}
    for idx, chrom in enumerate(normalized):
        if chrom is None:
            continue
        for split, chrom_set in chrom_sets.items():
            if chrom in chrom_set:
                indices[split].append(idx)
                break
    return indices, {"train": train_chroms, "val": val_chroms, "test": test_chroms}, Counter(c for c in normalized if c)


def parse_gtf_gene_chromosomes(gtf_file: str) -> Dict[str, str]:
    gene_to_chrom = {}
    with open(gtf_file, "r") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9 or parts[2] != "gene":
                continue
            attrs = parts[8]
            match = re.search(r'gene_id "([^"]+)"', attrs)
            if not match:
                match = re.search(r"gene_id\s+([^;\s]+)", attrs)
            if not match:
                continue
            gene_id = match.group(1)
            chrom = parts[0]
            norm = normalize_chromosome(chrom)
            gene_to_chrom[gene_id] = chrom
            if "." in gene_id:
                gene_to_chrom.setdefault(gene_id.split(".")[0], chrom)
            if norm:
                gene_to_chrom.setdefault(gene_id, norm)
    return gene_to_chrom


def summarize_chromosomes(chromosomes: Iterable[str], species):
    counter = Counter()
    discarded = Counter()
    for chrom in chromosomes:
        norm = normalize_chromosome(chrom)
        if norm and is_nuclear_chromosome(norm, species):
            counter[norm] += 1
        else:
            discarded[str(chrom)] += 1
    return dict(sorted(counter.items(), key=lambda kv: int(kv[0]))), discarded
