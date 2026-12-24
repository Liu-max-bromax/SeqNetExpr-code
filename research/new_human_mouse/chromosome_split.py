import os
import random
from collections import Counter

import torch


ORIGINAL_DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "human_mouse"))


def resolve_data_path(path):
    """Resolve data paths from new_human_mouse, falling back to the original data dir."""
    if os.path.exists(path):
        return path
    fallback = os.path.join(ORIGINAL_DATA_DIR, path)
    if os.path.exists(fallback):
        return fallback
    return path


def normalize_chromosome(chromosome):
    chrom = str(chromosome).strip()
    if chrom.lower().startswith("chr"):
        chrom = chrom[3:]
    return chrom.upper()


def is_numeric_autosome(chromosome, species):
    chrom = normalize_chromosome(chromosome)
    if not chrom.isdigit():
        return False
    chrom_num = int(chrom)
    if species == "mouse":
        return 1 <= chrom_num <= 19
    return 1 <= chrom_num <= 22


def load_gene_chromosome_map(species):
    seq_path = resolve_data_path(f"precomputed_sequences_NT/{species}_sequences_NT_6kb.pt")
    data = torch.load(seq_path, map_location="cpu", weights_only=False)

    mapping = {}
    for item in data.get("gene_info", []):
        gene_id = item.get("gene_id")
        chrom = item.get("chromosome")
        if gene_id is not None and chrom is not None:
            mapping[str(gene_id)] = normalize_chromosome(chrom)
            mapping[str(gene_id).split(".")[0]] = normalize_chromosome(chrom)
    return mapping


def get_gene_chromosome(gene_id, gene_to_chrom):
    gid = str(gene_id)
    return gene_to_chrom.get(gid, gene_to_chrom.get(gid.split(".")[0]))


def split_chromosomes(species, seed, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15):
    chroms = [str(i) for i in range(1, 20 if species == "mouse" else 23)]
    rng = random.Random(seed)
    rng.shuffle(chroms)

    n = len(chroms)
    train_n = max(1, round(n * train_ratio))
    val_n = max(1, round(n * val_ratio))
    if train_n + val_n >= n:
        val_n = max(1, n - train_n - 1)

    train = set(chroms[:train_n])
    val = set(chroms[train_n:train_n + val_n])
    test = set(chroms[train_n + val_n:])

    return train, val, test


def chromosome_split_indices(gene_ids, species, seed, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15):
    gene_to_chrom = load_gene_chromosome_map(species)
    train_chroms, val_chroms, test_chroms = split_chromosomes(
        species, seed, train_ratio, val_ratio, test_ratio
    )

    train_idx, val_idx, test_idx, filtered_idx = [], [], [], []
    chrom_counts = Counter()

    for idx, gene_id in enumerate(gene_ids):
        chrom = get_gene_chromosome(gene_id, gene_to_chrom)
        if chrom is None or not is_numeric_autosome(chrom, species):
            filtered_idx.append(idx)
            continue
        chrom_counts[chrom] += 1
        if chrom in train_chroms:
            train_idx.append(idx)
        elif chrom in val_chroms:
            val_idx.append(idx)
        elif chrom in test_chroms:
            test_idx.append(idx)
        else:
            filtered_idx.append(idx)

    print("\n🧬 按染色体划分数据集（已去掉 X/Y/M/scaffold）")
    print(f"   训练染色体: {sorted(train_chroms, key=int)}")
    print(f"   验证染色体: {sorted(val_chroms, key=int)}")
    print(f"   测试染色体: {sorted(test_chroms, key=int)}")
    print(f"   保留样本: {len(train_idx) + len(val_idx) + len(test_idx)} / {len(gene_ids)}")
    print(f"   过滤样本: {len(filtered_idx)}")
    print(f"   每条染色体样本数: {dict(sorted(chrom_counts.items(), key=lambda kv: int(kv[0])))}")

    if not train_idx or not val_idx or not test_idx:
        raise ValueError("染色体划分后 train/val/test 有空集，请检查物种或比例设置。")

    return train_idx, val_idx, test_idx

