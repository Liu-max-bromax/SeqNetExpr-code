import os
import re
from collections import Counter

import pandas as pd
import torch


NUMERIC_CHR_RE = re.compile(r"^chr(\d+)$")


def resolve_data_path(path):
    """Resolve data path when scripts run from new_crayfish without copied data."""
    if os.path.exists(path):
        return path
    parent_path = os.path.join("..", "crayfish", path)
    if os.path.exists(parent_path):
        return parent_path
    return path


def load_gene_chromosome_map(annotation_file="anno.summary.xls"):
    annotation_file = resolve_data_path(annotation_file)
    if not os.path.exists(annotation_file):
        print(f"⚠️ 注释文件不存在，无法进行染色体过滤: {annotation_file}")
        return {}

    df = pd.read_csv(annotation_file, sep="\t", usecols=["GeneID"])
    gene_to_chrom = {}
    for raw_gene_id in df["GeneID"].astype(str):
        parts = raw_gene_id.split(":")
        if len(parts) >= 3 and parts[0] not in gene_to_chrom:
            gene_to_chrom[parts[0]] = parts[2]
    return gene_to_chrom


def print_numeric_chr_stats(chromosomes):
    counts = Counter(chromosomes)

    def chr_sort_key(item):
        chrom, _ = item
        match = NUMERIC_CHR_RE.match(chrom)
        return int(match.group(1)) if match else 10**9

    print("\n📊 chr数字染色体基因数统计（已过滤 sca*）:")
    total = 0
    for chrom, count in sorted(counts.items(), key=chr_sort_key):
        print(f"   {chrom:<6} {count}")
        total += count
    print(f"   合计   {total}")


def filter_numeric_chromosome_genes(gene_ids, embeddings=None, annotation_file="anno.summary.xls"):
    """Keep only genes whose annotation chromosome is chr<number>."""
    gene_to_chrom = load_gene_chromosome_map(annotation_file)
    if not gene_to_chrom:
        print("⚠️ 未执行染色体过滤：无法读取 gene_id -> chromosome 映射")
        return gene_ids, embeddings

    keep_indices = []
    keep_gene_ids = []
    keep_chromosomes = []
    missing = 0
    non_numeric = 0

    for idx, gene_id in enumerate(gene_ids):
        chrom = gene_to_chrom.get(gene_id)
        if chrom is None:
            missing += 1
            continue
        if NUMERIC_CHR_RE.match(chrom):
            keep_indices.append(idx)
            keep_gene_ids.append(gene_id)
            keep_chromosomes.append(chrom)
        else:
            non_numeric += 1

    print("\n🧬 训练前染色体过滤:")
    print(f"   原始基因数: {len(gene_ids)}")
    print(f"   保留 chr数字 基因数: {len(keep_gene_ids)}")
    print(f"   去除 sca/非数字染色体基因数: {non_numeric}")
    print(f"   注释缺失基因数: {missing}")
    print_numeric_chr_stats(keep_chromosomes)

    if embeddings is None:
        return keep_gene_ids, None

    if torch.is_tensor(embeddings):
        index_tensor = torch.tensor(keep_indices, dtype=torch.long, device=embeddings.device)
        filtered_embeddings = embeddings.index_select(0, index_tensor)
    else:
        filtered_embeddings = [embeddings[i] for i in keep_indices]

    return keep_gene_ids, filtered_embeddings



def _chrom_sort_key(chrom):
    match = NUMERIC_CHR_RE.match(str(chrom))
    return int(match.group(1)) if match else 10**9


def add_numeric_chromosome_column(df, gene_col='gene_id', annotation_file='anno.summary.xls'):
    """Add chromosome column and keep only chr<number> genes."""
    gene_to_chrom = load_gene_chromosome_map(annotation_file)
    if not gene_to_chrom:
        raise ValueError('无法读取 gene_id -> chromosome 映射，不能按染色体划分。')

    out = df.copy()
    out['chromosome'] = out[gene_col].map(gene_to_chrom)
    before = len(out)
    out = out[out['chromosome'].astype(str).str.match(NUMERIC_CHR_RE)].copy()
    removed = before - len(out)

    print('\n🧬 训练前染色体过滤:')
    print(f'   原始样本数: {before}')
    print(f'   保留 chr数字 样本数: {len(out)}')
    print(f'   去除 sca/非数字/缺失染色体样本数: {removed}')
    print_numeric_chr_stats(out['chromosome'].tolist())
    return out


def split_indices_by_chromosome(
    gene_ids,
    train_ratio=0.7,
    val_ratio=0.15,
    test_ratio=0.15,
    seed=42,
    annotation_file='anno.summary.xls',
):
    """Split sample indices by whole numeric chromosomes, not by individual genes."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f'划分比例之和必须为1，当前为 {total_ratio}')

    gene_to_chrom = load_gene_chromosome_map(annotation_file)
    if not gene_to_chrom:
        raise ValueError('无法读取 gene_id -> chromosome 映射，不能按染色体划分。')

    chrom_to_indices = {}
    skipped = 0
    for idx, gene_id in enumerate(gene_ids):
        chrom = gene_to_chrom.get(gene_id)
        if chrom is None or not NUMERIC_CHR_RE.match(str(chrom)):
            skipped += 1
            continue
        chrom_to_indices.setdefault(chrom, []).append(idx)

    if not chrom_to_indices:
        raise ValueError('没有可用于训练的 chr数字 染色体基因。')

    rng = __import__('random').Random(seed)
    chrom_items = list(chrom_to_indices.items())
    rng.shuffle(chrom_items)
    chrom_items.sort(key=lambda item: len(item[1]), reverse=True)

    total = sum(len(indices) for _, indices in chrom_items)
    targets = {
        'train': total * train_ratio,
        'val': total * val_ratio,
        'test': total * test_ratio,
    }
    split_chroms = {'train': [], 'val': [], 'test': []}
    split_indices = {'train': [], 'val': [], 'test': []}

    for chrom, indices in chrom_items:
        deficits = {
            split: targets[split] - len(split_indices[split])
            for split in ['train', 'val', 'test']
        }
        split = max(deficits, key=deficits.get)
        split_chroms[split].append(chrom)
        split_indices[split].extend(indices)

    for split in ['train', 'val', 'test']:
        split_indices[split].sort()
        split_chroms[split].sort(key=_chrom_sort_key)

    print('\n🧪 按染色体划分数据集:')
    print(f'   可用 chr数字 基因数: {total}')
    print(f'   跳过 sca/非数字/缺失染色体基因数: {skipped}')
    for split, label in [('train', '训练集'), ('val', '验证集'), ('test', '测试集')]:
        count = len(split_indices[split])
        chroms = split_chroms[split]
        print(f'   {label}: {count} 个基因 ({count / total:.1%}), {len(chroms)} 条染色体')
        print(f'      染色体: {", ".join(chroms)}')

    return split_indices['train'], split_indices['val'], split_indices['test']
