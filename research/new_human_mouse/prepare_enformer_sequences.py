# -*- coding: utf-8 -*-
"""
第一步：一次性为 human 和 mouse 提取 Enformer 输入序列缓存。

按原始 extract_from_enformer.py 的方式：先把 196,608bp DNA 序列放入内存列表，
然后直接保存到 .pt 缓存。不会加载 Enformer 权重。
"""

import os
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from pyfaidx import Fasta

from chromosome_split import resolve_data_path

ENFORMER_INPUT_LEN = 196_608
ENFORMER_HALF_LEN = ENFORMER_INPUT_LEN // 2

SPECIES_CONFIG = {
    'human': {
        'labels_file': 'processed_labels/human_labels.pt',
        'genome_fasta': '../human_mouse/GRCh38.primary_assembly.genome.fa',
        'gtf_file': '../human_mouse/gencode.v49.primary_assembly.basic.annotation.gtf',
    },
    'mouse': {
        'labels_file': 'processed_labels/mouse_labels.pt',
        'genome_fasta': '../human_mouse/GRCm39.primary_assembly.genome.fa',
        'gtf_file': '../human_mouse/gencode.vM38.primary_assembly.basic.annotation.gtf',
    },
}


def reverse_complement(seq):
    table = str.maketrans('ACGTNacgtn', 'TGCANtgcan')
    return seq.translate(table)[::-1].upper()


def extract_sequence_around_tss(genome, chrom, tss, strand, chrom_prefix=''):
    chrom = str(chrom)
    chrom_name = f'{chrom_prefix}{chrom}' if chrom_prefix and not chrom.startswith(chrom_prefix) else chrom
    seq_start = int(tss) - ENFORMER_HALF_LEN
    seq_end = int(tss) + ENFORMER_HALF_LEN - 1

    try:
        chrom_len = len(genome[chrom_name])
        valid_start = max(1, seq_start)
        valid_end = min(chrom_len, seq_end)
        left_pad = max(0, 1 - seq_start)
        right_pad = max(0, seq_end - chrom_len)

        if valid_start <= valid_end:
            seq = str(genome[chrom_name][valid_start - 1:valid_end]).upper()
        else:
            seq = ''
        seq = 'N' * left_pad + seq + 'N' * right_pad

        if len(seq) < ENFORMER_INPUT_LEN:
            seq = seq + 'N' * (ENFORMER_INPUT_LEN - len(seq))
        elif len(seq) > ENFORMER_INPUT_LEN:
            seq = seq[:ENFORMER_INPUT_LEN]

        if strand == '-':
            seq = reverse_complement(seq)
        return seq
    except Exception as exc:
        print(f'警告: 提取失败 {chrom_name}:{tss} strand={strand} - {exc}')
        return 'N' * ENFORMER_INPUT_LEN


def parse_gtf(gtf_file, target_gene_set):
    print(f'📖 解析GTF: {gtf_file}')
    col_names = ['seqname', 'source', 'feature', 'start', 'end', 'score', 'strand', 'frame', 'attribute']
    gene_rows = []

    for chunk in pd.read_csv(
        gtf_file,
        sep='\t',
        comment='#',
        header=None,
        names=col_names,
        usecols=list(range(9)),
        chunksize=100000,
        low_memory=False,
    ):
        chunk = chunk[chunk['feature'] == 'gene'].copy()
        if chunk.empty:
            continue
        chunk['gene_id'] = chunk['attribute'].str.extract(r'gene_id "([^"]+)"', expand=False)
        chunk['gene_id_base'] = chunk['gene_id'].str.split('.').str[0]
        filtered = chunk[chunk['gene_id'].isin(target_gene_set) | chunk['gene_id_base'].isin(target_gene_set)]
        if filtered.empty:
            continue
        for _, row in filtered.iterrows():
            gene_rows.append({
                'chromosome': row['seqname'],
                'start': int(row['start']),
                'end': int(row['end']),
                'strand': row['strand'],
                'gene_id': row['gene_id'],
                'gene_id_base': row['gene_id_base'],
            })
    return pd.DataFrame(gene_rows)


def load_labels(labels_file, max_genes=None):
    labels_file = resolve_data_path(labels_file)
    print(f'📂 加载标签: {labels_file}')
    data = torch.load(labels_file, map_location='cpu', weights_only=False)

    if 'gene_id' in data:
        gene_ids = list(data['gene_id'])
    elif 'gene_ids' in data:
        gene_ids = list(data['gene_ids'])
    else:
        raise KeyError('标签文件缺少 gene_id/gene_ids')

    labels = data.get('labels', data.get('expression'))
    if labels is None:
        raise KeyError('标签文件缺少 labels/expression')

    if max_genes is not None:
        gene_ids = gene_ids[:max_genes]
        labels = labels[:max_genes]

    label_values = []
    for value in labels:
        label_values.append(float(value.item() if hasattr(value, 'item') else value))
    return gene_ids, label_values


def cache_path(output_dir, species, max_genes=None):
    suffix = f'_max{max_genes}' if max_genes else ''
    return os.path.join(output_dir, f'{species}_enformer_inputs{suffix}.pt')


def prepare_species(species, output_dir, max_genes=None, overwrite=False, chrom_prefix=''):
    cfg = SPECIES_CONFIG[species]
    os.makedirs(output_dir, exist_ok=True)
    out_file = cache_path(output_dir, species, max_genes=max_genes)

    if not overwrite and os.path.exists(out_file):
        print(f'✅ {species} 基础序列缓存已存在，跳过: {out_file}')
        return out_file

    manifest_path = os.path.join(
        'Results_NT_Frozen_MLP_ProteinCoding_ThreeSeed_ChrSplit',
        species, 'sequence_only', 'seed_42', 'target_manifest.csv',
    )
    manifest = pd.read_csv(manifest_path, dtype={'gene_id': str})
    if manifest['gene_id'].duplicated().any():
        raise ValueError(f'{species}: duplicate genes in canonical manifest')
    if max_genes is not None:
        manifest = manifest.iloc[:max_genes]
    gene_ids = manifest['gene_id'].tolist()
    label_values = manifest['label'].astype(float).tolist()
    target_set = set(str(g) for g in gene_ids) | set(str(g).split('.')[0] for g in gene_ids)

    gtf_file = resolve_data_path(cfg['gtf_file'])
    genome_fasta = resolve_data_path(cfg['genome_fasta'])
    gene_df = parse_gtf(gtf_file, target_set)
    print(f'   GTF中找到: {len(gene_df)} / {len(gene_ids)}')
    if gene_df.empty:
        raise RuntimeError(f'{species} 未在GTF中找到目标基因')

    gene_info = {}
    for _, row in gene_df.iterrows():
        gene_info[str(row['gene_id'])] = row
        gene_info[str(row['gene_id_base'])] = row

    label_map = {str(gid): label for gid, label in zip(gene_ids, label_values)}
    print(f'📖 加载基因组: {genome_fasta}')
    genome = Fasta(genome_fasta, as_raw=True, sequence_always_upper=True)

    valid_genes = []
    valid_labels = []
    sequences = []

    print(f'📝 提取 {species} Enformer 196,608bp 输入序列到内存列表...')
    for gid in tqdm(gene_ids, desc=f'{species} 提取序列'):
        gid = str(gid)
        lookup = gid if gid in gene_info else gid.split('.')[0]
        if lookup not in gene_info:
            continue
        label = label_map.get(gid)
        if label is None or np.isnan(label):
            continue

        row = gene_info[lookup]
        tss = int(row['start']) if row['strand'] == '+' else int(row['end'])
        seq = extract_sequence_around_tss(genome, row['chromosome'], tss, row['strand'], chrom_prefix=chrom_prefix)
        sequences.append(seq)
        valid_genes.append({
            'gene_id': gid,
            'chromosome': str(row['chromosome']),
            'tss': tss,
            'strand': str(row['strand']),
        })
        valid_labels.append(float(label))

    data = {
        'species': species,
        'gene_ids': [g['gene_id'] for g in valid_genes],
        'valid_genes': valid_genes,
        'labels_raw': np.array(valid_labels, dtype=np.float32),
        'labels_log': np.array(valid_labels, dtype=np.float32),
        'label_scale': 'canonical_processed_labels; no additional log transform',
        'target_manifest': manifest_path,
        'sequences': sequences,
        'input_sequence_length': ENFORMER_INPUT_LEN,
        'created_at': datetime.now().isoformat(),
    }
    if len(valid_genes) != len(gene_ids):
        raise RuntimeError(f'{species}: only extracted {len(valid_genes)}/{len(gene_ids)} target genes')
    torch.save(data, out_file)
    print(f'✅ {species} 基础序列缓存完成: {len(valid_genes)} 个基因')
    print(f'   缓存: {out_file}')
    return out_file


def main():
    parser = argparse.ArgumentParser(description='第一步：一次性提取 human/mouse 的 Enformer 输入序列缓存')
    parser.add_argument('--species', type=str, default='all', choices=['human', 'mouse', 'all'])
    parser.add_argument('--output_dir', type=str, default='enformer_sequence_cache')
    parser.add_argument('--max_genes', type=int, default=None, help='调试用，限制每个物种的基因数')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--chrom_prefix', type=str, default='')
    args = parser.parse_args()

    species_list = ['human', 'mouse'] if args.species == 'all' else [args.species]
    print('=' * 80)
    print('第一步：提取 Enformer 输入序列缓存（内存列表版）')
    print(f'物种: {species_list}')
    print(f'输出目录: {args.output_dir}')
    print('=' * 80)

    for species in species_list:
        print('\n' + '#' * 80)
        print(f'# {species.upper()}')
        print('#' * 80)
        prepare_species(
            species,
            output_dir=args.output_dir,
            max_genes=args.max_genes,
            overwrite=args.overwrite,
            chrom_prefix=args.chrom_prefix,
        )

    print('\n✅ 全部基础序列缓存完成')


if __name__ == '__main__':
    main()
