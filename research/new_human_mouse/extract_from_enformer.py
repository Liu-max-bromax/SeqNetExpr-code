# -*- coding: utf-8 -*-
"""
Enformer 特征提取脚本 - 两阶段缓存版本

阶段1：解析标签/GTF，按TSS提取196,608bp DNA序列，写入gzip文本缓存。
阶段2：流式读取基础序列缓存，加载Enformer权重，按batch转换为Enformer特征。

这样中途停止后，可以复用基础序列缓存，不必每次重新解析GTF和提取长序列。
"""

import os
import argparse
import gzip
import json
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from pyfaidx import Fasta

from chromosome_split import resolve_data_path

try:
    from enformer_pytorch import from_pretrained
    print("✅ enformer-pytorch 加载成功")
except ImportError:
    print("❌ 缺失依赖，请执行: pip install enformer-pytorch")
    raise

warnings.filterwarnings('ignore')

ENFORMER_INPUT_LEN = 196_608
ENFORMER_HALF_LEN = ENFORMER_INPUT_LEN // 2
NUM_WINDOWS = 896
CENTER_BIN = 448

HUMAN_CAGE_START = 4828
HUMAN_CAGE_END = 5313
HUMAN_CAGE_CHANNELS = 485

MOUSE_CAGE_START = 1600
MOUSE_CAGE_END = 1643
MOUSE_CAGE_CHANNELS = 43

BASE_TO_ONEHOT = {
    'A': np.array([1, 0, 0, 0], dtype=np.float32),
    'C': np.array([0, 1, 0, 0], dtype=np.float32),
    'G': np.array([0, 0, 1, 0], dtype=np.float32),
    'T': np.array([0, 0, 0, 1], dtype=np.float32),
    'N': np.array([0, 0, 0, 0], dtype=np.float32),
}

SPECIES_CONFIG = {
    'human': {
        'labels_file': 'processed_labels/human_labels.pt',
        'cage_start': HUMAN_CAGE_START,
        'cage_end': HUMAN_CAGE_END,
        'num_cage_channels': HUMAN_CAGE_CHANNELS,
        'output_head': 'human',
    },
    'mouse': {
        'labels_file': 'processed_labels/mouse_labels.pt',
        'cage_start': MOUSE_CAGE_START,
        'cage_end': MOUSE_CAGE_END,
        'num_cage_channels': MOUSE_CAGE_CHANNELS,
        'output_head': 'mouse',
    }
}


def sequence_to_onehot(sequence, seq_len=ENFORMER_INPUT_LEN):
    seq = sequence.upper()
    if len(seq) < seq_len:
        seq = seq + 'N' * (seq_len - len(seq))
    elif len(seq) > seq_len:
        start = (len(seq) - seq_len) // 2
        seq = seq[start:start + seq_len]

    onehot = np.zeros((seq_len, 4), dtype=np.float32)
    for i, base in enumerate(seq):
        if base in BASE_TO_ONEHOT:
            onehot[i] = BASE_TO_ONEHOT[base]
    return onehot


def reverse_complement(seq):
    complement = {'A': 'T', 'T': 'A', 'G': 'C', 'C': 'G', 'N': 'N'}
    return ''.join(complement.get(base, 'N') for base in reversed(seq))


def extract_sequence_around_tss(genome, chrom, tss, strand, chrom_prefix=''):
    if chrom_prefix and not str(chrom).startswith(chrom_prefix):
        chrom_with_prefix = f"{chrom_prefix}{chrom}"
    else:
        chrom_with_prefix = str(chrom)

    seq_start = int(tss) - ENFORMER_HALF_LEN
    seq_end = int(tss) + ENFORMER_HALF_LEN - 1

    try:
        chrom_len = len(genome[chrom_with_prefix])
        if seq_start < 1 or seq_end > chrom_len:
            valid_start = max(1, seq_start)
            valid_end = min(chrom_len, seq_end)
            left_pad = max(0, 1 - seq_start)
            right_pad = max(0, seq_end - chrom_len)

            if valid_start <= valid_end:
                seq = str(genome[chrom_with_prefix][valid_start - 1:valid_end]).upper()
            else:
                seq = ''
            seq = 'N' * left_pad + seq + 'N' * right_pad
        else:
            seq = str(genome[chrom_with_prefix][seq_start - 1:seq_end]).upper()

        if len(seq) != ENFORMER_INPUT_LEN:
            if len(seq) < ENFORMER_INPUT_LEN:
                seq = seq + 'N' * (ENFORMER_INPUT_LEN - len(seq))
            else:
                seq = seq[:ENFORMER_INPUT_LEN]

        if strand == '-':
            seq = reverse_complement(seq)
        return seq
    except Exception as exc:
        print(f"警告: 提取序列失败 {chrom_with_prefix}:{tss} - {exc}")
        return 'N' * ENFORMER_INPUT_LEN


def parse_gtf_fast(gtf_file, target_genes_set):
    print(f"📖 解析GTF: {gtf_file}")
    if gtf_file.endswith('.gz'):
        return parse_gtf_fallback(gtf_file, target_genes_set)

    try:
        sample_lines = []
        with open(gtf_file, 'r') as f:
            for line in f:
                if not line.startswith('#'):
                    sample_lines.append(line)
                    if len(sample_lines) >= 5:
                        break

        if sample_lines:
            num_cols = len(sample_lines[0].strip().split('\t'))
            col_names = ['seqname', 'source', 'feature', 'start', 'end', 'score',
                         'strand', 'frame', 'attribute'] + [f'col_{i}' for i in range(9, num_cols)]
        else:
            col_names = ['seqname', 'source', 'feature', 'start', 'end', 'score',
                         'strand', 'frame', 'attribute']

        gene_data = []
        for chunk in pd.read_csv(gtf_file, sep='\t', comment='#', header=None,
                                 names=col_names, chunksize=100000, low_memory=False):
            chunk = chunk[chunk['feature'] == 'gene']
            if len(chunk) == 0:
                continue
            gene_ids = chunk['attribute'].str.extract(r'gene_id "([^"]+)"', expand=False)
            chunk = chunk.copy()
            chunk['gene_id'] = gene_ids
            chunk['gene_id_base'] = gene_ids.str.split('.').str[0]
            mask = chunk['gene_id'].isin(target_genes_set) | chunk['gene_id_base'].isin(target_genes_set)
            filtered = chunk[mask]
            for _, row in filtered.iterrows():
                gene_data.append({
                    'chromosome': row['seqname'],
                    'start': int(row['start']),
                    'end': int(row['end']),
                    'strand': row['strand'],
                    'gene_id': row['gene_id'],
                    'gene_id_base': row['gene_id_base'],
                })
        return pd.DataFrame(gene_data)
    except Exception as exc:
        print(f"pandas解析失败，回退到逐行解析: {exc}")
        return parse_gtf_fallback(gtf_file, target_genes_set)


def parse_gtf_fallback(gtf_file, target_genes_set):
    import re
    gene_data = []
    open_func = gzip.open if gtf_file.endswith('.gz') else open
    mode = 'rt' if gtf_file.endswith('.gz') else 'r'
    with open_func(gtf_file, mode) as f:
        for line in tqdm(f, desc="解析GTF"):
            if line.startswith('#'):
                continue
            parts = line.strip().split('\t')
            if len(parts) < 9 or parts[2] != 'gene':
                continue
            match = re.search(r'gene_id "([^"]+)"', parts[8])
            if not match:
                continue
            gene_id = match.group(1)
            gene_id_base = gene_id.split('.')[0]
            if gene_id in target_genes_set or gene_id_base in target_genes_set:
                gene_data.append({
                    'chromosome': parts[0],
                    'start': int(parts[3]),
                    'end': int(parts[4]),
                    'strand': parts[6],
                    'gene_id': gene_id,
                    'gene_id_base': gene_id_base,
                })
    return pd.DataFrame(gene_data)


class EnformerFeatureExtractor:
    def __init__(self, species, device='cuda'):
        self.species = species
        self.device = device
        config = SPECIES_CONFIG[species]
        self.cage_start = config['cage_start']
        self.cage_end = config['cage_end']
        self.output_head = config['output_head']
        self._load_model()

    def _load_model(self):
        print("\n📥 正在通过 enformer-pytorch 加载 EleutherAI Enformer 权重...")
        self.model = from_pretrained('EleutherAI/enformer-official-rough')
        self.model = self.model.to(self.device)
        self.model.eval()
        print(f"✅ 模型初始化完成！设备: {self.device}")

    def extract_batch(self, sequences):
        batch_encoded = np.array([sequence_to_onehot(seq) for seq in sequences])
        batch_tensor = torch.from_numpy(batch_encoded).to(self.device)
        with torch.no_grad():
            output = self.model(batch_tensor)
            out = output[self.species] if isinstance(output, dict) else output
            if out.shape[1] in [5313, 1643] and out.shape[2] == NUM_WINDOWS:
                out = out.transpose(1, 2)

            max_track_index = out.shape[-1]
            safe_start = min(self.cage_start, max_track_index - 1)
            safe_end = min(self.cage_end, max_track_index)
            if safe_start >= safe_end or safe_start < 0:
                center_cage = out[:, CENTER_BIN, :]
            else:
                center_cage = out[:, CENTER_BIN, safe_start:safe_end]
            center_cage = torch.nan_to_num(center_cage, nan=0.0)
            features = center_cage.cpu().numpy()
        del batch_tensor
        if self.device == 'cuda':
            torch.cuda.empty_cache()
        return features


def cache_suffix(max_genes):
    return f"_max{max_genes}" if max_genes else ""


def input_cache_paths(input_cache_dir, species, max_genes=None):
    suffix = cache_suffix(max_genes)
    return {
        'meta': os.path.join(input_cache_dir, f'{species}_enformer_inputs{suffix}.pt'),
        'seqs': os.path.join(input_cache_dir, f'{species}_enformer_sequences{suffix}.tsv.gz'),
    }


def prepare_input_cache(species, genome_fasta, gtf_file, input_cache_dir, max_genes=None,
                        overwrite=False, chrom_prefix=''):
    os.makedirs(input_cache_dir, exist_ok=True)
    paths = input_cache_paths(input_cache_dir, species, max_genes)
    if not overwrite and os.path.exists(paths['meta']) and os.path.exists(paths['seqs']):
        print(f"✅ 基础输入缓存已存在，跳过准备: {paths['meta']}")
        return paths

    config = SPECIES_CONFIG[species]
    labels_file = resolve_data_path(config['labels_file'])
    genome_fasta = resolve_data_path(genome_fasta)
    gtf_file = resolve_data_path(gtf_file)

    print(f"\n📂 加载标签: {labels_file}")
    label_data = torch.load(labels_file, map_location='cpu', weights_only=False)
    if 'gene_id' in label_data:
        target_genes = list(label_data['gene_id'])
    elif 'gene_ids' in label_data:
        target_genes = list(label_data['gene_ids'])
    else:
        raise KeyError('标签文件中找不到 gene_id 或 gene_ids')

    if max_genes:
        target_genes = target_genes[:max_genes]

    target_set = set(target_genes)
    base_set = set(str(gid).split('.')[0] for gid in target_genes)
    combined_set = target_set | base_set
    print(f"   目标基因数: {len(target_genes)}")

    gene_df = parse_gtf_fast(gtf_file, combined_set)
    print(f"   GTF中找到: {len(gene_df)} 个基因")
    if len(gene_df) == 0:
        raise RuntimeError('未在GTF中找到任何目标基因')

    print(f"\n📖 加载基因组: {genome_fasta}")
    genome = Fasta(genome_fasta, as_raw=True, sequence_always_upper=True)

    gene_info_map = {}
    for _, row in gene_df.iterrows():
        gene_info_map[row['gene_id']] = row
        gene_info_map[row['gene_id_base']] = row

    labels_map = {}
    label_values = label_data.get('labels', label_data.get('expression'))
    if label_values is None:
        raise KeyError('标签文件中找不到 labels 或 expression')
    for i, gid in enumerate(target_genes):
        value = label_values[i]
        labels_map[gid] = value.item() if hasattr(value, 'item') else float(value)

    valid_genes = []
    valid_labels = []

    print("\n📝 提取DNA序列并写入基础缓存...")
    with gzip.open(paths['seqs'], 'wt') as out_f:
        for gene_id in tqdm(target_genes, desc="提取Enformer输入序列"):
            gene_id_str = str(gene_id)
            if gene_id_str in gene_info_map:
                match_id = gene_id_str
            elif gene_id_str.split('.')[0] in gene_info_map:
                match_id = gene_id_str.split('.')[0]
            else:
                continue

            label = labels_map.get(gene_id)
            if label is None or np.isnan(label):
                continue

            info = gene_info_map[match_id]
            tss = info['start'] if info['strand'] == '+' else info['end']
            seq = extract_sequence_around_tss(
                genome,
                info['chromosome'],
                tss,
                info['strand'],
                chrom_prefix=chrom_prefix,
            )
            out_f.write(f"{gene_id_str}\t{seq}\n")
            valid_genes.append({
                'gene_id': gene_id_str,
                'chromosome': info['chromosome'],
                'tss': int(tss),
                'strand': info['strand'],
            })
            valid_labels.append(float(label))

    cache_data = {
        'species': species,
        'gene_ids': [g['gene_id'] for g in valid_genes],
        'valid_genes': valid_genes,
        'labels_raw': np.array(valid_labels, dtype=np.float32),
        'labels_log': np.log1p(valid_labels).astype(np.float32),
        'sequence_file': paths['seqs'],
        'input_sequence_length': ENFORMER_INPUT_LEN,
        'created_at': datetime.now().isoformat(),
    }
    torch.save(cache_data, paths['meta'])
    print(f"\n✅ 基础输入缓存完成: {len(valid_genes)} 个基因")
    print(f"   元数据: {paths['meta']}")
    print(f"   序列: {paths['seqs']}")
    return paths


def iter_sequence_batches(sequence_file, batch_size):
    batch_ids, batch_seqs = [], []
    with gzip.open(sequence_file, 'rt') as f:
        for line in f:
            gene_id, seq = line.rstrip('\n').split('\t', 1)
            batch_ids.append(gene_id)
            batch_seqs.append(seq)
            if len(batch_seqs) == batch_size:
                yield batch_ids, batch_seqs
                batch_ids, batch_seqs = [], []
    if batch_seqs:
        yield batch_ids, batch_seqs


def extract_features_from_cache(species, input_cache_dir, output_dir, batch_size=1,
                                max_genes=None, overwrite=False):
    os.makedirs(output_dir, exist_ok=True)
    paths = input_cache_paths(input_cache_dir, species, max_genes)
    if not os.path.exists(paths['meta']) or not os.path.exists(paths['seqs']):
        raise FileNotFoundError(f"基础输入缓存不存在，请先运行 --stage prepare: {paths}")

    output_file = os.path.join(output_dir, f'{species}_enformer_features.pt')
    if os.path.exists(output_file) and not overwrite:
        print(f"✅ Enformer特征缓存已存在，跳过: {output_file}")
        return output_file

    meta = torch.load(paths['meta'], map_location='cpu', weights_only=False)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    extractor = EnformerFeatureExtractor(species, device=device)

    features_parts = []
    feature_gene_ids = []
    total = len(meta['gene_ids'])
    pbar = tqdm(total=total, desc=f"提取 {species} Enformer特征")
    for gene_ids, seqs in iter_sequence_batches(paths['seqs'], batch_size):
        features = extractor.extract_batch(seqs)
        features_parts.append(features.astype(np.float32))
        feature_gene_ids.extend(gene_ids)
        pbar.update(len(seqs))
    pbar.close()

    features = np.concatenate(features_parts, axis=0) if features_parts else np.empty((0, 0), dtype=np.float32)
    if feature_gene_ids != list(meta['gene_ids']):
        raise RuntimeError('特征输出基因顺序与基础缓存元数据不一致')

    config = SPECIES_CONFIG[species]
    cache_data = {
        'features': features.astype(np.float32),
        'gene_ids': feature_gene_ids,
        'labels_raw': meta['labels_raw'],
        'labels_log': meta['labels_log'],
        'species': species,
        'input_sequence_length': ENFORMER_INPUT_LEN,
        'center_bin': CENTER_BIN,
        'cage_start': config['cage_start'],
        'cage_end': config['cage_end'],
        'num_cage_channels': config['num_cage_channels'],
        'source_input_cache': paths,
        'created_at': datetime.now().isoformat(),
    }
    torch.save(cache_data, output_file)
    print(f"\n💾 Enformer特征已保存: {output_file}")
    print(f"   特征形状: {features.shape}")
    print(f"   特征范围: [{features.min():.4f}, {features.max():.4f}]")
    print(f"   均值: {features.mean():.6f}, 标准差: {features.std():.6f}")
    return output_file


def main():
    parser = argparse.ArgumentParser(description='Enformer特征提取 - 两阶段缓存版本')
    parser.add_argument('--species', type=str, required=True, choices=['human', 'mouse'])
    parser.add_argument('--genome_fasta', type=str, required=True, help='基因组FASTA文件路径')
    parser.add_argument('--gtf_file', type=str, required=True, help='GTF注释文件路径')
    parser.add_argument('--stage', type=str, default='all', choices=['all', 'prepare', 'features'],
                        help='prepare=只做基础输入缓存；features=只从基础缓存提Enformer特征；all=两步都做')
    parser.add_argument('--max_genes', type=int, default=None, help='限制基因数量，调试用')
    parser.add_argument('--batch_size', type=int, default=1, help='Enformer前向批大小')
    parser.add_argument('--input_cache_dir', type=str, default='enformer_input_cache',
                        help='基础输入序列缓存目录')
    parser.add_argument('--output_dir', type=str, default='enformer_features_cache',
                        help='Enformer特征输出目录')
    parser.add_argument('--overwrite_input_cache', action='store_true', help='覆盖基础输入缓存')
    parser.add_argument('--overwrite_features', action='store_true', help='覆盖Enformer特征缓存')
    parser.add_argument('--chrom_prefix', type=str, default='', help='必要时给染色体加前缀，如 chr')
    args = parser.parse_args()

    print("=" * 80)
    print("🔬 Enformer 特征提取 - 两阶段缓存版本")
    print("=" * 80)
    print(f"物种: {args.species}")
    print(f"阶段: {args.stage}")
    print(f"基础缓存目录: {args.input_cache_dir}")
    print(f"特征输出目录: {args.output_dir}")
    print(f"batch_size: {args.batch_size}")
    print("=" * 80)

    if args.stage in ['all', 'prepare']:
        prepare_input_cache(
            args.species,
            args.genome_fasta,
            args.gtf_file,
            args.input_cache_dir,
            max_genes=args.max_genes,
            overwrite=args.overwrite_input_cache,
            chrom_prefix=args.chrom_prefix,
        )

    if args.stage in ['all', 'features']:
        extract_features_from_cache(
            args.species,
            args.input_cache_dir,
            args.output_dir,
            batch_size=args.batch_size,
            max_genes=args.max_genes,
            overwrite=args.overwrite_features,
        )

    print("\n✅ 完成")


if __name__ == "__main__":
    main()
