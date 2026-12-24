# -*- coding: utf-8 -*-
"""
第二步：读取第一步的 .pt 序列缓存，加载 Enformer 权重并输出特征缓存。
"""

import os
import argparse
from datetime import datetime

import numpy as np
import torch
from tqdm import tqdm

try:
    from enformer_pytorch import from_pretrained
except ImportError:
    print('❌ 缺失依赖，请执行: pip install enformer-pytorch')
    raise

ENFORMER_INPUT_LEN = 196_608
NUM_WINDOWS = 896
CENTER_BIN = 448

SPECIES_CONFIG = {
    'human': {'cage_start': 4828, 'cage_end': 5313, 'num_cage_channels': 485},
    'mouse': {'cage_start': 1600, 'cage_end': 1643, 'num_cage_channels': 43},
}

BASE_TO_ONEHOT = {
    'A': np.array([1, 0, 0, 0], dtype=np.float32),
    'C': np.array([0, 1, 0, 0], dtype=np.float32),
    'G': np.array([0, 0, 1, 0], dtype=np.float32),
    'T': np.array([0, 0, 0, 1], dtype=np.float32),
    'N': np.array([0, 0, 0, 0], dtype=np.float32),
}


def cache_path(input_dir, species, max_genes=None):
    suffix = f'_max{max_genes}' if max_genes else ''
    return os.path.join(input_dir, f'{species}_enformer_inputs{suffix}.pt')


def sequence_to_onehot(seq):
    seq = seq.upper()
    if len(seq) < ENFORMER_INPUT_LEN:
        seq = seq + 'N' * (ENFORMER_INPUT_LEN - len(seq))
    elif len(seq) > ENFORMER_INPUT_LEN:
        seq = seq[:ENFORMER_INPUT_LEN]

    arr = np.zeros((ENFORMER_INPUT_LEN, 4), dtype=np.float32)
    for i, base in enumerate(seq):
        if base in BASE_TO_ONEHOT:
            arr[i] = BASE_TO_ONEHOT[base]
    return arr


def load_enformer(device):
    print('\n📥 加载 Enformer 权重: EleutherAI/enformer-official-rough')
    model = from_pretrained('EleutherAI/enformer-official-rough')
    model = model.to(device)
    model.eval()
    print(f'✅ Enformer 权重加载完成，设备: {device}')
    return model


def extract_batch(model, species, seqs, device):
    cfg = SPECIES_CONFIG[species]
    encoded = np.array([sequence_to_onehot(seq) for seq in seqs])
    x = torch.from_numpy(encoded).to(device)

    with torch.no_grad():
        output = model(x)
        out = output[species] if isinstance(output, dict) else output
        if out.shape[1] in [5313, 1643] and out.shape[2] == NUM_WINDOWS:
            out = out.transpose(1, 2)

        max_tracks = out.shape[-1]
        safe_start = min(cfg['cage_start'], max_tracks - 1)
        safe_end = min(cfg['cage_end'], max_tracks)
        if safe_start >= safe_end or safe_start < 0:
            center = out[:, CENTER_BIN, :]
        else:
            center = out[:, CENTER_BIN, safe_start:safe_end]
        center = torch.nan_to_num(center, nan=0.0)
        features = center.cpu().numpy().astype(np.float32)

    del x
    if device == 'cuda':
        torch.cuda.empty_cache()
    return features


def process_species(model, species, input_dir, output_dir, batch_size=1, max_genes=None, overwrite=False):
    os.makedirs(output_dir, exist_ok=True)
    in_file = cache_path(input_dir, species, max_genes=max_genes)
    out_file = os.path.join(output_dir, f'{species}_enformer_features.pt')

    if os.path.exists(out_file) and not overwrite:
        print(f'✅ {species} Enformer特征已存在，跳过: {out_file}')
        return out_file
    if not os.path.exists(in_file):
        raise FileNotFoundError(f'{species} 基础序列缓存不存在，请先运行 prepare_enformer_sequences.py: {in_file}')

    cache = torch.load(in_file, map_location='cpu', weights_only=False)
    sequences = list(cache['sequences'])
    gene_ids = list(cache['gene_ids'])
    if len(sequences) != len(gene_ids):
        raise RuntimeError(f'{species} 序列数量和基因ID数量不一致')

    feature_parts = []
    print(f'🚀 {species} 开始转 Enformer 特征: {len(sequences)} genes')
    for start in tqdm(range(0, len(sequences), batch_size), desc=f'{species} Enformer特征'):
        batch = sequences[start:start + batch_size]
        feature_parts.append(extract_batch(model, species, batch, next(model.parameters()).device.type))

    features = np.concatenate(feature_parts, axis=0) if feature_parts else np.empty((0, 0), dtype=np.float32)
    cfg = SPECIES_CONFIG[species]
    data = {
        'features': features.astype(np.float32),
        'gene_ids': gene_ids,
        'labels_raw': cache['labels_raw'],
        'labels_log': cache['labels_log'],
        'species': species,
        'input_sequence_length': ENFORMER_INPUT_LEN,
        'center_bin': CENTER_BIN,
        'cage_start': cfg['cage_start'],
        'cage_end': cfg['cage_end'],
        'num_cage_channels': cfg['num_cage_channels'],
        'source_sequence_cache': in_file,
        'created_at': datetime.now().isoformat(),
    }
    torch.save(data, out_file)
    print(f'\n💾 {species} Enformer特征已保存: {out_file}')
    print(f'   特征形状: {features.shape}')
    if features.size:
        print(f'   范围: [{features.min():.4f}, {features.max():.4f}]')
        print(f'   均值: {features.mean():.6f}, 标准差: {features.std():.6f}')
    return out_file


def main():
    parser = argparse.ArgumentParser(description='第二步：从 .pt 序列缓存提取 Enformer 特征')
    parser.add_argument('--species', type=str, default='all', choices=['human', 'mouse', 'all'])
    parser.add_argument('--input_dir', type=str, default='enformer_sequence_cache')
    parser.add_argument('--output_dir', type=str, default='enformer_features_cache')
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--max_genes', type=int, default=None, help='必须与第一步调试时的max_genes一致；正式运行不要填')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()

    species_list = ['human', 'mouse'] if args.species == 'all' else [args.species]
    device = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'

    print('=' * 80)
    print('第二步：加载 Enformer 权重并从 .pt 序列缓存提取特征')
    print(f'物种: {species_list}')
    print(f'输入目录: {args.input_dir}')
    print(f'输出目录: {args.output_dir}')
    print(f'batch_size: {args.batch_size}')
    print('=' * 80)

    model = load_enformer(device)
    for species in species_list:
        print('\n' + '#' * 80)
        print(f'# {species.upper()}')
        print('#' * 80)
        process_species(
            model,
            species,
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            batch_size=args.batch_size,
            max_genes=args.max_genes,
            overwrite=args.overwrite,
        )

    print('\n✅ 全部 Enformer 特征提取完成')


if __name__ == '__main__':
    main()
