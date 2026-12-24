#!/usr/bin/env python3
"""Collect comparable three-seed results on the updated target manifests."""

from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE / 'UpdatedBaselines'
SOURCES = (
    (HERE / 'Results_NT_Frozen_MLP_ProteinCoding_ThreeSeed_ChrSplit' / 'performance_by_seed.csv', 'nt_mlp'),
    (HERE / 'Results_HGNT_TwoGraph_FullGraph_ThreeSeed_ChrSplit' / 'performance_by_seed.csv', 'hgnt_ppi_tf'),
    (ROOT / 'results' / 'ml' / 'performance_by_seed.csv', None),
    (ROOT / 'results' / 'sequence_models' / 'performance_by_seed.csv', None),
    (ROOT / 'results' / 'deepcba' / 'performance_by_seed.csv', None),
    (ROOT / 'results' / 'enformer' / 'performance_by_seed.csv', None),
)


def main():
    frames = []
    for path, name in SOURCES:
        if not path.is_file():
            continue
        frame = pd.read_csv(path)
        if name is not None:
            frame['model'] = name
        required = ['species', 'model', 'seed', 'r2', 'pearson', 'spearman', 'n']
        if not set(required).issubset(frame.columns):
            raise ValueError(f'Missing metric columns: {path}')
        frames.append(frame[required])
    if not frames:
        raise RuntimeError('No results found')
    by_seed = pd.concat(frames, ignore_index=True)
    if by_seed.duplicated(['species', 'model', 'seed']).any():
        raise ValueError('Duplicate species/model/seed result')
    by_seed = by_seed.sort_values(['species', 'model', 'seed'])
    summary = by_seed.groupby(['species', 'model']).agg(
        seeds_completed=('seed', 'count'), r2_mean=('r2', 'mean'), r2_sd=('r2', 'std'),
        pearson_mean=('pearson', 'mean'), pearson_sd=('pearson', 'std'),
        spearman_mean=('spearman', 'mean'), spearman_sd=('spearman', 'std')).reset_index()
    by_seed.to_csv(ROOT / 'all_models_by_seed.csv', index=False)
    summary.to_csv(ROOT / 'all_models_mean_std.csv', index=False)
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
