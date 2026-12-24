#!/usr/bin/env python3
"""Enformer CAGE features on the canonical protein-coding target/split manifests."""

import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from enformer import AdaptiveMLP
from train_updated_sequence_models import HERE, load_split, score


def run(species, seed, args, features, gene_ids):
    manifest, phases, labels, norm, mean, std, manifest_path = load_split(species, seed)
    ids = manifest['gene_id'].tolist()
    index = {str(g).split('.')[0]: i for i, g in enumerate(gene_ids)}
    if len(index) != len(gene_ids) or set(ids) != set(index):
        raise ValueError(f'{species}: Enformer feature gene IDs differ from target manifest')
    x = torch.as_tensor(features[[index[g] for g in ids]], dtype=torch.float32)
    if not torch.isfinite(x).all():
        raise ValueError(f'{species}: nonfinite Enformer feature values')
    output = args.output_dir / species / 'enformer' / f'seed_{seed}'
    output.mkdir(parents=True, exist_ok=True)
    result_file = output / 'result.json'
    if result_file.exists():
        return json.loads(result_file.read_text())
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    model = AdaptiveMLP(x.shape[1], dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    y = torch.as_tensor(norm, dtype=torch.float32)
    def loader(phase, shuffle=False):
        idx = phases[phase]
        return DataLoader(TensorDataset(x[idx], y[idx]), batch_size=args.batch_size,
                          shuffle=shuffle, drop_last=False)
    train_loader, val_loader, test_loader = loader('train', True), loader('val'), loader('test')
    def evaluate(data):
        model.eval()
        errors, predictions = [], []
        with torch.inference_mode():
            for xb, yb in data:
                pred = model(xb.to(device)).view(-1).float().cpu()
                errors.append(torch.sum((pred - yb) ** 2).item())
                predictions.append(pred)
        return sum(errors) / len(data.dataset), torch.cat(predictions).numpy()
    history, best_state, best_loss, stale = [], None, float('inf'), 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_error = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb).view(-1)
            loss = nn.functional.mse_loss(pred, yb)
            loss.backward()
            optimizer.step()
            train_error += loss.item() * len(yb)
        val_loss, _ = evaluate(val_loader)
        scheduler.step(val_loss)
        history.append({'epoch': epoch, 'train_loss': train_error / len(train_loader.dataset),
                        'val_loss': val_loss, 'lr': optimizer.param_groups[0]['lr']})
        print(f'{species}/enformer seed={seed} epoch={epoch} val={val_loss:.5f}', flush=True)
        if val_loss < best_loss - 1e-7:
            best_loss, best_state, best_epoch, stale = val_loss, copy.deepcopy(model.state_dict()), epoch, 0
            torch.save(best_state, output / 'best.pt')
        else:
            stale += 1
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    _, pred_norm = evaluate(test_loader)
    pred = pred_norm * std + mean
    truth = labels[phases['test']]
    metrics = score(truth, pred)
    pd.DataFrame(history).to_csv(output / 'history.csv', index=False)
    pd.DataFrame({'gene_id': np.array(ids)[phases['test']], 'label': truth,
                  'prediction': pred}).to_csv(output / 'test_predictions.csv', index=False)
    result = {'species': species, 'model': 'enformer', 'seed': seed, 'metrics': metrics,
              'best_epoch': best_epoch, 'best_val_loss': best_loss,
              'target_manifest': str(manifest_path),
              'training': {'epochs': args.epochs, 'batch_size': args.batch_size,
                           'learning_rate': args.learning_rate, 'weight_decay': args.weight_decay,
                           'patience': args.patience, 'dropout': args.dropout,
                           'label_standardization': 'train only', 'augmentation': False}}
    result_file.write_text(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--species', choices=('human', 'mouse', 'all'), default='all')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 456, 1024])
    parser.add_argument('--features_dir', type=Path,
                        default=HERE / 'UpdatedBaselines' / 'enformer_features_cache')
    parser.add_argument('--output_dir', type=Path,
                        default=HERE / 'UpdatedBaselines' / 'results' / 'enformer')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--learning_rate', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    rows = []
    species_list = ('human', 'mouse') if args.species == 'all' else (args.species,)
    for species in species_list:
        path = args.features_dir / f'{species}_enformer_features.pt'
        data = torch.load(path, map_location='cpu', weights_only=False)
        features = np.asarray(data['features'], dtype=np.float32)
        gene_ids = data['gene_ids']
        if features.ndim != 2 or len(features) != len(gene_ids):
            raise ValueError(f'{species}: invalid Enformer feature shape')
        for seed in args.seeds:
            result = run(species, seed, args, features, gene_ids)
            rows.append({'species': species, 'model': 'enformer', 'seed': seed, **result['metrics']})
            args.output_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(args.output_dir / 'performance_by_seed.csv', index=False)
    summary = pd.DataFrame(rows).groupby(['species', 'model']).agg(
        seeds_completed=('seed', 'count'), r2_mean=('r2', 'mean'), r2_sd=('r2', 'std'),
        pearson_mean=('pearson', 'mean'), pearson_sd=('pearson', 'std'),
        spearman_mean=('spearman', 'mean'), spearman_sd=('spearman', 'std')).reset_index()
    summary.to_csv(args.output_dir / 'performance_mean_std.csv', index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
