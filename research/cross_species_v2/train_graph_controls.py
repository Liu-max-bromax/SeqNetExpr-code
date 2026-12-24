#!/usr/bin/env python3
"""Train strict HG-NT on degree-preserving rewired and random-edge controls."""

import argparse
import json
from pathlib import Path

import torch

from strict_data_v2 import TASKS, load_task
from train_strict_baselines import train_one
from v2_config import TRAINING_SEEDS, V2_DIR


def split_codes(data):
    code = torch.full((len(data.gene_ids),), -1, dtype=torch.int8)
    for value, phase in enumerate(("train", "val", "test")):
        code[data.indices[phase]] = value
    return code


def permute_within_visibility(edge_index, edge_weight, codes, generator, random_edges):
    source, target = edge_index.clone()
    new_source, new_target = source.clone(), target.clone()
    new_weight = edge_weight.clone()
    categories = torch.stack((codes[source], codes[target]), dim=1)
    for category in torch.unique(categories, dim=0):
        mask = (categories[:, 0] == category[0]) & (categories[:, 1] == category[1])
        positions = torch.where(mask)[0]
        if positions.numel() < 2:
            continue
        if random_edges:
            source_pool = torch.where(codes == category[0])[0]
            target_pool = torch.where(codes == category[1])[0]
            new_source[positions] = source_pool[torch.randint(
                len(source_pool), (len(positions),), generator=generator
            )]
            new_target[positions] = target_pool[torch.randint(
                len(target_pool), (len(positions),), generator=generator
            )]
            same = new_source[positions] == new_target[positions]
            while bool(same.any()) and category[0] == category[1] and len(target_pool) > 1:
                replacement = target_pool[torch.randint(
                    len(target_pool), (int(same.sum()),), generator=generator
                )]
                new_target[positions[same]] = replacement
                same = new_source[positions] == new_target[positions]
        else:
            permutation = positions[torch.randperm(len(positions), generator=generator)]
            new_target[positions] = target[permutation]
        weight_permutation = positions[torch.randperm(len(positions), generator=generator)]
        new_weight[positions] = edge_weight[weight_permutation]
    return torch.stack((new_source, new_target)), new_weight


def controlled_data(data, control, seed):
    if control not in {"degree_preserving_rewire", "random_edges"}:
        raise ValueError(control)
    generator = torch.Generator().manual_seed(seed)
    codes = split_codes(data)
    views = {}
    for phase, relations in data.graph_views.items():
        views[phase] = {}
        for relation, (edge_index, edge_weight) in relations.items():
            views[phase][relation] = permute_within_visibility(
                edge_index,
                edge_weight,
                codes,
                generator,
                random_edges=control == "random_edges",
            )
    clone = type(data)(
        task=data.task,
        species=data.species,
        gene_ids=data.gene_ids,
        embeddings=data.embeddings,
        labels_raw=data.labels_raw,
        labels_normalized=data.labels_normalized,
        indices=data.indices,
        graph_views=views,
        normalization=dict(data.normalization),
        split_variant=data.split_variant,
    )
    clone.normalization["graph_control"] = control
    return clone


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    parser.add_argument("--controls", nargs="+", default=["degree_preserving_rewire", "random_edges"], choices=["degree_preserving_rewire", "random_edges"])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(TRAINING_SEEDS))
    parser.add_argument("--split_variant", choices=["chromosome", "chromosome_homology"], default="chromosome_homology")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr_patience", type=int, default=5)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output_dir", type=Path, default=V2_DIR / "results/graph_controls")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--save_checkpoints", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()
    if set(args.seeds) - set(TRAINING_SEEDS):
        raise ValueError(f"Allowed seeds: {TRAINING_SEEDS}")
    for task in args.tasks:
        original = load_task(task, args.split_variant)
        for control in args.controls:
            for seed in args.seeds:
                output = args.output_dir / args.split_variant / task / control
                result_path = output / f"seed_{seed}.json"
                if result_path.exists() and not args.overwrite:
                    continue
                data = controlled_data(original, control, seed)
                result = train_one(data, "strict_hgnt", seed, args, output)
                result["graph_control"] = control
                result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
                print(
                    f"{task}/{control}/seed={seed}: R2={result['metrics']['r2']:.4f}, "
                    f"Pearson={result['metrics']['pearson']:.4f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
