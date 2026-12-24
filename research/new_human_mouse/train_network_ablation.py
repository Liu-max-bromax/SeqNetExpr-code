"""Unified seven-combination network ablation for human and mouse."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ablation_core import DEFAULT_SEEDS, run_ablation  # noqa: E402
from ablation_data import NETWORK_COMBINATIONS, load_bundle  # noqa: E402


def main():
    variants = list(NETWORK_COMBINATIONS)
    parser = argparse.ArgumentParser(description="Human/mouse HG-NT network-source ablation")
    parser.add_argument("--species", choices=["human", "mouse", "all"], default="all")
    parser.add_argument("--models", nargs="+", choices=variants, default=variants)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--max_neighbors", type=int, default=32)
    parser.add_argument("--accumulation_steps", type=int, default=1)
    parser.add_argument("--output_dir", default="Results_Ablation/network")
    args = parser.parse_args()
    species_list = ["human", "mouse"] if args.species == "all" else [args.species]
    for species in species_list:
        bundle = load_bundle(species)
        run_ablation(bundle, "network", args.models, NETWORK_COMBINATIONS, args.output_dir,
                     args.seeds, args.epochs, args.batch_size, args.learning_rate, args.patience,
                     max_neighbors=args.max_neighbors, accumulation_steps=args.accumulation_steps)


if __name__ == "__main__":
    main()
