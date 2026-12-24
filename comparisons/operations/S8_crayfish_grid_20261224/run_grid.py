"""Replay selected runs from the archived single-PPI crayfish architecture grid."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ALL = ROOT / "all"
ENCODERS = ALL / "encoder_baselines"
MODELS = ("reference", "caduceus_ph", "dnabert2", "hyenadna", "gena")
SEEDS = (42, 456, 1024)
LABELS = {
    "a": "cross_species_v2/labels/crayfish.csv",
    "b": "journal_materials/crayfish_b/labels.csv",
}
PROTOCOL = dict(device="cuda", epochs=300, learning_rate=1e-4, weight_decay=1e-3,
                dropout=.3, patience=15, lr_patience=5, min_lr=1e-6,
                feature_normalization="train_zscore", pilot=False)


def test_digest(genes, labels, indices):
    pairs = sorted((genes[i], labels[i].item()) for i in indices.tolist())
    digest = hashlib.sha256()
    for gene, value in pairs:
        digest.update(gene.encode() + b"\0" + struct.pack("<f", value))
    return digest.hexdigest()


def verify_task(task, check):
    audit = task["audit"]
    ppi = task["graph"]["ppi"][0]
    if (audit["split_chromosomes"] != check["split"] or audit["split_sizes"] != check["sizes"]
            or len(task["genes"]) != check["nn"] or list(task["graph"]) != ["ppi"]
            or tuple(ppi.shape) != (2, 2 * check["edges"])):
        raise ValueError("Expression split or STRING graph differs from the S8 archive")
    if test_digest(task["genes"], task["labels_raw"], task["indices"]["test"]) != check["test"]:
        raise ValueError("Held-out gene or label values differ from the S8 archive")


def feature_root(model):
    if model == "caduceus_ph":
        return (ROOT / "operations/seqnetexpr_backbone_extension/real_run_20261208"
                / model / "features")
    return ENCODERS / "features_masked_unk_v2"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", required=True, choices=LABELS)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--architecture", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--features-dir", type=Path, help="Parent of model/species feature folders")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="Load and check inputs on CPU")
    mode.add_argument("--run", action="store_true", help="Train the selected recorded configuration")
    args = parser.parse_args(argv)
    manifest = json.loads((HERE / "grid.json").read_text())
    jobs = [(args.cohort, args.model, args.architecture, seed) for seed in args.seeds]
    recorded = set(map(tuple, manifest["need"]))
    if len(set(jobs)) != len(jobs) or not set(jobs).issubset(recorded):
        parser.error("Select a unique set of runs recorded in the S8 completion batch")
    if not args.check_only and not args.run:
        print(json.dumps(jobs, indent=2))
        return

    if not args.run:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["CRAYFISH_LABELS_FILE"] = str(ALL / LABELS[args.cohort])
    sys.path.insert(0, str(ENCODERS))
    import torch
    import train_backbone_comparison as native
    from run_crayfish_single_ppi_graph_grid import CrayfishGridRegressor

    torch.set_num_threads(4 if args.run else 1)
    if args.run and not torch.cuda.is_available():
        raise RuntimeError("This recorded training configuration requires CUDA")
    prefix, fusion = args.architecture.split("_")
    operator, depth = prefix[:-1], int(prefix[-1])
    output = HERE / "runs" / args.cohort / args.architecture
    options = argparse.Namespace(**PROTOCOL, output_dir=output)
    features = None
    genes = None
    for cohort, model, architecture, seed in jobs:
        split = HERE / "splits" / cohort / str(seed)
        task = native.build_task("crayfish", seed, split)
        verify_task(task, manifest["check"][cohort + str(seed)])
        if features is None:
            genes = list(task["genes"])
            features = native.load_windows(model, "crayfish", genes, task["reference"],
                                           args.features_dir or feature_root(model))
            if not torch.isfinite(features["x"]).all():
                raise ValueError("The selected encoder cache contains non-finite features")
        elif genes != list(task["genes"]):
            raise ValueError("Crayfish graph node order differs between seeds")
        print("Verified inputs", cohort, model, architecture, seed, flush=True)
        if args.run:
            native.train_run(
                options, model, "crayfish", "expression", seed, "hgnt", task, features,
                model_factory=lambda dim, mode, dropout, rng:
                    CrayfishGridRegressor(dim, dropout, rng, operator, depth, fusion),
                experiment_config=dict(graph=f"STRING PPI-only {operator} {depth} layer(s)",
                                       graph_fusion=fusion, graph_variant=architecture,
                                       cohort=cohort, single_ppi_graph_grid=True),
            )


if __name__ == "__main__":
    main()
