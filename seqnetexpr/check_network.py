"""Check network experiment inputs with the native readers, stopping before fitting."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import tempfile

from .reproduce import TASKS, SEEDS, ROOT, rows, metadata, check_sources
from .assets import verify_features
from .comparisons import require, check_files, verify_inputs
from .windows import RECIPES, native_dir, inspect

PROVIDERS = {"NT": "reference", "AgroNT": "reference", "DNABERT-2": "dnabert2",
             "GENA": "gena", "HyenaDNA": "hyenadna", "PlantCAD2": "plantcad2",
             "PlantGFM": "plantgfm", "Caduceus-Ph": "caduceus_ph"}


def network_index(task):
    species = TASKS[task]["species"]
    records = [r for r in rows("comparison_index.csv") if r["task"] == task and r["scope"] == "network"]
    expected = {"ppi_only", "sequence_only", "graph_no_edges", "randomized_graph", "real_graph"}
    if species != "crayfish":
        expected.add("tf_only")
    groups = {}
    for record in records:
        m = PROVIDERS[record["backbone"]]
        groups.setdefault(m, []).append(record["condition"])
    names = {"reference", *(r["model"] for r in RECIPES.values() if r["species"] == species)}
    require(set(groups) == names and len(names) == 5, f"Missing encoder for {task}")
    for model, conditions in groups.items():
        require(set(conditions) == expected and len(conditions) == len(expected),
                f"Unexpected network conditions for {task}/{model}")
    return groups


def validate(root, keys, paths=None):
    """Use an explicit dictionary of local read-only cache paths only for a separate archive audit."""
    root = root.resolve()
    if root.is_relative_to(ROOT):
        raise ValueError("Use the private comparison workspace")
    base = root / "all"
    check_sources(base)
    check_files(root)
    verify_inputs(root)
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1")
    sys.path.insert(0, str(base / "encoder_baselines/seqnetexpr_extension"))
    from protocol import TASKS as native, add_project_imports
    add_project_imports()
    from experiment import assemble, label_environment, split_record
    from train_backbone_comparison import load_windows
    import torch
    torch.set_num_threads(1)
    checked = {}
    for key in keys:
        groups = network_index(key)
        spec = native[key]
        sp = spec.species
        if sp not in checked:
            verify_features(base, key)
        for seed in SEEDS:
            with tempfile.TemporaryDirectory(dir=root) as work, label_environment(spec):
                genes, ref, graph, y, parts, *_ = assemble(spec, seed, Path(work) / "audit")
                actual = split_record(genes, graph, y, parts)
                record = metadata(key, seed)
                require(actual["sha256"] == record["digests"], f"{key}/{seed}: labels or split differ")
                require(actual["graph_sha256"] == record["edges"], f"{key}/{seed}: graph differs")
                for relation, edge in graph.items():
                    require(edge.ndim == 2 and edge.shape[0] == 2 and edge.numel() and
                            int(edge.min()) >= 0 and int(edge.max()) < len(genes), relation)
                if sp not in checked:
                    validated = {}
                    for model in groups:
                        folder = native_dir(root, model, sp)
                        if model != "reference":
                            name = model + "/" + sp
                            if paths is not None:
                                folder = paths[name]
                            receipt = inspect(folder, RECIPES[name])
                            if paths is not None:
                                require(receipt["chunks_equal_to_archive"], name)
                        data = load_windows(model, sp, genes, ref, folder.parents[1])
                        require(torch.isfinite(data["x"]).all() and
                                len(torch.unique(data["gene_index"])) == len(genes), model)
                        validated[model] = list(data["x"].shape)
                        del data
                    checked[sp] = (list(genes), validated)
                require(list(genes) == checked[sp][0], f"Node order changed for {key}/{seed}")
                print("INPUT_OK", json.dumps(dict(task=key, seed=seed, nodes=len(genes),
                      features=checked[sp][1], edges={k: v.size(1) for k, v in graph.items()},
                      conditions=sum(map(len, groups.values())),
                      split={k: len(v) for k, v in parts.items()})), flush=True)
                del genes, graph, ref, y, parts, _
            gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Parent containing all/ and operations/")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--species", choices=sorted({r["species"] for r in TASKS.values()}))
    selection.add_argument("--task", choices=sorted(TASKS))
    args = parser.parse_args()
    keys = [args.task] if args.task else [
        t for t, s in TASKS.items() if not args.species or s["species"] == args.species]
    validate(args.root, keys)


if __name__ == "__main__":
    main()
