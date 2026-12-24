"""Audit prepared inputs via the archived extension's assemble() on CPU."""
import argparse
import gc
import hashlib
import os
from pathlib import Path
import sys
import tempfile

from seqnetexpr.reproduce import ROOT, TASKS, check_sources, rows, metadata


def validate(task, split, ref, folder):
    from experiment import assemble, label_environment, split_record
    seed = int(split["seed"])
    with label_environment(task):
        genes, emb, graph, labels, ix, *_ = assemble(task, seed, folder)
    actual = split_record(genes, graph, labels, ix)
    expected_record = metadata(task.key, seed)
    if actual["sha256"] != expected_record["digests"]:
        raise ValueError(f"{task.key}/{seed}: target order or labels differ")
    if actual["graph_sha256"] != expected_record["edges"]:
        raise ValueError(f"{task.key}/{seed}: graph indices differ")
    for name in ("train", "val", "test"):
        if len(ix[name]) != int(split[name + "_n"]):
            raise ValueError(f"{task.key}/{seed} {name} count differs")
    if len(genes) != int(ref["nodes"]) or tuple(emb.shape) != (len(genes), int(ref["feature_width"])):
        raise ValueError("Unexpected node count or embedding dimensions")
    if (labels.shape[1] if labels.ndim == 2 else 1) != int(split["outputs"]):
        raise ValueError("Unexpected label width")
    if "+".join(sorted(graph)) != ref["edges"]:
        raise ValueError("Unexpected relation types")
    expected = ref["test_gene_sha256"]
    if expected:
        text = "".join(g + "\n" for g in sorted(genes[i] for i in ix["test"].tolist()))
        if hashlib.sha256(text.encode()).hexdigest() != expected:
            raise ValueError("Test gene membership differs")
    print(task.key, seed, ref["label_check"], "test IDs verified, partition labels and edge digests verified" if expected else "counts only",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--seed", choices=("42", "456", "1024"))
    args = parser.parse_args()
    root = args.root.resolve()
    if root.is_relative_to(ROOT):
        parser.error("Choose the private working directory")
    check_sources(root)
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1")
    sys.path.insert(0, str(root / "encoder_baselines/seqnetexpr_extension"))
    from protocol import TASKS as native, add_project_imports
    add_project_imports()
    import torch
    torch.set_num_threads(1)
    refs = {(i["task"], i["seed"]): i for i in rows("input_check.csv")}
    for s in rows("splits.csv"):
        key, seed = s["task"], s["seed"]
        if (args.task and key != args.task) or (args.seed and seed != args.seed):
            continue
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            validate(native[key], s, refs[key, seed], Path(tmp) / "audit")
        gc.collect()


if __name__ == "__main__":
    main()
