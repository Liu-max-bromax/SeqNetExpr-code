"""Check both restored alternate cohorts using the original raw label functions."""
import argparse
import hashlib
from seqnetexpr.reproduce import rows
from pathlib import Path
import sys
import os
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", HF_HUB_OFFLINE="1")
    for item in rows("restored_inputs.csv"):
        path = root / item["input_file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Input checksum mismatch for {path}")
    journal = root / "journal_materials"
    for folder in [journal, journal / "human_hpa_trial", journal / "mouse_alt_expression"]:
        sys.path.insert(0, str(folder))
    import torch
    import numpy as np
    import run_hpa_trial as hpa
    import run_mouse_alt_trial as mouse
    import run_alt_expression_backbones as alt
    from train_backbone_comparison import build_task
    torch.set_num_threads(1)
    for sp, labels, replace, key in [
            ("human", hpa.hpa_labels(), hpa.replace_target_labels, "human_hpa"),
            ("mouse", mouse.labels_from_atlas()[0], mouse.fill_graph_task, "mouse_ebi")]:
        for seed in (42, 456, 1024):
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                task = build_task(sp, seed, Path(tmp) / "split")
                archived = dict(task)
                archived["indices"] = dict(task["indices"])
                alt.apply_manifest(archived, key, sp, seed)
                replace(task, labels, seed)
                for name in ("train", "val", "test"):
                    if set(task["indices"][name].tolist()) != set(archived["indices"][name].tolist()):
                        raise ValueError((sp, seed, name, "gene mismatch"))
                delta = torch.abs(task["labels_raw"] - archived["labels_raw"]).max().item()
                print("LABEL_CHECK", sp, seed, sum(len(t) for t in task["indices"].values()),
                      delta, flush=True)
                if not np.isfinite(delta) or delta > 1e-6:
                    raise ValueError("Label values differ from the archived manifest")


if __name__ == "__main__":
    main()
