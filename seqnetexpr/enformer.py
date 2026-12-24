"""Replay the two historical Enformer extraction stages without fitting a head."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .assets import ASSETS, check_file, digest, files_for_genome, install, safe
from .reproduce import CONFIG, ROOT, check_sources, launch

SPEC = json.loads((CONFIG / "enformer.json").read_text())
PROVIDER = SPEC["provider"]
REV = SPEC["revision"]
STORE = Path("pretrain_model/enformer-official-rough")
BASE = Path("new_human_mouse/UpdatedBaselines")
CACHE = BASE / "enformer_features_cache"


def stage_hub(root, fetch=False):
    """Use a local Hub layout. The provider ID controls the original TF gamma branch."""
    hub = safe(root, ".seqnetexpr/enformer/hub")
    model = safe(hub, "models--" + PROVIDER.replace("/", "--"))
    for name, record in SPEC["files"].items():
        path = safe(root, STORE / REV / name)
        if fetch and not path.exists():
            from huggingface_hub import hf_hub_download
            src = Path(hf_hub_download(PROVIDER, name, revision=REV))
            copy_verified(src, path, record)
        check_file(path, record)
        target = safe(model, Path("snapshots") / REV / name)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            try:
                os.link(path, target)
            except OSError:
                copy_verified(path, target, record)
        check_file(target, record)
    snapshot = model / "snapshots" / REV
    if {p.name for p in snapshot.iterdir()} != set(SPEC["files"]):
        raise ValueError("Unexpected model files in the isolated Enformer snapshot")
    data = REV.encode()
    install(safe(model, "refs/main"), {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()},
            lambda out: out.write(data))
    return {"HF_HOME": str(hub.parent), "HF_HUB_CACHE": str(hub),
            "HUGGINGFACE_HUB_CACHE": str(hub), "TRANSFORMERS_CACHE": str(hub),
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


def copy_verified(src, dest, record):
    def write(out):
        with src.open("rb") as stream:
            shutil.copyfileobj(stream, out, 1024**2)
    install(dest, record, write)


def verify_equivalence(root):
    import torch
    from safetensors import safe_open
    stage_hub(root)
    alt = SPEC["alternative"]
    p = safe(root, STORE / SPEC["comparison_revision"] / "model.safetensors")
    check_file(p, alt)
    weights = torch.load(root / STORE / REV / "pytorch_model.bin", map_location="cpu",
                         weights_only=True, mmap=True)
    with safe_open(p, framework="pt", device="cpu") as z:
        keys, meta = set(z.keys()), z.metadata()
        extra = set(weights) - keys
        if (not keys <= set(weights) or len(weights) != SPEC["parameter_names"] or
                len(keys) != SPEC["stored_tensors"] or len(extra) != SPEC["aliases"]):
            raise ValueError("Unexpected parameter inventory")
        for key, x in weights.items():
            target = key if key in keys else meta[key]
            y = z.get_tensor(target)
            if (x.dtype != y.dtype or x.shape != y.shape or not torch.equal(x, y)
                    or (key in extra and weights[target].data_ptr() != x.data_ptr())):
                raise ValueError("Parameter disagreement: " + key)
    print("Identical parameter values", len(weights), "including", len(extra), "aliases")


def check_runtime():
    from importlib.metadata import distribution
    for package, version in SPEC["versions"].items():
        if distribution(package).version.split("+")[0] != version:
            raise ValueError(f"Expected {package}=={version}")
    for name, sha in SPEC["library_hashes"].items():
        pkg = "enformer-pytorch" if name.startswith("enformer_") else "transformers"
        if digest(Path(distribution(pkg).locate_file(name))) != sha:
            raise ValueError("Historical loader or gamma table differs: " + name)


def probe_loader(root):
    """Use an isolated interpreter so the provider cannot inherit a previously imported Hub cache."""
    check_runtime()
    env = dict(os.environ, **stage_hub(root), CUDA_VISIBLE_DEVICES="")
    subprocess.run([sys.executable, "-B", "-c",
                    "from seqnetexpr.enformer import check_loaded_model; check_loaded_model()"],
                   cwd=ROOT, env=env, check=True)


def check_loaded_model():
    from enformer_pytorch import from_pretrained
    from enformer_pytorch.modeling_enformer import Attention
    model = from_pretrained(PROVIDER).eval()
    blocks = [m for m in model.modules() if isinstance(m, Attention)]
    if model.config._commit_hash != REV:
        raise ValueError("Loaded an unexpected Enformer revision")
    if not blocks or len(blocks) != model.config.depth or not all(m.use_tf_gamma for m in blocks):
        raise ValueError("Unexpected Enformer attention or TF gamma configuration")
    print("Loaded Enformer on CPU", REV, "TF gamma enabled in", len(blocks), "attention blocks")


class FeatureMismatch(ValueError):
    """The matrix is well formed but differs from the reference values."""


def check_features(root, sp):
    import numpy as np
    import torch
    name = CACHE / (sp + "_enformer_features.pt")
    ref = safe(root, Path("cache_reference") / name)
    check_file(ref, next(x for x in ASSETS if x["file"] == "cache_reference/" + name.as_posix()))
    old, new = [torch.load(p, map_location="cpu", weights_only=False) for p in (ref, safe(root, name))]
    target = SPEC["features"][sp]
    for sample in (old, new):
        ids = ("\n".join(sample["gene_ids"]) + "\n").encode()
        arr = sample["features"]
        if (hashlib.sha256(ids).hexdigest() != target["ordered_ids_sha256"] or
                arr.shape != (target["rows"], target["channels"]) or arr.dtype != np.float32 or
                not np.isfinite(arr).all() or sample["species"] != sp or sample["center_bin"] != 448 or
                sample["input_sequence_length"] != 196608 or
                [sample["cage_start"], sample["cage_end"]] != target["cage"]):
            raise ValueError("Wrong IDs, tracks or feature matrix: " + sp)
    if hashlib.sha256(old["features"].tobytes()).hexdigest() != target["feature_sha256"]:
        raise ValueError("Historical reference matrix differs")
    diff = np.abs(old["features"] - new["features"])
    norm = np.linalg.norm(old["features"].astype(np.float64))
    print(sp, new["features"].shape, "max_abs_diff", float(diff.max()),
          "mean_abs_diff", float(diff.mean(dtype=np.float64)),
          "relative_l2", float(np.linalg.norm(diff.astype(np.float64)) / norm) if norm else None,
          "exact", bool(not diff.any()), flush=True)
    if diff.any():
        raise FeatureMismatch("Enformer values differ for " + sp)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fetch", "stage", "equivalence", "probe", "reference", "extract", "check"])
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--species", choices=["human", "mouse", "all"], default="all")
    parser.add_argument("--run", action="store_true", help="Execute extraction rather than print the commands")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if root.is_relative_to(ROOT):
        parser.error("Choose the separate initialized all/ directory")
    check_sources(root)
    if args.action in ("stage", "fetch"):
        stage_hub(root, args.action == "fetch")
        print("Pinned", PROVIDER, REV)
        return
    if args.action == "equivalence":
        return verify_equivalence(root)
    if args.action == "probe":
        return probe_loader(root)
    species = list(SPEC["features"]) if args.species == "all" else [args.species]
    if args.action == "extract":
        env = {}
        if args.run:
            for sp in species:
                for rec in files_for_genome(sp):
                    check_file(safe(root, rec["path"]), rec)
                for folder, suffix in ((CACHE, "_enformer_features.pt"),
                                       (BASE / "enformer_sequence_cache", "_enformer_inputs.pt")):
                    dest = safe(root, folder / (sp + suffix))
                    if dest.exists():
                        raise FileExistsError(f"Use a clean extraction root: {dest}")
            check_runtime()
            env = stage_hub(root)
        opts = ["--species", args.species]
        seqs = "UpdatedBaselines/enformer_sequence_cache"
        launch(root, "new_human_mouse/prepare_enformer_sequences.py",
               opts + ["--output_dir", seqs], "new_human_mouse", env, args.run)
        launch(root, "new_human_mouse/extract_enformer_features_from_cache.py",
               opts + ["--input_dir", seqs, "--output_dir", "UpdatedBaselines/enformer_features_cache",
                       "--batch_size", "1"], "new_human_mouse", env, args.run)
        if not args.run:
            return
    differences = []
    for sp in species:
        if args.action == "reference":
            name = CACHE / (sp + "_enformer_features.pt")
            src = "cache_reference/" + name.as_posix()
            rec = next(x for x in ASSETS if x["file"] == src)
            check_file(safe(root, src), rec)
            copy_verified(root / src, safe(root, name), rec)
            print("Using historical matrix", sp)
        else:
            try:
                check_features(root, sp)
            except FeatureMismatch:
                differences.append(sp)
    if differences:
        raise FeatureMismatch("Enformer values differ for " + ", ".join(differences) +
                              ". Keep the fresh files. For exact baseline inputs use the "
                              "reference command in a separate restored workspace.")


if __name__ == "__main__":
    main()

