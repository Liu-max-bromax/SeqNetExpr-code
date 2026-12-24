"""Validate newly built frozen caches. Never fit or issue a historical transfer marker."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from .assets import digest, safe
from .comparisons import CONTROL, check_files, read_json, require
from .reproduce import EXTENSION, ROOT, WEIGHTS

RECIPES = read_json("cache_recipes.json")
HISTORY = read_json("control_cache_sha256.json")
EXT_ROOT = Path("operations/seqnetexpr_backbone_extension/real_run_20261208")


def native_dir(root, model, sp):
    if model in EXTENSION:
        return root / EXT_ROOT / model / "features" / model / sp
    if sp in ("rice", "zebrafish"):
        return root / "all" / ("new_" + sp) / "prepared/backbone_windows" / model / sp
    return root / "all/encoder_baselines/features_masked_unk_v2" / model / sp


def chunks(r):
    for start in range(0, r["n_genes"], r["chunk_size"]):
        end = min(start + r["chunk_size"], r["n_genes"])
        yield f"chunk_{start:06d}_{end:06d}.pt", end - start


def validate_chunk(block, recipe, count):
    import torch
    sp, model = recipe["species"], recipe["model"]
    require((block["model"], block["species"]) == (model, sp), "Wrong cache group")
    ids, x = block["gene_ids"], block["window_x"]
    offsets, bp = block["offsets"], block["window_bp"]
    require(len(ids) == count and x.ndim == 2 and x.shape[1] == recipe["embedding_dim"],
            "Wrong count or embedding dimension")
    require(x.dtype == torch.float16 and torch.isfinite(x).all().item(), "Invalid features")
    require(offsets.dtype == torch.int64 and offsets.shape == (count + 1,) and
            offsets[0] == 0 and offsets[-1] == len(x) and (offsets.diff() > 0).all(),
            "Invalid gene offsets")
    require(bp.dtype == torch.int16 and bp.shape == (len(x), 2) and
            (bp[:, 1] > bp[:, 0]).all(), "Invalid base intervals")
    if model in ("dnabert2", "gena"):
        require(not ((bp[:, 0] < 3000) & (bp[:, 1] > 3000)).any(), "Window crosses junction")
    else:
        require(len(x) == count, "Expected one full sequence per gene")
    require((bp[offsets[:-1], 0] == 0).all() and (bp[offsets[1:] - 1, 1] == 6000).all(),
            "Missing sequence ends")
    changes = torch.nonzero(bp[1:, 0] != bp[:-1, 1], as_tuple=True)[0] + 1
    require(torch.equal(changes, offsets[1:-1]), "Gaps or overlaps in the 6 kb windows")
    if model not in EXTENSION:
        require(block["token_limit"] == recipe["token_limit"], "Unexpected tokenizer limit")
    return ids


def inspect(folder, recipe):
    import torch
    torch.set_num_threads(1)
    key = recipe["model"] + "/" + recipe["species"]
    meta = json.loads((folder / "config.json").read_text())
    if recipe["model"] in EXTENSION:
        fields = ("model", "species", "n_genes", "sequence_sha256", "batch_size",
                  "chunk_size", "embedding_dim", "checkpoint_manifest_sha256")
        if recipe["model"] == "caduceus_ph":
            require(meta.get("mamba_backend") == "compiled", "Expected the compiled Caduceus backend")
    else:
        fields = set(recipe) - {"batch_size", "chunk_size", "embedding_dim", "chunkset_sha256"}
    for field in fields:
        require(meta.get(field) == recipe[field], f"{key} differs at {field}")
    expected = dict(chunks(recipe))
    require({p.name for p in folder.glob("chunk_*.pt")} == set(expected), f"Wrong chunk set: {key}")
    ids = []
    hashes = {"config.json": digest(folder / "config.json")}
    for name, count in expected.items():
        path = folder / name
        block = torch.load(path, map_location="cpu", weights_only=True)
        ids.extend(validate_chunk(block, recipe, count))
        hashes[name] = digest(path)
    require(len(ids) == len(set(ids)) == recipe["n_genes"], "Missing or duplicate genes")
    signature = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    require(signature == recipe["gene_id_sha256"], f"Gene order mismatch: {key}")
    fingerprint = hashlib.sha256()
    for name in sorted(expected):
        fingerprint.update((name + " " + hashes[name] + "\n").encode())
    same = fingerprint.hexdigest() == recipe["chunkset_sha256"]
    print(key, len(expected), "chunks", len(ids), "genes. Archived chunk bytes identical:", same)
    return {"origin": "checked_local_extraction", "key": key, "gene_id_sha256": signature,
            "chunks_equal_to_archive": same, "sha256": hashes}


# Install a sibling of the unmodified research program. Change only the file admission guard.
GUARD = '    if not (features/model/sp/"archive_verified.json").is_file(): raise ValueError("Unverified cache")'
LOCAL = '''    import hashlib
    source = features/model/sp
    receipt = json.loads((source/"reproduction_verified.json").read_text())
    if receipt["origin"] != "checked_local_extraction" or receipt["key"] != model + "/" + sp:
        raise ValueError("Wrong local cache receipt")
    actual = {p.name for p in source.glob("chunk_*.pt")}
    if not actual or actual | {"config.json"} != set(receipt["sha256"]):
        raise ValueError("Different local cache inventory")
    for name in sorted(actual | {"config.json"}):
        with (source/name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != receipt["sha256"][name]:
                raise ValueError("Local cache changed after validation: " + name)'''


def driver_bytes(root):
    check_files(root)
    text = (root / CONTROL / "train_missing.py").read_text(encoding="utf8")
    require(text.count(GUARD) == 1, "Unexpected control script")
    return text.replace(GUARD, LOCAL).encode()


def link_controls(root, source, receipt):
    key = receipt["key"]
    require(key in HISTORY, "No completion batch for this cache")
    driver = safe(root, CONTROL / "train_rebuilt.py")
    content = driver_bytes(root)
    if driver.exists():
        require(driver.read_bytes() == content, "Existing control adapter differs")
    else:
        with driver.open("xb") as out:
            out.write(content)
    target = safe(root, CONTROL / "features" / key)
    if target.exists():
        require((target / "reproduction_verified.json").is_file(), "Keep historical caches separate")
        require(json.loads((target / "reproduction_verified.json").read_text()) == receipt,
                "Existing local cache has another identity")
        for name, sha in receipt["sha256"].items():
            require(digest(target / name) == sha, name)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        folder = Path(tmp) / "verified"
        folder.mkdir()
        for name in receipt["sha256"]:
            try:
                os.link(source / name, folder / name)
            except OSError:
                shutil.copyfile(source / name, folder / name)
        (folder / "reproduction_verified.json").write_text(json.dumps(receipt, indent=2))
        folder.rename(target)
    print("Local control cache", target)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="Parent of all/ and operations/")
    p.add_argument("--model", choices=sorted(WEIGHTS), required=True)
    p.add_argument("--species", required=True)
    p.add_argument("--controls", action="store_true", help="Stage checked features for matched controls")
    p.add_argument("--exact", action="store_true", help="Require historical serialized chunk hashes")
    args = p.parse_args(argv)
    root = args.root.resolve()
    key = args.model + "/" + args.species
    if root.is_relative_to(ROOT) or key not in RECIPES:
        p.error("Choose an external comparison workspace and a documented cache group")
    source = native_dir(root, args.model, args.species)
    require(source.resolve().is_relative_to(root), "Expected an extraction in this run")
    receipt = inspect(source, RECIPES[key])
    if args.exact:
        require(receipt["chunks_equal_to_archive"] is True, "No exact historical chunk match")
    if args.controls:
        link_controls(root, source, receipt)


if __name__ == "__main__":
    main()

