"""Dispatch original experiments in an isolated, untracked data tree."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from .weights import ENCODERS, verify

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs"
SOURCE = ROOT / "research"
WEIGHTS = json.loads((CONFIG / "encoder_paths.json").read_text())
TASKS = json.loads((CONFIG / "experiments.json").read_text())
SEEDS = (42, 456, 1024)
PLANTS = ("zea", "sol", "ara", "sor", "rice")
EXTENSION = ("plantgfm", "caduceus_ph")


def rows(name):
    with (CONFIG / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


RUNS = {(r["task"], int(r["seed"])): r for r in rows("reference_runs.csv")}


def check_sources(directory):
    for item in rows("source_files.csv"):
        file = directory / item["script"]
        if hashlib.sha256(file.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Original source mismatch: {file}")


def initialise(directory):
    check_sources(SOURCE)
    if directory.exists() or directory.is_relative_to(ROOT):
        raise ValueError("Use a new directory outside the checkout")
    directory.mkdir(parents=True)
    for row in rows("source_files.csv"):
        f = directory / row["script"]
        f.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SOURCE / row["script"], f)
    check_sources(directory)
    print(f"Original scripts copied to {directory}. Supply prepared inputs as in docs/inputs.md.")


def train_plan(task, seed):
    spec = TASKS[task]
    if (task, seed) not in RUNS:
        raise ValueError(f"Missing run: {task} {seed}")
    return spec["script"], [x.format(seed=seed) for x in spec["args"]], spec["env"]


def features(task, encoder=None):
    """One entry per original process. Cohorts and tissues share sequence caches."""
    spec = TASKS[task]
    species = spec["species"]
    enc = encoder or spec["encoder"]
    plant = species in PLANTS
    if enc not in WEIGHTS or (enc in ("agront", "plantcad2", "plantgfm") and not plant
                              or enc in ("nt", "hyenadna", "caduceus_ph") and plant):
        raise ValueError(f"Unsupported paper pairing: {enc}/{species}")
    recipe = json.loads((CONFIG / "cache_recipes.json").read_text()).get(enc + "/" + species)
    if enc in EXTENSION:
        path = "../operations/seqnetexpr_backbone_extension/real_run_20261208/" + enc + "/features"
        args = ["--model", enc, "--species", species, "--output-dir", path,
                "--batch-size", str(recipe["batch_size"]), "--chunk-size", str(recipe["chunk_size"])]
        return [("encoder_baselines/seqnetexpr_extension/encode.py", args, ".")]
    if enc not in ("nt", "agront"):
        if species in ("rice", "zebrafish"):
            f = ("new_rice/extract_rice_backbone.py" if plant
                 else "new_zebrafish/extract_fish_backbones.py")
            return [(f, ["--model", enc, "--batch-size", str(recipe["batch_size"]),
                         "--chunk-size", str(recipe["chunk_size"])], ".")]
        return [("encoder_baselines/extract_window_embeddings.py",
                 ["--model", enc, "--species", species, "--batch_size", str(recipe["batch_size"]),
                  "--chunk_size", str(recipe["chunk_size"])], ".")]
    if species in ("human", "mouse"):
        # The completed human run recorded batch 16 and chunk 256 in its progress JSON.
        first = (("cross_species_v2/extract_human_nt_embeddings_v2.py",
                  ["--batch_size", "16", "--chunk_size", "256"], ".")
                 if species == "human" else
                 ("human_mouse/go_to_embedding.py", [], "new_human_mouse"))
        return [first, ("new_human_mouse/extract_new_graph_context_embeddings.py",
                        ["--species", species], ".")]
    if species == "crayfish":
        cache = "new_crayfish/refseq_sequence_cache/"
        return [("new_crayfish/embed_refseq_nt_backbone.py", ["--batch_size", "16"], "."),
                ("new_crayfish/embed_refseq_nt.py",
                 ["--batch_size", "8", "--sequence_cache", cache + "string_ppi_neighbor_sequences_6000.tsv.gz",
                  "--output_dir", cache + "string_ppi_neighbor_embeddings"], ".")]
    if species == "zebrafish":
        return [("new_zebrafish/extract_nt_embeddings.py", [], ".")]
    if species == "rice":
        # The full extraction log records 64. The script default was 4.
        return [("new_rice/extract_agro_embeddings.py", ["--batch-size", "64"], ".")]
    return [("new_plant/go_to_agro_embedding.py", ["--species", species], "new_plant")]


def extension_manifest(encoder, target):
    original = (CONFIG / (encoder + "_source.json")).read_bytes()
    records = json.loads(original)
    if records["revision"] != ENCODERS[encoder]["revision"]:
        raise ValueError("Unexpected upstream revision")
    for r in records["files"]:
        if r["name"].startswith(".") or r["name"] == "README.md":
            continue
        f = target / r["name"]
        with f.open("rb") as h:
            if hashlib.file_digest(h, "sha256").hexdigest() != r["sha256"]:
                raise ValueError("Extension input mismatch: " + str(f))
    dest = target / "source_manifest.json"
    if dest.exists():
        if dest.read_bytes() != original:
            raise ValueError("Use a clean directory for this encoder")
        return
    with dest.open("xb") as h:
        h.write(original)


def stage(root, encoder, offline):
    """Keep the original single-model CLI on the same pinned file list as bulk downloads."""
    from .assets import restore_weights
    restore_weights(root, None, encoder, offline=offline)


def metadata(task, seed):
    return json.loads((CONFIG / "split_fingerprints.json").read_text(encoding="utf8"))[f"{task}/{seed}"]


def require_identity(path, reference):
    """Only exact archived bytes or a result with a matching run record is comparable."""
    from .assets import digest
    value = digest(path)
    if value == reference["source_sha256"]:
        return "archived result"
    side = path.with_name(path.name + ".seqnetexpr.json")
    if not side.is_file():
        raise ValueError("Unverified result. Supply the original record or the run metadata from this dispatcher.")
    facts = json.loads(side.read_text(encoding="utf8"))
    task, seed = reference["task"], int(reference["seed"])
    expected = {"task": task, "seed": seed, "result_sha256": value, "split": metadata(task, seed),
                "outputs": TASKS[task]["outputs"], "encoder": TASKS[task]["encoder"]}
    if any(facts.get(k) != v for k,v in expected.items()) or not facts.get("feature_files"):
        raise ValueError("Wrong task, seed, split, encoder or result checksum")
    return "run metadata checked"


def before_fit(root, task, seed):
    from .assets import verify_features
    features = verify_features(root, task)
    cmd = [sys.executable, "-B", "-m"]
    subprocess.run([*cmd, "paper.check_inputs", "--root", str(root), "--task", task,
                    "--seed", str(seed)], cwd=ROOT, check=True)
    if task in ("human_b", "mouse_b"):
        subprocess.run([*cmd, "paper.check_alternative_labels", "--root", str(root)], cwd=ROOT, check=True)
    return dict(task=task, seed=seed, split=metadata(task,seed), feature_files=features,
                outputs=TASKS[task]["outputs"], encoder=TASKS[task]["encoder"])


def score(record, reference):
    for key in ("model", "mode", "seed"):
        if str(record[key]) != str(reference[key]):
            raise ValueError(f"Wrong {key}: {record[key]} vs {reference[key]}")
    spec = TASKS[reference["task"]]
    for key in ("species", "tissue"):
        if key in record and record[key] != spec[key]:
            raise ValueError(f"Unexpected {key} for {reference['task']}")
    for name, value in (("learning_rate", 1e-4), ("weight_decay", 1e-3),
                        ("dropout", 0.3), ("patience", 15), ("epochs", 300)):
        if record["configuration"].get(name) != value:
            raise ValueError(f"Historical setting differs for {name}")
    metrics = record.get("macro_metrics", record.get("metrics"))
    n = metrics.get("n", metrics.get("num_samples", record.get("target_counts", {}).get("test")))
    if int(n) != int(reference["test_n"]):
        raise ValueError("Unexpected test count")
    delta = {}
    for key in ("r2", "pearson", "spearman"):
        val = metrics[key] if key in metrics else metrics[key + "_corr"]
        delta[key] = float(val) - float(reference[key])
    return delta


def encoder_environment(root, encoder):
    """Keep the PlantCAD2 native extensions out of every other Python process."""
    if encoder != "plantcad2":
        return {}
    runtime = root.parent / "operations" / "plantcad2_runtime"
    if not runtime.exists():
        return {}
    if not runtime.is_dir() or not runtime.resolve().is_relative_to(root.parent.resolve()):
        raise ValueError("Use a local PlantCAD2 installation in the comparison workspace")
    return {"PYTHONPATH": str(runtime.resolve())}


def launch(root, script, args, cwd, env, run):
    cmd = [sys.executable, "-B", str(root / script), *args]
    print("Working directory", root / cwd, flush=True)
    if env:
        print("Environment", env, flush=True)
    print(shlex.join(cmd), flush=True)
    if run:
        settings = os.environ.copy()
        for name in ("PLANT_EXPRESSION_SOURCE", "CRAYFISH_LABELS_FILE"):
            settings.pop(name, None)
        settings.update(env)
        subprocess.run(cmd, env=settings, cwd=root / cwd, check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("list")
    for action in ("init", "weights", "extract", "train", "compare"):
        p = sub.add_parser(action)
        p.add_argument("--root", type=Path, required=True, help="Private working directory")
        if action == "weights":
            p.add_argument("--encoder", choices=WEIGHTS, required=True)
            p.add_argument("--offline", action="store_true")
        if action in ("extract", "train", "compare"):
            p.add_argument("--task", choices=TASKS, required=True)
        if action == "extract":
            p.add_argument("--encoder", choices=WEIGHTS)
        if action in ("train", "compare"):
            p.add_argument("--seed", choices=SEEDS, type=int, required=True)
        if action in ("extract", "train"):
            mode = p.add_mutually_exclusive_group()
            mode.add_argument("--run", action="store_true", help="Execute instead of printing the plan")
            if action == "train":
                mode.add_argument("--check-only", action="store_true",
                                  help="Check real inputs and splits on CPU, then exit before fitting")
    a = parser.parse_args(argv)
    if a.action == "list":
        for task, spec in TASKS.items():
            print(task, spec["encoder"], spec["head"], spec["outputs"], spec["script"])
        return
    root = a.root.resolve()
    if a.action == "init":
        return initialise(root)
    if a.action == "weights" or getattr(a, "run", False) or getattr(a, "check_only", False):
        if root.is_relative_to(ROOT):
            parser.error("Use a separate private workspace created with init")
        check_sources(root)
    if a.action == "weights":
        return stage(root, a.encoder, a.offline)
    if a.action == "extract":
        enc = a.encoder or TASKS[a.task]["encoder"]
        plan = features(a.task, enc)
        if a.run:
            if enc == TASKS[a.task]["encoder"]:
                from .assets import preflight, verify_features
                preflight(root, a.task)
            verify(root / WEIGHTS[enc], ENCODERS[enc]["files"])
            if enc == "nt" and TASKS[a.task]["species"] == "mouse":
                # This historical program loops over both species in its cwd.
                seq = root / "new_human_mouse/precomputed_sequences_NT"
                if (seq / "human_sequences_NT_6kb.pt").exists():
                    parser.error("Use the isolated mouse inputs only. Human uses the v2 extractor.")
                if not (seq / "mouse_sequences_NT_6kb.pt").is_file():
                    parser.error("Missing original mouse sequence input")
        env = encoder_environment(root, enc)
        for script, args, cwd in plan:
            launch(root, script, args, cwd, env, a.run)
        if a.run and enc == TASKS[a.task]["encoder"]:
            verify_features(root, a.task)
        return
    ref = RUNS[a.task, a.seed]
    result = root / ref["result_file"]
    if a.action == "train":
        script, args, env = train_plan(a.task, a.seed)
        if (a.run or a.check_only) and result.parent.exists():
            raise FileExistsError(f"Use a fresh run directory: {result.parent}")
        if a.run or a.check_only:
            details = before_fit(root, a.task, a.seed)
        if a.check_only:
            print(f"Pre-training input checks passed for {a.task}, seed {a.seed}. No training started.")
            return
        launch(root, script, args, ".", env, a.run)
        if not a.run:
            print("Expected output", result)
            return
        from .assets import digest
        details["result_sha256"] = digest(result)
        with result.with_name(result.name + ".seqnetexpr.json").open("x", encoding="utf8") as handle:
            json.dump(details, handle, indent=2)
    identity = require_identity(result, ref)
    diff = score(json.loads(result.read_text(encoding="utf-8")), ref)
    print(json.dumps({"task": a.task, "seed": a.seed, "identity": identity, "new_minus_archived": diff},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

