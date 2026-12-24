"""Print a staged checklist for one task or the full study. No commands are executed."""
import argparse
from pathlib import Path
import shlex

from .comparisons import read_json
from .inputs import species_for
from .reproduce import SEEDS, TASKS
from .windows import HISTORY, RECIPES


def steps(tasks, parent, archive=None, raw=None, comparisons=False, reference_enformer=False, source=None):
    work = str(parent / "all")
    species = {}
    for t in tasks:
        species.setdefault(TASKS[t]["species"], t)
    primary = dict(species)
    if {"human", "mouse"} <= species_for(tasks):
        primary.setdefault("human", "human_a")
        primary.setdefault("mouse", "mouse_a")
    yield "comparisons", "init", "--root", str(parent)
    subset = [] if set(tasks) == set(TASKS) else ["--task", *tasks]
    flags = [*subset, "--comparisons"] if subset and comparisons else subset
    origin = ("--source", str(source)) if source else ()
    yield "assets", "restore", "--root", work, *flags, *origin
    yield "assets", "verify", "--root", work, *flags
    if comparisons:
        yield "comparisons", "inputs", "--root", str(parent), *subset
        if "human" in species:
            extra = ["--source", str(raw)] if raw else ["--download-gtex"]
            yield "assets", "expression", "--root", work, "--gtex-only", *extra
    for sp in primary:
        if sp not in ("rice", "zebrafish", "crayfish") or (comparisons and sp == "crayfish"):
            yield "assets", "genome", "--root", work, "--species", sp
    selected = [(k, r) for k, r in RECIPES.items() if comparisons and r["species"] in species]
    weights = sorted({TASKS[t]["encoder"] for t in primary.values()} | {r["model"] for k, r in selected})
    include_enformer = comparisons and bool(set(species) & {"human", "mouse"})
    if include_enformer and not reference_enformer:
        weights.append("enformer")
    if set(weights) == {r["model"] for r in RECIPES.values()} | {"nt", "agront", "enformer"}:
        weights = ["all"]
    elif set(weights) == {"nt", "agront"}:
        weights = ["main"]
    if weights:
        extra = ("--archive", str(archive)) if archive else ()
        yield "assets", "weights", "--root", work, "--encoder", *weights, *extra
    for sp, t in primary.items():
        yield "assets", "preflight", "--root", work, "--task", t
        yield "extract", "--root", work, "--task", t, "--run"
        yield "assets", "features", "--root", work, "--task", t
    for t in tasks:
        for seed in SEEDS:
            yield "train", "--root", work, "--task", t, "--seed", str(seed)
    if comparisons:
        for sp, t in species.items():
            yield "prepare", "ml", "--root", work, "--species", sp, "--run"
            yield "prepare", "baseline", "--root", work, "--species", sp, "--run"
            yield "prepare", "verify", "--root", work, "--species", sp
            if sp in ("human", "mouse"):
                if reference_enformer:
                    yield "enformer", "reference", "--root", work, "--species", sp
                    yield "enformer", "check", "--root", work, "--species", sp
                else:
                    yield "enformer", "extract", "--root", work, "--species", sp, "--run"
            if sp in ("ara", "zea", "sor", "sol"):
                yield "prepare", "windows", "--root", work, "--species", sp, "--run"
        for key, rec in selected:
            model, sp = key.split("/")
            yield "extract", "--root", work, "--task", species[sp], "--encoder", model, "--run"
            yield "windows", "--root", str(parent), "--model", model, "--species", sp, *(
                ["--controls"] if key in HISTORY else [])
        for task in tasks:
            yield "check_baselines", "--root", str(parent), "--task", task
        if set(tasks) == set(TASKS):
            for sp in species:
                yield "check_network", "--root", str(parent), "--species", sp
        else:
            for task in tasks:
                yield "check_network", "--root", str(parent), "--task", task
        for key in read_json("baselines.json"):
            task, method = key.split("/")
            if task in tasks:
                yield "comparisons", "baseline", "--root", str(parent), "--task", task, "--method", method


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True, choices=[*TASKS, "all"])
    p.add_argument("--root", type=Path, required=True, help="New parent of all/ and operations/")
    p.add_argument("--source", type=Path, help="Directory containing authorized assembled study inputs")
    p.add_argument("--archive", type=Path, help="Single private provider ZIP instead of provider downloads")
    p.add_argument("--raw", type=Path, help="Local GTEx v11 .gct.gz, raw directory or private ZIP")
    p.add_argument("--resume", action="store_true", help="Print resumable curl commands for genome downloads")
    p.add_argument("--comparisons", action="store_true")
    p.add_argument("--reference-enformer", action="store_true",
                   help="Use the original Enformer matrices supplied with the inputs")
    args = p.parse_args(argv)
    tasks = list(TASKS) if args.task == "all" else [args.task]
    print("# Checklist only. Review the environment and disk requirements before running any line.")
    print("# Extraction runs real inference. --check-only validates inputs. Other training lines are previews.")
    if args.comparisons and not args.raw and any(TASKS[t]["species"] == "human" for t in tasks):
        print("# Human 3 kb uses the official GTEx v11 matrix (2.64 GB). Use --raw PATH for a local file.")
    if not args.source:
        print("# For a public checkout, add --source PATH to the asset restore step.")
    for cmd in steps(tasks, args.root, args.archive, args.raw, args.comparisons, args.reference_enformer,
                     source=args.source):
        if args.resume and cmd[:2] == ("assets", "genome"):
            cmd = (*cmd, "--resume")
        if cmd[0] == "train":
            print(shlex.join(["python", "-m", "seqnetexpr.train", *cmd[1:], "--check-only"]))
        if "--encoder" in cmd and "caduceus_ph" in cmd and cmd[0] == "extract":
            print("# Use the compiled Caduceus runtime specifically for this extraction.")
        if "--encoder" in cmd and "plantcad2" in cmd and cmd[0] == "extract":
            print("# Use the separate PlantCAD2 runtime described in docs/cache_replay.md.")
        print(shlex.join(["python", "-m", "seqnetexpr." + cmd[0], *cmd[1:]]))
    if args.comparisons:
        print("# Select graph and ablation records via docs/comparisons.md. Some use shared training batches.")


if __name__ == "__main__":
    main()

