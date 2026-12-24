"""Offline evidence checks and command previews. No native program is executed."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import statistics
from collections import Counter, defaultdict

from .reproduce import ROOT, SOURCE, CONFIG, SEEDS, TASKS, check_sources, initialise, rows

AUX = ROOT / "comparisons"
METRICS = ("r2", "pearson", "spearman")
SCOPES = {"fig3": 280, "network": 770, "architecture": 591,
          "extensions": 316, "plantgfm_followup": 126}
CONTROL = Path("operations/backbone_controls_20261210")


def read_json(name):
    return json.loads((CONFIG / name).read_text(encoding="utf-8"))


def require(ok, description):
    if not ok:
        raise ValueError(description)


def check_files(folder=AUX):
    for entry in rows("comparison_files.csv"):
        path = folder / entry["path"]
        data = path.read_bytes()
        require(hashlib.sha256(data).hexdigest() == entry["sha256"], path)
        if entry["change"] == "exact":
            require(entry["source_sha256"] == entry["sha256"], path)
        else:
            require(entry["change"] in ("path_only", "replay_adapter") and
                    len(bytes.fromhex(entry["source_sha256"])) == 32, path)
        if path.suffix == ".py":
            compile(data, str(path), "exec")


def stage(root):
    root = root.resolve()
    require(not root.exists() and not root.is_relative_to(ROOT), "Use a new external directory")
    check_files()
    initialise(root / "all")
    for entry in rows("comparison_files.csv"):
        target = root / entry["path"]
        target.parent.mkdir(exist_ok=True, parents=True)
        with target.open("xb") as out:
            out.write((AUX / entry["path"]).read_bytes())
    check_files(root)


def verify_inputs(root, tasks=None):
    items = rows("baseline_inputs.csv") + rows("restored_inputs.csv")
    if tasks:
        from .assets import ASSETS, check_file, safe
        from .inputs import select
        prepared = select(ASSETS, tasks, comparisons=True)
        paths = {rec["file"] for rec in prepared}
        items = [row for row in items if row["input_file"] in paths]
        # The historical 24-file overlay only covers humans, mice and crayfish.
        if not items:
            for rec in prepared:
                check_file(safe(root / "all", rec["file"]), rec)
            print(len(prepared), "task input files verified. No extra historical manifests for this task.")
            return
    failures = []
    for item in items:
        path = root / "all" / item["input_file"]
        if (not path.is_file() or path.stat().st_size != int(item["bytes"])
                or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]):
            failures.append(item["input_file"])
    require(not failures, "Missing or different files: " + ", ".join(failures))
    print(len(items), "historical input files verified")


def verify_cache(root, model, species):
    """Check existing private cache chunks only. Do not load tensors or create a marker."""
    key = model + "/" + species
    files = read_json("control_cache_sha256.json")[key]
    folder = root / CONTROL / "features" / key
    require({p.name for p in folder.glob("chunk_*.pt")} == set(files) - {"config.json"},
            f"Cache inventory differs for {key}")
    for name, expected in files.items():
        with (folder / name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        require(actual == expected, f"Cache mismatch {key}/{name}")
    print(key, len(files), "files verified")


def validate():
    check_sources(SOURCE)
    check_files()
    baselines = read_json("baselines.json")
    commands = read_json("comparison_commands.json")
    for key, job in baselines.items():
        require(key.split("/")[0] in TASKS and (SOURCE / job["script"]).is_file(), key)
    for key, job in commands.items():
        path = Path(job["script"])
        native = SOURCE / path.relative_to("all") if path.parts[0] == "all" else AUX / path
        uid = hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:16]
        require(native.is_file() and uid == key, key)
    scores = rows("baseline_runs.csv")
    expected = Counter((k, s) for k in baselines for s in SEEDS)
    require(len(baselines) == 212 and expected == Counter(
        (x["task"] + "/" + x["method"], int(x["seed"])) for x in scores), "Baseline coverage")
    paper = rows("table_s2.csv")
    trials = defaultdict(list)
    for row in scores + rows("reference_runs.csv"):
        trials[row["task"], row.get("method", "seqnetexpr")].append(row)
    require(len(paper) == 238 and set(trials) == {(x["task"], x["method"]) for x in paper},
            "Table S2 coverage")
    for item in paper:
        key = item["task"], item["method"]
        for field in METRICS:
            values = [float(t[field]) for t in trials[key]]
            require(len(values) == 3 and
                    abs(statistics.mean(values) - float(item[field + "_mean"])) <= 0.00005001
                    and abs(statistics.stdev(values) - float(item[field + "_sd"])) <= 0.00005001,
                    f"Table S2 mismatch for {key} {field}")
    runs = rows("comparison_runs.csv")
    for row in scores + runs:
        require(len(bytes.fromhex(row["source_sha256"])) == 32 and
                all(math.isfinite(float(row[k])) for k in METRICS), "Invalid source or metric")
    groups = defaultdict(dict)
    for row in runs:
        series, seed = row["series"], int(row["seed"])
        require(seed not in groups[series] and row["launch"] in commands, series)
        require(json.loads(row["settings"]).get("seed", seed) == seed, series)
        groups[series][seed] = row
    index = rows("comparison_index.csv")
    require(Counter(x["scope"] for x in index) == SCOPES, "Missing table rows")
    selectors = ("scope", "task", "backbone", "condition", "architecture")
    require(len({tuple(x[k] for k in selectors) for x in index}) == len(index),
            "Comparison selector matches more than one result series")
    require(set(groups) == {x["series"] for x in index} and
            set(commands) == {x["launch"] for x in index}, "Unlinked records")
    for item in index:
        series = item["series"]
        values = groups[series]
        require(item["task"] in TASKS and set(values) == set(SEEDS), series)
        for k in METRICS:
            x = [float(values[s][k]) for s in SEEDS]
            require(all(t["launch"] == item["launch"] for t in values.values()) and
                    abs(float(item[k + "_mean"]) - statistics.mean(x)) < 2e-6 and
                    abs(float(item[k + "_sd"]) - statistics.stdev(x)) < 2e-6, series)
    s8 = rows("manuscript_s8.csv")
    tasks_by_series = defaultdict(set)
    for item in index:
        tasks_by_series[item["series"]].add(item["task"])
    require(len(s8) == 538 and len({item["sheet_row"] for item in s8}) == 538 and
            all(item["task"] in tasks_by_series[item["source_series"]] and
                item["candidates"] == "1" for item in s8) and
            Counter(item["task"] for item in s8 if item["task"].startswith("crayfish_")) ==
            {"crayfish_a": 90, "crayfish_b": 90}, "Invalid manuscript Table S8 mapping")
    print(f"{len(scores)} baseline records, {len(index)} table entries, "
          f"{len(runs)} distinct graph and architecture result paths checked")


def preview(job, root, baseline=False):
    base = root.resolve() / "all" if baseline else root.resolve()
    require(not base.is_relative_to(ROOT), "Use an external working directory")
    cwd = base / job["cwd"]
    env = [f"{k}={v}" for k, v in job["env"].items()]
    script = base / job["script"]
    if job["script"] == (CONTROL / "train_missing.py").as_posix():
        species, model = job["args"][:2]
        loc = base / CONTROL
        if (loc / "features" / model / species / "reproduction_verified.json").is_file():
            from .windows import driver_bytes
            script = loc / "train_rebuilt.py"
            require(script.read_bytes() == driver_bytes(base), "Local control adapter differs")
            print("# Checked local extraction. Revalidates the receipt before fitting.")
        elif not (loc / "features" / model / species / "archive_verified.json").is_file():
            print("# Prepare first: python -m seqnetexpr.windows --controls --root",
                  shlex.quote(str(base)), "--species", species, "--model", model)
    args = ["python", "-B", Path(os.path.relpath(script, cwd)).as_posix(), *job["args"]]
    print("# Command preview. Supply inputs first and use an isolated working tree.")
    if job["note"]:
        print("#", job["note"])
    print("cd", shlex.quote(cwd.as_posix()), "&&", shlex.join((["env"] + env if env else []) + args))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("check")
    for name in ("init", "inputs", "cache", "baseline", "graph"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--root", type=Path, required=True)
        if name == "cache":
            cmd.add_argument("--model", required=True)
            cmd.add_argument("--species", required=True)
        if name == "inputs":
            cmd.add_argument("--task", nargs="+", choices=TASKS)
        if name in ("baseline", "graph"):
            cmd.add_argument("--task", choices=TASKS, required=True)
        if name == "baseline":
            cmd.add_argument("--method", required=True)
        if name == "graph":
            cmd.add_argument("--scope", choices=SCOPES, required=True)
            cmd.add_argument("--backbone", required=True)
            cmd.add_argument("--condition", required=True)
            cmd.add_argument("--architecture")
    args = parser.parse_args()
    if args.action == "check":
        validate()
    elif args.action == "init":
        stage(args.root)
    elif args.action == "inputs":
        verify_inputs(args.root, args.task)
    elif args.action == "cache":
        verify_cache(args.root, args.model, args.species)
    elif args.action == "baseline":
        job = read_json("baselines.json").get(args.task + "/" + args.method)
        if job is None:
            parser.error("No archived baseline for this task and method")
        preview(job, args.root, True)
    else:
        keys = ["scope", "task", "backbone", "condition"]
        if args.architecture is not None:
            keys.append("architecture")
        hits = [x for x in rows("comparison_index.csv")
                if all(x[k] == getattr(args, k) for k in keys)]
        if len(hits) != 1:
            parser.error(f"{len(hits)} matches. Check comparison_index.csv and --architecture.")
        print("#", hits[0]["series"])
        preview(read_json("comparison_commands.json")[hits[0]["launch"]], args.root)


if __name__ == "__main__":
    main()
