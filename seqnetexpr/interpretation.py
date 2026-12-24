"""Check the retained analysis code and trace manuscript panels without executing it."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil

from .reproduce import CONFIG, ROOT, SOURCE, check_sources, rows

ANALYSIS = ROOT / "interpretation"


def sha(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_source(original, item):
    """Verify the old file and replay the recorded excerpts and scope edits bytewise."""
    data = original.read_bytes()
    if hashlib.sha256(data).hexdigest() != item["source_sha256"]:
        raise ValueError(f"Original source changed: {original}")
    if item["source_lines"] != "all":
        lines = data.splitlines(keepends=True)
        chunks = []
        for span in item["source_lines"].split(","):
            parts = span.split("-")
            chunks.extend(lines[int(parts[0]) - 1:int(parts[-1])])
        data = b"".join(chunks)
    for before, after in json.loads(item["entry_edits"]):
        if data.count(before.encode()) != 1:
            raise ValueError(f"Unexpected scope edit in {original}")
        data = data.replace(before.encode(), after.encode())
    if data != (ANALYSIS / item["script"]).read_bytes():
        raise ValueError(f"Source excerpt differs: {original}")


def verify_tree():
    check_sources(SOURCE)
    manifest = rows("interpretation.csv")
    files = {p.relative_to(ANALYSIS).as_posix() for p in ANALYSIS.rglob("*.py")}
    if len(manifest) != len(files) or files != {r["script"] for r in manifest}:
        raise ValueError("Interpretation inventory differs from the manifest")
    symbols = {}
    for item in manifest:
        file = ANALYSIS / item["script"]
        if not file.resolve().is_relative_to(ANALYSIS) or sha(file) != item["sha256"]:
            raise ValueError(f"Analysis source mismatch in {file}")
        if (item["change"] == "exact") != (item["sha256"] == item["source_sha256"]):
            raise ValueError(file)
        data = file.read_bytes()
        compile(data, str(file), "exec")
        tree = ast.parse(data)
        symbols[item["script"]] = {n.name for n in ast.walk(tree)
                                   if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
    figures = json.loads((CONFIG / "figures.json").read_text(encoding="utf-8"))
    for row in rows("interpretation_panels.csv"):
        path = row["script"]
        if row["figure"] not in figures or path not in symbols:
            raise ValueError(path)
        # The exact script calls check_one from its sibling full_edges module.
        if path.endswith("/exactcode.py"):
            path = path.replace("exactcode.py", "full_edges.py")
        if not set(row["symbol"].split(".")) <= symbols[path]:
            raise ValueError(f"Missing callable for panel {row['figure']}{row['panel']}")
    return manifest


def stage(directory):
    manifest = verify_tree()
    directory = directory.resolve()
    if directory.exists() or directory.is_relative_to(ROOT):
        raise ValueError("Supply a new analysis directory outside the checkout")
    directory.mkdir(parents=True)
    for base, records, target in ((SOURCE, rows("source_files.csv"), directory / "all"),
                                  (ANALYSIS, manifest, directory)):
        for entry in records:
            out = target / entry["script"]
            if out.exists() or not out.resolve().is_relative_to(directory):
                raise ValueError(out)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(base / entry["script"], out)
    return directory


def verify_artifacts(root, kind):
    if kind == "inputs":
        items = {x["file"]: x["sha256"] for x in rows("interpretation_inputs.csv")}
    else:
        items = {x["result"]: x["result_sha256"] for x in rows("interpretation_panels.csv")}
    errors = [path for path, expected in items.items()
              if not (root / path).is_file() or sha(root / path) != expected]
    if errors:
        raise ValueError("Missing or changed files: " + ", ".join(errors))
    print(len(items), kind, "matched the original archive")


def check_model_pairs(root):
    """Validate an authorized private replay tree before using the archived analysis heads."""
    from .assets import safe, verify_features
    root = root.resolve()
    if root.is_relative_to(ROOT):
        raise ValueError("Keep fitted models outside the repository")
    records = rows("interpretation_inputs.csv")
    required = {"best.pt", "test_predictions.csv", "split_manifest.csv"}
    files = [r for r in records if Path(r["file"]).name in required]
    for row in files:
        path = safe(root, row["file"])
        if not path.is_file() or sha(path) != row["sha256"]:
            raise ValueError("Missing or changed private model input: " + row["file"])
    count = sum(Path(r["file"]).name == "best.pt" for r in files)
    if count != 23:
        raise ValueError(f"Expected 23 historical checkpoints, found {count}")
    for task in ("human_a", "zea_leaf_b", "crayfish_a"):
        verify_features(root / "all", task, require_reference=True)
    print("23 archived checkpoints, saved predictions, complementary splits and 5 feature tensors verified.")


def check_table(file):
    """Identify a plot table or an exact replay export by its original bytes."""
    fingerprint = sha(file)
    hits = [panel_id(row) for row in rows("interpretation_panels.csv")
            if fingerprint in (row["table_sha256"], row["workstation_sha256"])]
    if not hits:
        raise ValueError("This file does not match an archived panel table.")
    return hits


def panel_id(row):
    return row["figure"] + ("" if row["panel"] == "full" else row["panel"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--init", type=Path, help="Copy programs into a new private workspace")
    group.add_argument("--inputs", type=Path, help="Check recorded private inputs and QC files")
    group.add_argument("--model-pairs", type=Path, help="Require original features with the 23 archived heads")
    group.add_argument("--results", type=Path, help="Check original private analysis outputs")
    group.add_argument("--originals", type=Path, help="Compare retained lines to the lab originals")
    group.add_argument("--table", type=Path, help="Identify an original workstation result table")
    group.add_argument("--panel", help="Show a panel, e.g. 5b, 6h, 7g or S10")
    args = parser.parse_args()
    if args.init:
        print("Analysis programs staged at", stage(args.init))
        return
    manifest = verify_tree()
    if args.model_pairs:
        check_model_pairs(args.model_pairs)
    elif args.inputs or args.results:
        verify_artifacts(args.inputs or args.results, "inputs" if args.inputs else "results")
    elif args.originals:
        lab = [item for item in manifest if item["source"] == "lab"]
        for item in lab:
            check_source(args.originals / item["script"], item)
        print(len(lab), "lab originals matched. The workstation exactcode.py is checked separately.")
    elif args.table:
        print("Table matches", ", ".join(check_table(args.table)))
    elif args.panel:
        hits = [row for row in rows("interpretation_panels.csv") if panel_id(row) == args.panel]
        if len(hits) != 1:
            parser.error("Select one panel from configs/interpretation_panels.csv")
        print(json.dumps(hits[0], indent=2, ensure_ascii=False))
    else:
        print("Verified", len(manifest), "analysis files")
        for row in rows("interpretation_panels.csv"):
            print(panel_id(row), row["analysis"], row["target"], row["component"])


if __name__ == "__main__":
    main()
