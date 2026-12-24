"""Stage original split records and print training commands. Never run a training job."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil

from .assets import digest, safe
from .interpretation import stage
from .reproduce import ROOT, CONFIG

RECIPES = ROOT / "recipes"
FILES = json.loads((CONFIG/"analysis_recipes.json").read_text(encoding="utf8"))
TRAIN = "all/unified_interpretability/train_unified.py"
HUMAN_MAIZE = "operations/coding_oof_20261207"
CRAYFISH = "operations/crayfish_reaudit_20261209/models"


WINDOWS = "operations/gene_importance_20261128/dna_windows.csv"
PAIR_SHA256 = "08d70fed7c299472d2493357e1770666838e2505dc40cd073bc979e5f724fef7"


def commands(scope="all"):
    pair = scope != "crayfish"
    specs = json.loads((RECIPES / HUMAN_MAIZE / "folds.json").read_text()) if pair else []
    for species in (("human", "zea") if pair else ()):
        seeds = [str(row["seed"]) for row in specs if row["species"] == species]
        yield ["python", TRAIN, "--species", species, "--modes", "full_graph",
               "--seeds", *seeds, "--output-dir", HUMAN_MAIZE + "/models"]
    if scope == "human-maize":
        return
    yield ["python", TRAIN, "--species", "crayfish", "--modes", "full_graph",
           "--seeds", "42", "456", "1024", "--output-dir", CRAYFISH + "/original"]
    yield ["python", next(x["file"] for x in FILES if x["group"].startswith("training_excerpt")), "--fit"]


def prepare(directory, scope="all", windows=None, recipe_source=None):
    if windows is not None and scope != "human-maize":
        raise ValueError("--windows is only for the human-maize subset")
    selected = []
    pair_bytes = None
    for row in FILES:
        name = row["file"]
        if scope == "human-maize" and "crayfish" in name:
            continue
        if scope == "crayfish" and name != TRAIN and "crayfish" not in name:
            continue
        source = safe(RECIPES, name)
        if recipe_source is not None:
            external = safe(recipe_source, name)
            if external.is_file():
                source = external
        if name == WINDOWS and scope == "human-maize":
            # analyze_folds indexes rows by (species, seed, gene_id) for human and maize.
            # Preserve order, delimiters, CRLF and all fields byte-for-byte.
            if windows is not None:
                pair_bytes = windows.read_bytes()
            else:
                if digest(source) != row["sha256"]:
                    raise ValueError(name)
                header, *records = source.read_bytes().splitlines(keepends=True)
                pair_bytes = header + b"".join(b for b in records if b.startswith((b"human,", b"zea,")))
            if hashlib.sha256(pair_bytes).hexdigest() != PAIR_SHA256:
                raise ValueError("Unexpected human and maize window subset")
        elif digest(source) != row["sha256"]:
            raise ValueError(name)
        selected.append((row, source))
    dest = stage(directory)
    for row, source in selected:
        if row["group"] == "historical_qc":
            continue  # QC from a different model must not release a new job.
        f = safe(dest, row["file"])
        if f.exists() and row["file"] != TRAIN:
            raise FileExistsError(f)
        f.parent.mkdir(exist_ok=True, parents=True)
        if row["file"] == WINDOWS and pair_bytes is not None:
            f.write_bytes(pair_bytes)
        else:
            shutil.copyfile(source, f)
    print("Staged complete native trainer and fixed split inputs in", dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--scope", choices=["all", "human-maize", "crayfish"], default="all")
    parser.add_argument("--windows", type=Path, help="Authorized prefiltered human-maize window table")
    parser.add_argument("--recipe-source", type=Path, help="Authorized directory matching the recipe manifest")
    args = parser.parse_args()
    if (args.windows or args.recipe_source) and not args.init:
        parser.error("--windows and --recipe-source require --init")
    if args.init:
        prepare(args.init, args.scope, args.windows, args.recipe_source)
    print("Preview only. Run from the staged analysis root after installing model inputs.")
    for command in commands(args.scope):
        print(shlex.join(command))


if __name__ == "__main__":
    main()

