"""Per-task input inventory. This module never loads native experiment programs."""
import argparse
import json
from collections import Counter

from .reproduce import CONFIG, TASKS, rows


def species_for(tasks):
    selected = {TASKS[name]["species"] for name in tasks}
    # Both alternate label readers run in paper.check_alternative_labels.
    if {"human_b", "mouse_b"}.intersection(tasks):
        selected.update(("human", "mouse"))
    return selected


def select(records, tasks=None, comparisons=False):
    """Retain the native ordering. Files shared by tissues stay together."""
    if not tasks:
        return records
    selected = species_for(tasks)
    catalog = {x["file"]: x for x in rows("input_sources.csv") if x["collection"] == "bundle"}
    result = []
    for record in records:
        meta = catalog[record["file"]]
        if meta["role"] == "source":
            continue
        if not comparisons and meta["role"] in ("baseline", "cache"):
            continue
        if selected.intersection(meta["species"].split()):
            result.append(record)
    if not result:
        raise ValueError(f"No inputs for {tasks}")
    return result


def inventory():
    providers = json.loads((CONFIG / "data_providers.json").read_text(encoding="utf8"))
    metadata = rows("input_sources.csv")
    all_files = {}
    for key, filename in (("bundle", "assets.json"), ("raw", "private_expression_files.json"),
                          ("analysis", "analysis_recipes.json")):
        for rec in json.loads((CONFIG / filename).read_text(encoding="utf8")):
            if key == "analysis" and rec["file"].endswith(".py"):
                continue
            all_files[key, rec["file"]] = rec
    for rec in rows("genomes.csv"):
        all_files["genome", rec["path"]] = rec
    if (len(metadata) != len(all_files)
            or {(e["collection"], e["file"]) for e in metadata} != all_files.keys()):
        raise ValueError("Source catalog differs from the experimental manifests")
    species = {item["species"] for item in TASKS.values()}
    for e in metadata:
        keys = set(e["providers"].split())
        group = set(e["species"].split())
        if not keys or not keys <= providers.keys() or not group or not group <= species:
            raise ValueError(e)
        if ("cohortA" in keys or "cohortB" in keys or "groupmap" in keys) and "crayfish" not in group:
            raise ValueError(e)
    return providers, metadata, all_files


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", nargs="+", choices=TASKS)
    p.add_argument("--comparisons", action="store_true")
    p.add_argument("--files", action="store_true", help="Include installed paths and expected SHA-256 values")
    args = p.parse_args(argv)
    providers, records, files = inventory()
    if args.task:
        bundle = [e for e in records if e["collection"] == "bundle"]
        records = select(bundle, args.task, args.comparisons)
        print("Bundled inputs only. Other inputs such as genomes are listed by seqnetexpr.plan.")
    print("Catalog entries:", dict(Counter(x["collection"] for x in records)))
    for key in sorted({k for e in records for k in e["providers"].split()}):
        item = providers[key]
        print(key, item["handling"], item["name"], item["evidence"], sep="\t")
    if args.files:
        for rec in records:
            key = rec["collection"], rec["file"]
            print(*key, rec["providers"], files[key]["sha256"], sep="\t")


if __name__ == "__main__":
    main()
