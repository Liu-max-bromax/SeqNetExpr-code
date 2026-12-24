"""Validate the task registry and chromosome partitions without model files."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "configs"
SEEDS = {42, 456, 1024}


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def split_summary(tasks):
    seen = set()
    for row in rows("splits.csv"):
        task, seed = row["task"], int(row["seed"])
        key = (task, seed)
        check(key not in seen, f"Duplicate split {key}")
        seen.add(key)
        size = sum(int(row[f"{part}_n"]) for part in ("train", "val", "test"))
        check(size == int(tasks[task]["target_genes"]), f"Target count {key}")
        check(row["outputs"] == tasks[task]["outputs"], f"Outputs {key}")
        parts = [set(s.strip() for s in row[f"{p}_chromosomes"].split(","))
                 for p in ("train", "val", "test")]
        check(all("" not in part for part in parts), f"Empty chromosome {key}")
        check(sum(map(len, parts)) == len(set.union(*parts)), f"Split overlap {key}")
    check(seen == {(t, s) for t in tasks for s in SEEDS}, "Incomplete S1a")
    print(f"S1/S1a: {len(tasks)} tasks, {len(seen)} split records, no within-split chromosome overlap.")


def main():
    records = rows("tasks.csv")
    tasks = {x["task_id"]: x for x in records}
    check(len(tasks) == len(records) == 26, "Expected 26 unique tasks")
    check(sum(row["scope"] == "main" for row in records) == 18, "Expected 18 primary tasks")
    split_summary(tasks)


if __name__ == "__main__":
    main()
