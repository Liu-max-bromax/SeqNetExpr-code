"""Verify saved Table S7 results or install the frozen inputs for a separate replay."""
import argparse
import csv
import hashlib
import importlib.util
import io
from itertools import product
import json
import math
from pathlib import Path
import shutil
from zipfile import ZipFile

from .assets import check_file, install, safe
from .comparisons import AUX, read_json, require
from .reproduce import ROOT, SEEDS, check_sources, rows


OPERATION = "operations/supervised_features_20261213"
ORIGINAL = "seqnetexpr_checks_20261213"
ENFORMER = "all/encoder_baselines/Results_Enformer_Original_MiniBatch_Graph_Full"
SPLITS = "all/new_human_mouse/Results_NT_Frozen_MLP_ProteinCoding_ThreeSeed_ChrSplit"
FEATURES = ("DeepCRE", "Enformer")
SPECIES = ("human", "mouse")
MODES = ("sequence_only", "randomized_graph", "hgnt", "published")
METRICS = ("pearson", "r2", "spearman")
NATIVE_METRIC_ATOL = 2e-6
TABLE_METRIC_ATOL = 1e-10


def verify_members(archive, members):
    require(sorted(archive.namelist()) == sorted(members), "Unexpected Table S7 archive inventory")
    for name, record in members.items():
        with archive.open(name) as source:
            require(archive.getinfo(name).file_size == record["bytes"] and
                    hashlib.file_digest(source, "sha256").hexdigest() == record["sha256"], name)


def install_inputs(archive, members, root):
    root = root.resolve()
    require(not root.is_relative_to(ROOT), "Use a separate initialized comparison workspace")
    check_sources(root / "all")
    for name, record in members.items():
        if "install" in record:
            def copy(out):
                with archive.open(name) as source:
                    shutil.copyfileobj(source, out)

            install(safe(root, record["install"]), record, copy)
    print("Installed and checked", sum("install" in record for record in members.values()), "S7 files")


def original_score():
    path = AUX / OPERATION / "check.py"
    source = next(r for r in rows("comparison_files.csv") if r["path"] == f"{OPERATION}/check.py")
    with path.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == source["sha256"], path)
    spec = importlib.util.spec_from_file_location("s7_original_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.score


def table_rows(archive, name):
    return list(csv.DictReader(archive.read(name).decode("utf-8-sig").splitlines()))


def prediction_values(archive, name, ids, labels):
    import numpy as np

    records = table_rows(archive, name)
    by_id = {record["gene_id"]: record for record in records}
    require(len(records) == len(ids) and set(by_id) == set(ids), f"Test IDs differ: {name}")
    require(np.allclose(labels, [float(by_id[gene]["label"]) for gene in ids],
                        atol=3e-6, rtol=1e-6), f"Test labels differ: {name}")
    return np.array([float(by_id[gene]["prediction"]) for gene in ids])


def verify_results(archive):
    import numpy as np

    score = original_score()
    entries = rows("manuscript_s7.csv")
    by_trial = {(row["feature"], row["task"].removesuffix("_a"), int(row["seed"]), row["condition"]): row
                for row in entries}
    expected = set(product(FEATURES, SPECIES, SEEDS, MODES))
    require(len(entries) == len(expected) and set(by_trial) == expected, "Incomplete Table S7 rows")
    row_numbers = {int(row["workbook_row"]) for row in entries}
    require(row_numbers == set(range(2, 18)), "Incorrect Table S7 configuration IDs")
    split_hashes = {(row["task"], int(row["seed"])): row["test_gene_sha256"]
                    for row in rows("input_check.csv")}
    enformer_config = json.loads(archive.read(ENFORMER + "/training_config.json"))
    parameters = ("epochs", "batch_size", "learning_rate", "weight_decay", "dropout", "patience")
    max_delta = 0.0
    for species, seed in product(SPECIES, SEEDS):
        split = table_rows(archive, f"{SPLITS}/{species}/sequence_only/seed_{seed}/target_manifest.csv")
        all_ids = [row["gene_id"] for row in split]
        held_out = [row for row in split if row["split"] == "test"]
        ids = [row["gene_id"] for row in held_out]
        labels = np.array([float(row["label"]) for row in held_out])
        test_hash = hashlib.sha256("".join(gene + "\n" for gene in sorted(ids)).encode()).hexdigest()
        require(test_hash == split_hashes[species + "_a", seed] and len(set(all_ids)) == len(all_ids),
                f"Reference targets differ: {species}/{seed}")
        with np.load(io.BytesIO(archive.read(f"{ORIGINAL}/{species}_{seed}.npz")), allow_pickle=False) as cache:
            require(np.array_equal(cache["ids"], all_ids) and cache["x"].shape == (len(all_ids), 64) and
                    np.isfinite(cache["x"]).all() and float(cache["corr"]) > .999,
                    f"DeepCRE feature cache differs: {species}/{seed}")
        with np.load(io.BytesIO(archive.read(f"{ORIGINAL}/paired_{species}_{seed}.npz")),
                     allow_pickle=False) as saved:
            require(set(saved.files) == set(MODES) - {"published"}, f"Unexpected DeepCRE conditions: {species}/{seed}")
            deepcre = {mode: saved[mode] for mode in saved.files}
        only_enformer = None
        for feature, mode in product(FEATURES, MODES):
            row = by_trial[feature, species, seed, mode]
            result = json.loads(archive.read(row["result"]))
            is_paired_deepcre = feature == "DeepCRE" and mode != "published"
            if is_paired_deepcre:
                require(result[:4] == [feature, species, seed, len(ids)], row["result"])
                recorded = result[4][mode]
                best_epoch = result[5][-1][mode]
                prediction = deepcre[mode]
            else:
                recorded = [float(result["metrics"][key]) for key in METRICS]
                best_epoch = result["best_epoch"]
                prediction = prediction_values(archive, row["prediction"], ids, labels)
                require(result["species"] == species and result["seed"] == seed, row["result"])
                if feature == "Enformer":
                    require(all(result["training"][key] == enformer_config[key] for key in parameters),
                            row["result"])
                    if mode == "sequence_only":
                        only_enformer = prediction
                    if mode == "published":
                        require(np.array_equal(only_enformer, prediction),
                                f"Enformer Figure 2 predictions differ: {species}/{seed}")
            require(prediction.shape == labels.shape and np.isfinite(prediction).all() and
                    len(ids) == int(row["n_test"]) and best_epoch == int(row["best_epoch"]),
                    f"Unexpected prediction shape or training record: {feature}/{species}/{seed}/{mode}")
            observed = score(labels, prediction)
            # Native trainer metrics use float32. The original table audit reads CSVs and
            # ranks in float64, which can change ties near float32 precision.
            native = observed if is_paired_deepcre else score(labels.astype(np.float32),
                                                              prediction.astype(np.float32))
            for value, native_value, archived, key in zip(observed, native, recorded, METRICS, strict=True):
                delta = abs(value - float(row[key]))
                require(math.isclose(native_value, archived, abs_tol=NATIVE_METRIC_ATOL, rel_tol=0) and
                        delta <= TABLE_METRIC_ATOL,
                        f"Result differs: {feature}/{species}/{seed}/{mode}/{key}")
                max_delta = max(max_delta, delta)
    print(f"Verified {len(row_numbers)} Table S7 configurations and {len(entries)} seed rows. "
          f"Maximum absolute table deviation {max_delta:.3g}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "install"))
    parser.add_argument("--root", type=Path, help="Comparison workspace created by comparisons init")
    parser.add_argument("--archive", required=True, type=Path, help="Authorized original Table S7 ZIP")
    args = parser.parse_args()
    if args.action == "install" and args.root is None:
        parser.error("install requires --root")
    manifest = read_json("supervised_features.json")
    path = args.archive.resolve()
    check_file(path, manifest["archive_info"])
    with ZipFile(path) as archive:
        verify_members(archive, manifest["members"])
        if args.action == "check":
            verify_results(archive)
        else:
            install_inputs(archive, manifest["members"], args.root)


if __name__ == "__main__":
    main()
