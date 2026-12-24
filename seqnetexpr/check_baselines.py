"""Read the original baseline inputs and confirm held-out membership without fitting."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

from .comparisons import read_json, require, verify_inputs
from .reproduce import TASKS, SEEDS, ROOT, check_sources, rows
from .prepare import TENSOR_FILE, outputs, verify_tensor

ML = ("random_forest", "ridge", "svm", "lightgbm", "xgboost")
PARTS = ("train", "val", "test")
BASELINES = read_json("baselines.json")


def methods(key):
    return {k.split("/")[1]: v for k, v in BASELINES.items() if k.startswith(key + "/")}


def split_ids(genes, parts):
    return {k: [genes[i] for i in list(map(int, parts[k]))] for k in PARTS}


def check_partitions(key, seed, parts):
    expected = next(r for r in rows("splits.csv") if r["task"] == key and int(r["seed"]) == seed)
    check = next(r for r in rows("input_check.csv") if r["task"] == key and int(r["seed"]) == seed)
    require(set(parts) == set(methods(key)), f"Method coverage differs: {key}")
    result = {}
    for name, groups in parts.items():
        tags = [str(g) for k in PARTS for g in groups[k]]
        require(len(tags) == len(set(tags)), f"Repeated target: {key}/{name}")
        got = hashlib.sha256("".join(str(g) + "\n" for g in sorted(groups["test"])).encode()).hexdigest()
        sizes = [len(groups[k]) for k in PARTS]
        agree = got == check["test_gene_sha256"] and sizes == [int(expected[k + "_n"]) for k in PARTS]
        require(min(sizes) > 0, f"Empty split: {key}/{seed}/{name}")
        result[name] = dict(sizes=sizes, test_sha256=got, same_as_reference=agree)
    print("BASELINE_INPUT", json.dumps(dict(task=key, seed=seed, methods=result)), flush=True)
    return all(r["same_as_reference"] for r in result.values())


def animals(base, key, sp, opts):
    import numpy as np
    import pandas as pd
    import torch
    from .enformer import CACHE, FeatureMismatch, check_features
    sys.path[:0] = [str(base / "new_human_mouse"), str(base / "journal_materials")]
    import train_updated_sequence_models as seq
    import run_alt_expression_baselines as alt
    seq.load_split_original = seq.load_split
    name = "human_hpa" if sp == "human" else "mouse_ebi"
    ml = pd.read_csv(base / "new_human_mouse/UpdatedBaselines/inputs" / (sp + "_ml_features.csv"),
                     dtype={"gene_id": str}).set_index("gene_id", verify_integrity=True)
    # Keep the split evidence for well-formed matrices, then fail on any numerical drift.
    mismatch = None
    try:
        check_features(base, sp)
    except FeatureMismatch as exc:
        mismatch = exc
    en = torch.load(base / CACHE / (sp + "_enformer_features.pt"), map_location="cpu", weights_only=False)
    for seed in SEEDS:
        data, phases, y, *_ = (seq.load_split(sp, seed) if key.endswith("_a")
                              else alt.manifest_split(name, sp, seed))
        genes = data["gene_id"].tolist()
        require(set(genes) <= set(en["gene_ids"]), "Missing Enformer target")
        require(np.isfinite(ml.loc[genes].drop(columns=["Chromosome", "Strand"], errors="ignore")
                            .to_numpy(dtype=np.float32)).all() and np.isfinite(y).all(), key)
        if seed == SEEDS[0]:
            first = genes
            for m in ("deepcre", "deepcba"):
                x, _ = seq.load_sequences(sp, genes, m)
                require(len(x) == len(genes), m)
                del x
        require(first == genes, "Target order changed across seeds")
        yield seed, dict.fromkeys(opts, split_ids(genes, phases))
    if mismatch is not None:
        raise mismatch


def crayfish(base, key, opts, tmp):
    import numpy as np
    sys.path.insert(0, str(base / "new_crayfish"))
    import train_refseq_protein_coding_baselines as ref
    import train_refseq_deepcba_string_ppi as paired
    targets = ref.load_targets()
    frame = ref.prepare_ml_features(targets, tmp / "verified_ml.csv")
    require(np.isfinite(frame[list(ref.FEATURE_COLUMNS)].to_numpy(dtype=float)).all(), key)
    genes = targets.gene_id.tolist()
    x, labels, ix = ref.load_sequence_dataset(targets)
    require(len(ix) == len(genes), "Missing RefSeq targets")
    del x, labels, ix
    x, labels, ix, neighbor, audit = paired.load_pairs(targets)
    require(len(genes) == len(ix) == len(neighbor), "Missing STRING pairs")
    del x, labels, ix, neighbor
    for seed in SEEDS:
        parts, _ = ref.chromosome_split(targets, seed)
        yield seed, dict.fromkeys(opts, split_ids(genes, parts))


def single_bank(base, key, sp, opts):
    import torch
    import pandas as pd
    import numpy as np
    sys.path.insert(0, str(base / ("new_" + sp)))
    if sp == "rice":
        import train_rice_ml as ml
        import train_rice_sequence_models as seq
    else:
        import train_fish_ml as ml
        import train_fish_sequence_models as seq
    frame = pd.read_csv(ml.HERE / "prepared/ml_features.tsv", sep="\t")
    require(np.isfinite(frame[list(ml.FIELDS)].to_numpy(dtype=np.float32)).all(), "Invalid ML feature")
    ml_genes = frame.gene_id.tolist()
    obj = torch.load(base / outputs(sp)[0], map_location="cpu", weights_only=False)
    seq_genes = list(obj["gene_ids"])
    require(len(seq_genes) == len(set(seq_genes)) and len(ml_genes) == len(set(ml_genes)), key)
    partners = seq.ppi_partners(seq_genes)
    require(len(partners) == len(seq_genes) and int(partners.min()) >= 0 and
            int(partners.max()) < len(seq_genes), "Bad PPI partner index")
    label_file = base / "journal_materials/zebrafish_bgee_trial/candidate_labels.tsv" if key == "zebrafish_b" else None
    for seed in SEEDS:
        parts = {}
        for genes, group in ((ml_genes, ML), (seq_genes, set(opts)-set(ML))):
            if sp == "rice":
                _, ix, _ = ml.load_target_data(key.split("_")[1], seed, {g: i for i, g in enumerate(genes)})
            else:
                _, cols, ix, _ = ml.load_data(seed, genes, label_file)
                require(len(cols) == (8 if label_file else 18), "Incorrect fish labels")
            parts.update(dict.fromkeys(group, split_ids(genes, ix)))
        yield seed, parts


def plants(base, key, sp, opts, tmp):
    import numpy as np
    import pandas as pd
    os.chdir(base / "new_plant")
    sys.path.insert(0, str(Path.cwd()))
    import regression_models_final as ml
    import train_DeepCRE as d
    import train_DeepCBA as c
    import train_PlantCRE as b
    tissue = key.split("_")[1]
    labels, _ = ml.load_label_data(sp, tissue)
    files = ml.find_feature_files()[sp][tissue]
    require(len(files) == 1, f"Ambiguous feature table for {key}")
    frame = pd.read_csv(files[0]).merge(labels, on="gene_id", how="inner", validate="one_to_one")
    frame["Chromosome"] = frame.Chromosome.apply(ml.normalize_chromosome)
    frame = frame[frame.Chromosome.apply(lambda v: ml.is_nuclear_chromosome(v, sp))]
    require(np.isfinite(frame.drop(columns=["gene_id", "Strand", "Chromosome"],
                                   errors="ignore").to_numpy(dtype=float)).all(), "Nonfinite plant data")
    results = {}
    for seed in SEEDS:
        groups = ml.split_chromosomes(frame.Chromosome.tolist(), seed=seed,
                                      train_ratio=.70, val_ratio=.15, test_ratio=.15)
        ids = {k: frame.gene_id[frame.Chromosome.isin(cs)].tolist() for k, cs in zip(PARTS, groups)}
        results[seed] = dict.fromkeys(ML, ids)
    readers = [("deepcre", d, d.ConvNetworkRegressionFinal),
               ("plantcre_basenji2", b, b.PlantCREBasenji2TrainerDeepCRE),
               ("deepcba", c, c.DeepCBA_DeepCRE_Framework)]
    for name, mod, cls in readers:
        args = opts[name]["args"]
        path = args[args.index("--sequences_dir")+1]
        extra = {"ppi_mode": args[args.index("--ppi_mode")+1]} if name == "deepcba" else {}
        reader = cls(sequences_dir=path, output_dir=str(tmp / name), tissue=tissue,
                     augment=False, **extra)
        bank, expr = reader.load_and_filter_data(sp)
        require(bank is not None and expr is not None, f"No usable {name} inputs")
        chrom = reader.get_nuclear_chromosomes(bank, sp)
        for seed in SEEDS:
            groups = mod.split_chromosomes(chrom, seed=seed, train_ratio=.70, val_ratio=.15, test_ratio=.15)
            sets = reader.prepare_split_datasets(bank, expr, dict(zip(PARTS, groups)))
            results[seed][name] = {k: list(ds.gene_ids) for k, ds in zip(PARTS, sets)}
            del sets
        del bank, expr, reader
        gc.collect()
    yield from results.items()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Parent containing all/ and operations/")
    parser.add_argument("--task", required=True, choices=sorted(TASKS))
    args = parser.parse_args()
    root = args.root.resolve()
    if root.is_relative_to(ROOT):
        parser.error("Use a private comparison workspace")
    base = root / "all"
    check_sources(base)
    verify_inputs(root)
    key = args.task
    sp = TASKS[key]["species"]
    opts = methods(key)
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1")
    for var in ("PLANT_EXPRESSION_SOURCE", "PLANT_ML_FEATURES_DIR", "CRAYFISH_LABELS_FILE"):
        os.environ.pop(var, None)
    os.environ.update(opts["svm"]["env"])
    os.chdir(base)
    records = {v["file"]: v for v in json.loads(TENSOR_FILE.read_text())}
    for path in outputs(sp):
        verify_tensor(base / path, records[path])
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        if sp in ("human", "mouse"):
            source = animals(base, key, sp, opts)
        elif sp in ("rice", "zebrafish"):
            source = single_bank(base, key, sp, opts)
        elif sp == "crayfish":
            source = crayfish(base, key, opts, Path(scratch))
        else:
            source = plants(base, key, sp, opts, Path(scratch))
        matches = [check_partitions(key, seed, parts) for seed, parts in source]
    require(len(matches) == len(SEEDS) and all(matches), f"Review held-out panel differences for {key}")


if __name__ == "__main__":
    main()
