"""Preview or build the original inputs for sequence and ML baselines. No fitting."""
import argparse
import gzip
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path

from .assets import ASSETS, check_file, files_for_genome, install, safe
from .reproduce import CONFIG, ROOT, TASKS, check_sources, launch

SPECIES = sorted({v["species"] for v in TASKS.values()})
HM = "new_human_mouse"
PLANT = "new_plant"
CRAY = "new_crayfish/refseq_sequence_cache"
TENSOR_FILE = CONFIG / "sequence_tensors.json"
TABLE = {r["file"]: r for r in ASSETS}


def jobs(sp):
    if sp in ("rice", "zebrafish"):
        tag = "rice" if sp == "rice" else "fish"
        yield f"new_{sp}/build_{tag}_onehot.py", [], "."
    elif sp == "crayfish":
        # The native script writes the 6 kb table too. Compare it before installing only 3 kb.
        yield "new_crayfish/extract_refseq_dual_sequences.py", ["--output_dir", ".rebuild/crayfish"], "."
    elif sp in ("human", "mouse"):
        for name in ("sequence_extractor", "prepare_updated_baseline_inputs", "prepare_updated_deepcba"):
            yield f"{HM}/{name}.py", ["--species", sp], HM
    else:
        yield "new_plant/sequence_extractor.py", ["--species", sp, "--tissue", "leaf",
               "--target_category", "all", "--output_dir", "Results_CNN_SSR/precomputed_sequences"], PLANT
        yield "new_plant/sequence_extractor_DeepCBA.py", ["--species", sp, "--target_category",
               "all", "--ppi_dir", "../plant/ppi_data"], PLANT


def outputs(sp):
    if sp == "crayfish":
        return [CRAY + "/processed_sequence/crayfish_sequences.pt"]
    if sp in ("rice", "zebrafish"):
        prefix = "rice" if sp == "rice" else "fish"
        return [f"new_{sp}/prepared/{prefix}_3kb_atgc_onehot.pt"]
    if sp in ("human", "mouse"):
        return ([f"{HM}/precomputed_sequences/{sp}_sequences.pt",
                 f"{HM}/UpdatedBaselines/inputs/{sp}_deepcba_pairs.pt"] +
                ([HM + "/UpdatedBaselines/inputs/human_3kb_targets.pt"] if sp == "human" else []))
    return [f"{PLANT}/Results_CNN_SSR/precomputed_sequences/{sp}_sequences.pt",
            f"{PLANT}/Results_DeepCBA/preprocessed/{sp}_all_genes.pt"]


def ml_files(sp):
    if sp in ("human", "mouse"):
        return [f"{HM}/UpdatedBaselines/inputs/{sp}_ml_features.csv"]
    if sp in ("rice", "zebrafish", "crayfish"):
        return []
    return [f"journal_materials/plant_ml_complete_features/{sp}_{tissue}_features.csv"
            for tissue in ("leaf", "root")]


def ml_restore(root, sp):
    for path in ml_files(sp):
        source = "cache_reference/" + path
        rec = TABLE[source]
        check_file(safe(root, source), rec)
        def copy(out):
            with (root / source).open("rb") as stream:
                shutil.copyfileobj(stream, out, 1024**2)
        install(safe(root, path), rec, copy)
        print("Restored original ML input", path)


def storage_id(path):
    # Tensor storage excludes timestamp, source path and serialized Python metadata.
    with zipfile.ZipFile(path) as z:
        member = max((f for f in z.infolist() if re.search(r"/data/[0-9]+$", f.filename)),
                     key=lambda f: f.file_size)
        with z.open(member) as stream:
            return member.file_size, hashlib.file_digest(stream, "sha256").hexdigest()


def verify_tensor(path, ref):
    if storage_id(path) != (ref["storage_bytes"], ref["storage_sha256"]):
        raise ValueError(f"Main tensor differs from the experiment: {path}")
    print("Main tensor matches", ref["file"])


def prerequisites(root, sp):
    if sp in ("rice", "zebrafish"):
        model = "rice_agro" if sp == "rice" else "fish_nt"
        required = f"new_{sp}/prepared/embeddings/{model}_embeddings.pt"
        if not safe(root, required).is_file():
            raise FileNotFoundError(f"Extract reference features first: {required}")
    else:
        for rec in files_for_genome(sp):
            if sp == "crayfish" and rec["category"] == "annotation":
                continue
            check_file(safe(root, rec["path"]), rec)
        if sp == "human":
            records = json.loads((CONFIG / "private_expression_files.json").read_text())
            rec = next(x for x in records if "GTEx_" in x["file"])
            check_file(safe(root, rec["file"].removeprefix("all/")), rec)
    if sp not in ("rice", "zebrafish", "crayfish", "human", "mouse"):
        for name in ("plant/ppi_data/gene_mapping.json", "plant/ppi_data/mart_export.txt"):
            check_file(safe(root, name), TABLE[name])
        taxon = {"ara": 3702, "sol": 4081, "sor": 4558, "zea": 4577}[sp]
        for end in ("aliases.v12.0.txt.gz", "links.v12.0.min700.onlyAB.txt.gz"):
            name = f"plant/ppi_data/{taxon}.protein.{end}"
            check_file(safe(root, name), TABLE[name])


def check_crayfish(root, record):
    scratch = root / ".rebuild/crayfish"
    name = "crayfish_sequences_6000.tsv.gz"
    def unpacked(path):
        with gzip.open(path, "rb") as h:
            return hashlib.file_digest(h, "sha256").hexdigest()
    if unpacked(scratch / name) != unpacked(root / CRAY / name):
        raise ValueError("6 kb sequences differ from the reference")
    src = scratch / "processed_sequence/crayfish_sequences.pt"
    verify_tensor(src, record)
    dest = safe(root, record["file"])
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    src.rename(dest)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["baseline", "verify", "ml", "windows"])
    p.add_argument("--species", required=True, choices=[*SPECIES, "all"])
    p.add_argument("--root", type=Path, required=True, help="The initialized all/ directory")
    p.add_argument("--run", action="store_true", help="Run the displayed data builders only")
    args = p.parse_args(argv)
    root = args.root.resolve()
    if root.is_relative_to(ROOT):
        p.error("Use an initialized working directory outside this repository")
    check_sources(root)
    refs = {r["file"]: r for r in json.loads(TENSOR_FILE.read_text())}
    for sp in SPECIES if args.species == "all" else [args.species]:
        if args.action == "ml":
            if args.run:
                ml_restore(root, sp)
            else:
                print("ML files to restore", sp, ml_files(sp))
            continue
        if args.action == "windows":
            if sp in ("ara", "sol", "sor", "zea"):
                launch(root, "encoder_baselines/prepare_plant_sequences.py", ["--species", sp], ".", {}, args.run)
                if args.run and not (root / f"encoder_baselines/sequences/{sp}_shared_6kb.tsv.gz").is_file():
                    raise FileNotFoundError(sp)
            else:
                print(sp, "uses existing inputs from assets restore and reference features")
            continue
        if args.action == "baseline" and args.run:
            prerequisites(root, sp)
            if any(safe(root, name).exists() for name in outputs(sp)):
                raise FileExistsError(f"Use verify or choose a clean root for {sp}")
            if sp == "crayfish" and safe(root, ".rebuild/crayfish").exists():
                raise FileExistsError("Choose a clean scratch directory")
        if args.action == "baseline":
            for script, options, wd in jobs(sp):
                launch(root, script, options, wd, {}, args.run)
            if not args.run:
                continue
            if sp == "crayfish":
                check_crayfish(root, refs[outputs(sp)[0]])
        for path in outputs(sp):
            verify_tensor(safe(root, path), refs[path])


if __name__ == "__main__":
    main()

