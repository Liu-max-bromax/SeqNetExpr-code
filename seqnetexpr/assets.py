"""Restore byte-checked inputs and provider weights without executing research code."""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import urllib.request
from urllib.parse import urlsplit, unquote
import zipfile

from .inputs import select
from .reproduce import CONFIG, ROOT, WEIGHTS, TASKS, EXTENSION, ENCODERS, check_sources, rows

ASSETS = json.loads((CONFIG / "assets.json").read_text(encoding="utf8"))
GENOMES = rows("genomes.csv")
FEATURE_ORDER = {r["file"]: r for r in rows("feature_order.csv")}
PLANTS = ("ara", "zea", "sor", "sol")
CRAYFISH_EXPRESSION = ("all/crayfish/gene.tpm.matrix.annot.xls", "gene.tpm.matrix.annot.xls")
BGEE_RAW = "all/journal_materials/zebrafish_bgee_trial/raw"
BGEE_EXPRESSION = (
    BGEE_RAW + "/Danio_rerio_RNA-Seq_experiments_libraries.tar.gz",
    BGEE_RAW + "/Danio_rerio_RNA-Seq_read_counts_TPM.tar.gz",
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def safe(root, name):
    target = root / name
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes the working tree: {name}")
    return target


def check_file(path, info):
    if not path.is_file() or path.stat().st_size != int(info["bytes"]) or digest(path) != info["sha256"]:
        raise ValueError(f"Required file missing or differs from the archived version: {path}")


def install(target, record, writer):
    if target.exists():
        check_file(target, record)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as staging:
        tmp = Path(staging) / "content"
        with tmp.open("xb") as out:
            writer(out)
        check_file(tmp, record)
        # Exclusive publication. Never truncate an existing input.
        if os.name == "nt":
            # Windows rename fails if the destination already exists.
            tmp.rename(target)
        else:
            os.link(tmp, target)


def restore(root, tasks=None, comparisons=False, source=None):
    records = select(ASSETS, tasks, comparisons)
    for record in records:
        def copy(out):
            # Allow an authorized source directory to supply intact assembled files.
            if source is not None:
                original = safe(source, record["file"])
                if original.exists():
                    with original.open("rb") as stream:
                        shutil.copyfileobj(stream, out, 1024**2)
                    return
            for part in record["parts"]:
                if not safe(ROOT, part).is_file():
                    raise FileNotFoundError(
                        f"Missing {part}. Consult docs/data_access.md and supply an authorized "
                        f"copy of {record['file']} under --source. Expected SHA-256 {record['sha256']}")
                with safe(ROOT, part).open("rb") as stream:
                    shutil.copyfileobj(stream, out, 1024**2)
        install(safe(root, record["file"]), record, copy)
    print(f"{len(records)} prepared inputs restored and verified")


def restore_expression(root, source, *, gtex_only=False, download_gtex=False,
                       crayfish_only=False, bgee_only=False):
    """Keep the historical distinction between all/crayfish (A) and its sibling (B)."""
    if root.name != "all":
        raise ValueError("Use a separate rebuild directory ending in /all")
    records = json.loads((CONFIG / "private_expression_files.json").read_text(encoding="utf8"))
    if crayfish_only or bgee_only:
        if sum((crayfish_only, bgee_only, gtex_only or download_gtex)) > 1:
            raise ValueError("Select one expression source group")
        names = CRAYFISH_EXPRESSION if crayfish_only else BGEE_EXPRESSION
        by_path = {rec["file"]: rec for rec in records}
        records = [by_path[name] for name in names]
        if source.is_dir():
            for item in records:
                original = safe(source, item["file"])
                if not original.is_file() or original.stat().st_size != int(item["bytes"]):
                    raise FileNotFoundError(
                        f"Missing original expression file: {original}. Run git lfs pull "
                        "with access to the private repository or supply a verified local copy.")
                check_file(original, item)
    if gtex_only or download_gtex:
        record, = [rec for rec in records if Path(rec["file"]).name.startswith("GTEx_")]
        records = [record]
        target = safe(root.parent, record["file"])
        if target.exists():
            check_file(target, record)
            print("Verified existing GTEx source", target)
            return
        if download_gtex:
            # Download the exact compressed matrix. The original ID reader needs gzip.
            url = "https://storage.googleapis.com/adult-gtex/bulk-gex/v11/rna-seq/" + target.name
            part = resume_file(root, dict(record, url=url))
            def stream_gtex(out):
                with part.open("rb") as stream:
                    shutil.copyfileobj(stream, out, 1024**2)
            install(target, record, stream_gtex)
            part.unlink()
            print("Installed and verified GTEx v11", target)
            return
        if source.is_file() and source.suffix.lower() != ".zip":
            def local_gtex(out):
                with source.open("rb") as stream:
                    shutil.copyfileobj(stream, out, 1024**2)
            install(target, record, local_gtex)
            print("Installed and verified GTEx v11", target)
            return
        if source.is_dir() and (source / target.name).is_file():
            return restore_expression(root, source / target.name, gtex_only=True)
        if not source.exists():
            raise FileNotFoundError("Supply the GTEx v11 .gct.gz with --source or use --download-gtex")
    if not source.is_dir() and not source.is_file():
        raise FileNotFoundError(
            f"Full expression archive not found at {source}. For human 3 kb use "
            "--download-gtex or --gtex-only --source PATH. Main tasks use the bundled labels."
        )
    def put(record, opener):
        def copy(out):
            with opener() as stream:
                shutil.copyfileobj(stream, out, 1024**2)
        install(safe(root.parent, record["file"]), record, copy)
    if source.is_dir():
        for record in records:
            path = safe(source, record["file"])
            put(record, lambda: path.open("rb"))
    else:
        with zipfile.ZipFile(source) as archive:
            for record in records:
                put(record, lambda: archive.open("private_sources/" + record["file"]))
    print(len(records), "raw expression files restored and verified")


def files_for_genome(species, include_raw=False):
    return [r for r in GENOMES if r["species"] == species and
            (include_raw or r["category"] in ("genome", "annotation"))]


def resume_file(root, record):
    """Retain interrupted downloads outside the installed inputs. Only install() publishes data."""
    curl = shutil.which("curl")
    if not curl:
        raise RuntimeError("Install curl or provide the downloaded files with --source")
    folder = safe(root, ".downloads")
    folder.mkdir(exist_ok=True)
    part = safe(folder, record["sha256"] + ".part")
    if part.is_symlink() or (part.exists() and (not part.is_file() or part.stat().st_nlink != 1)):
        raise ValueError(f"Expected a regular private download file: {part}")
    cmd = [curl, "-q", "--proto", "=https", "--proto-redir", "=https", "--fail", "--location",
           "--connect-timeout", "25", "--speed-limit", "1000", "--speed-time", "90",
           "--retry", "5", "--retry-connrefused", "--retry-delay", "10", "--continue-at", "-",
           "--output", str(part), record["url"]]
    print("Resumable download", record["url"], part, flush=True)
    for attempt in range(4):
        try:
            subprocess.run(cmd, check=True)
            break
        except subprocess.CalledProcessError as exc:
            # curl's normal retry list excludes a truncated response (exit 18).
            if exc.returncode not in (18, 52, 56, 92) or attempt == 3:
                raise
            time.sleep(2 ** attempt)
    return part


def download(root, species, include_raw, network_only=False, source=None, resume=False,
             *, mapping_only=False):
    sources = files_for_genome(species, include_raw or network_only or mapping_only)
    if network_only:
        sources = [r for r in sources if r["category"] == "raw_network"]
        if not sources:
            raise ValueError("The full raw STRING download applies to rice and zebrafish only")
    if mapping_only:
        sources = [r for r in sources if r["category"] == "mapping"]
        if not sources:
            raise ValueError("The archived NCBI download applies to zebrafish only")
    for r in sources:
        target = safe(root, r["path"])
        if r["category"] == "mapping":
            # NCBI updates the live file. Recover the pinned bytes from the private snapshot.
            local = safe(ROOT / "private_sources" / "all", r["path"])
            if source is not None:
                name = Path(unquote(urlsplit(r["url"]).path)).name
                supplied = safe(source, name)
                if supplied.exists():
                    local = supplied
            if not target.exists() and (not local.is_file() or local.stat().st_size != int(r["bytes"])):
                raise FileNotFoundError(
                    f"Missing archived NCBI mapping: {local}. Run git lfs pull or pass a "
                    "verified copy with --source. The current provider URL is a moving file.")

            def copy_mapping(out):
                with local.open("rb") as stream:
                    shutil.copyfileobj(stream, out, 1024**2)

            install(target, r, copy_mapping)
            print("Verified archived NCBI mapping", target)
            continue
        part = resume_file(root, r) if resume and not target.exists() else None
        def copy(out):
            if part is not None:
                handle = part.open("rb")
            elif source is None:
                print(r["url"], flush=True)
                handle = urllib.request.urlopen(r["url"], timeout=120)
            else:
                name = Path(unquote(urlsplit(r["url"]).path)).name
                local = safe(source, name)
                print("Reading offline reference", local, flush=True)
                handle = local.open("rb")
            with handle as response:
                if r["action"] == "gunzip":
                    with gzip.GzipFile(fileobj=response) as stream:
                        shutil.copyfileobj(stream, out, 1024**2)
                else:
                    shutil.copyfileobj(response, out, 1024**2)
        install(target, r, copy)
        if part is not None:
            part.unlink()
        if species == "crayfish" and r["category"] == "genome":
            # The native sequence reader uses the uncompressed assembly.
            uncompressed = target.with_suffix("")
            with gzip.open(target, "rb") as assembly:
                h = hashlib.sha256()
                size = 0
                while block := assembly.read(1024**2):
                    size += len(block)
                    h.update(block)
            def unpack(out):
                with gzip.open(target, "rb") as source:
                    shutil.copyfileobj(source, out, 1024**2)
            install(uncompressed, {"bytes": size, "sha256": h.hexdigest()}, unpack)
    print("Reference files verified", species, len(sources))


def provider_groups(encoder):
    if isinstance(encoder, (list, tuple)):
        return tuple(dict.fromkeys(k for name in encoder for k in provider_groups(name)))
    if encoder == "all":
        return (*WEIGHTS, "enformer")
    if encoder == "main":
        return ("nt", "agront")
    if encoder not in (*WEIGHTS, "enformer"):
        raise ValueError(f"Unknown encoder: {encoder}")
    return (encoder,)


def provider_files(index, encoder):
    """Resolve archive paths to exact upstream names without flattening nested Python packages."""
    from .enformer import SPEC, STORE
    for key in provider_groups(encoder):
        dest = Path(STORE if key == "enformer" else WEIGHTS[key])
        spec = SPEC if key == "enformer" else ENCODERS[key]
        repo = spec["provider"] if key == "enformer" else spec["repo"]
        files = {}
        for rec in index["files"]:
            group, name = rec["file"].split("/", 1)
            if group != key:
                continue
            revision = rec["revision"]
            remote = name
            if key == "enformer":
                directory, remote = name.split("/", 1)
                if directory != revision or revision not in (SPEC["revision"], SPEC["comparison_revision"]):
                    raise ValueError(f"Unexpected Enformer version: {name}")
            elif revision != spec["revision"]:
                raise ValueError(f"Unexpected version: {key}")
            if (rec["provider"] != repo or name in files or "\\" in name or ":" in name
                    or any(s in ("", ".", "..") for s in name.split("/"))):
                raise ValueError(f"Invalid provider file: {name}")
            files[name] = (remote, rec)
        if not files:
            raise ValueError(f"Missing provider files: {key}")
        # Cross-check the training registry and the Enformer extraction/format check.
        required = spec["files"]
        if key == "enformer":
            required = {SPEC["revision"] + "/" + k: v for k, v in required.items()}
            alt = SPEC["alternative"]
            required[alt["file"].split("/", 1)[1]] = alt
        for name, info in required.items():
            if name not in files or any(files[name][1][k] != info[k] for k in ("sha256", "bytes")):
                raise ValueError(f"Inconsistent weight metadata: {key}/{name}")
        yield key, dest, files


def hub_file(rec, name, offline):
    """Download a single pinned artifact into the standard Hub cache. No remote code is executed."""
    from huggingface_hub import hf_hub_download
    try:
        return Path(hf_hub_download(repo_id=rec["provider"], filename=name,
                                    revision=rec["revision"], local_files_only=offline))
    except Exception as exc:
        mode = "Missing from local Hub cache" if offline else "Provider request failed"
        url = f"https://huggingface.co/{rec['provider']}/tree/{rec['revision']}"
        raise RuntimeError(f"{mode} ({type(exc).__name__}): {name} at {url}. "
                           "Check connectivity and access at the original provider. "
                           "Rerun the command to reuse verified files.") from None


def restore_weights(root, archive, encoder, *, offline=False, verify_only=False, list_only=False):
    from contextlib import nullcontext
    from .reproduce import extension_manifest
    if sum(bool(v) for v in (archive, offline, verify_only, list_only)) > 1:
        raise ValueError("Choose only one weight source or verification mode")
    index = json.loads((CONFIG / "upstream_archive.json").read_text(encoding="utf8"))
    groups = list(provider_files(index, encoder))
    if list_only:
        for key, _, files in groups:
            versions = sorted({r["revision"] for _, r in files.values()})
            size = sum(r["bytes"] for _, r in files.values())
            print(key, len(files), "files", size, "bytes")
            repo = next(iter(files.values()))[1]["provider"]
            for rev in versions:
                print(f"  https://huggingface.co/{repo}/tree/{rev}")
        print("Review upstream terms in docs/weight_terms.md before downloading.")
        return
    if archive is not None:
        check_file(archive, index)
    elif not verify_only and not offline:
        print("Fetching from upstream providers. Review docs/weight_terms.md for each model's terms.",
              flush=True)
    with (zipfile.ZipFile(archive) if archive is not None else nullcontext()) as z:
        for key, rel, files in groups:
            dest = safe(root, rel)
            print("Checking", key, len(files), "files", flush=True)
            for name, (remote, rec) in files.items():
                target = safe(dest, name)
                if verify_only or target.exists():
                    check_file(target, rec)
                    continue
                def copy(out):
                    with (z.open(rec["file"]) if z is not None else
                          hub_file(rec, remote, offline).open("rb")) as src:
                        shutil.copyfileobj(src, out, 1024 * 1024)
                install(target, rec, copy)
            if key in ENCODERS and len(ENCODERS[key]["files"]) > 1:
                shard_file = safe(dest, "pytorch_model.bin.index.json")
                shards = json.loads(shard_file.read_text(encoding="utf8"))["weight_map"]
                if set(shards.values()) != set(ENCODERS[key]["files"]):
                    raise ValueError(f"Wrong weight shard index: {key}")
            if key in EXTENSION:
                if verify_only:
                    original = (CONFIG / (key + "_source.json")).read_bytes()
                    if safe(dest, "source_manifest.json").read_bytes() != original:
                        raise ValueError(f"Wrong extension source manifest: {key}")
                else:
                    extension_manifest(key, dest)
            print("Verified provider files", key, len(files), flush=True)


def required(species):
    if species == "rice":
        return ["new_rice/prepared/all_annotated_genes_6kb_metadata.tsv",
                "new_rice/prepared/all_annotated_genes_6kb.fa.gz"]
    if species == "zebrafish":
        return ["new_zebrafish/prepared/all_annotated_genes_6kb.fa.gz"]
    if species == "crayfish":
        return ["new_crayfish/refseq_sequence_cache/" + x for x in
                ("crayfish_sequences_6000.tsv.gz", "string_ppi_neighbor_sequences_6000.tsv.gz")]
    if species in PLANTS:
        prefix = dict(zea="zea", sol="solanum", ara="arabidopsis", sor="sbicolor")[species]
        return [f"new_plant/tpm_counts/{prefix}_counts.csv"]
    return [("cross_species_v2/sequences/human_canonical_6kb.tsv.gz" if species == "human"
             else "new_human_mouse/precomputed_sequences_NT/mouse_sequences_NT_6kb.pt"),
            *(f"cross_species_v2/network_sources/processed/graphs/{species}_{rel}_strict.pt"
              for rel in ("ppi", "tf"))]


def preflight(root, task):
    species = TASKS[task]["species"]
    layout = {r["file"]:r for r in ASSETS}
    requested = [(name,layout[name]) for name in required(species)]
    if species in (*PLANTS, "human", "mouse"):
        requested += [(r["path"],r) for r in files_for_genome(species)]
    bad = []
    for name, record in requested:
        path = root / name
        try:
            check_file(path, record)
        except ValueError:
            bad.append(name)
    if bad:
        raise ValueError("Missing or different extraction inputs. Use assets restore and, if needed, "
                         f"assets genome --species {species}:\n" + "\n".join(bad))
    print(task, "reference extraction inputs verified", len(requested))


def feature_paths(species):
    if species == "rice":
        return ["new_rice/prepared/embeddings/rice_agro_embeddings.pt"]
    if species == "zebrafish":
        return ["new_zebrafish/prepared/embeddings/fish_nt_embeddings.pt"]
    if species == "crayfish":
        return ["new_crayfish/refseq_sequence_cache/" + x + "/crayfish_embeddings.pt" for x in
                ("crayfish_embeddings", "string_ppi_neighbor_embeddings")]
    if species in PLANTS:
        return [f"new_plant/Results_Plant_AgroNT/embeddings/{species}_agro_embeddings.pt"]
    return [("cross_species_v2/features/human_nt_embeddings_v2.pt" if species == "human" else
             "new_human_mouse/processed_features/mouse_nt_embeddings.pt"),
            f"new_human_mouse/processed_features/new_graph_context/{species}_nt_embeddings.pt"]


def verify_order(ids, name):
    ref = FEATURE_ORDER[name]
    order = hashlib.sha256(("\n".join(map(str, ids)) + "\n").encode("utf8")).hexdigest()
    if len(ids) != int(ref["rows"]) or order != ref["gene_ids_sha256"]:
        raise ValueError(f"Feature row count or gene order differs from the reference: {name}")


def verify_features(root, task, *, require_reference=False):
    import torch
    species = TASKS[task]["species"]
    expected = next(r for r in rows("input_check.csv") if r["task"] == task)
    names = feature_paths(species)
    output = {}
    for name in names:
        path = root / name
        if species == "mouse" and name == names[1]:
            # All mouse endpoints were present. The human graph required 870 extra rows.
            if path.exists():
                raise ValueError(f"Unexpected mouse context cache for the reference graph: {path}")
            continue
        if not path.is_file():
            raise FileNotFoundError(f"Extraction did not produce {path}")
        data = torch.load(path, map_location="cpu", weights_only=False)
        ids = list(data["gene_ids"])
        verify_order(ids, name)
        x = data["x"]
        ref = FEATURE_ORDER[name]
        if str(x.dtype) != "torch." + ref["dtype"] or x.shape[-1] != int(ref["columns"]):
            raise ValueError(f"Feature dtype or width differs from the reference: {path}")
        if (not ids or len(ids) != len(set(ids)) or tuple(x.shape) != (len(ids),int(expected["feature_width"]))
                or not all(bool(block.isfinite().all()) for block in x.split(2048))):
            raise ValueError(f"Invalid feature cache: {path}")
        if species in (*PLANTS, "rice", "zebrafish") and len(ids) != int(expected["nodes"]):
            raise ValueError(f"Partial cache: {path}")
        values = hashlib.sha256()
        for block in x.split(2048):
            values.update(block.detach().contiguous().numpy().tobytes())
        exact = values.hexdigest() == ref["tensor_sha256"]
        if require_reference and not exact:
            raise ValueError(f"Historical checkpoint requires its original feature tensor: {name}")
        output[name] = digest(path)
        print("Feature check", name, tuple(x.shape), "gene order verified.",
              "Tensor SHA-256 matches." if exact else
              "Tensor SHA-256 differs. Treat numerical equivalence as unverified.")
        del data, x
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("restore","verify","genome","weights","expression","preflight","features"):
        p = sub.add_parser(action)
        p.add_argument("--root", type=Path, required=True)
        if action in ("restore", "verify"):
            p.add_argument("--task", nargs="+", choices=TASKS, help="Select task species and shared inputs")
            p.add_argument("--comparisons", action="store_true", help="Also include optional comparison caches")
            if action == "restore":
                p.add_argument("--source", type=Path, help="Use assembled files from this directory when present")
        if action in ("preflight","features"):
            p.add_argument("--task", choices=TASKS, required=True)
        if action == "expression":
            subset = p.add_mutually_exclusive_group()
            subset.add_argument("--gtex-only", action="store_true", help="Select only the human v11 matrix")
            subset.add_argument("--crayfish-only", action="store_true",
                                help="Restore only the two original crayfish expression matrices")
            subset.add_argument("--bgee-only", action="store_true",
                                help="Restore only the two original zebrafish Bgee archives")
            origin = p.add_mutually_exclusive_group()
            origin.add_argument("--source", type=Path, help="Raw directory, private ZIP or single GTEx .gct.gz")
            origin.add_argument("--download-gtex", action="store_true",
                                help="Download only GTEx v11 from the public provider via curl")
        if action == "genome":
            p.add_argument("--species", choices=sorted({r["species"] for r in GENOMES}), required=True)
            transport = p.add_mutually_exclusive_group()
            transport.add_argument("--source", type=Path, help="Read original download filenames from this folder, without network access")
            transport.add_argument("--resume", action="store_true", help="Use curl to resume interrupted downloads under ROOT/.downloads")
            scope = p.add_mutually_exclusive_group()
            scope.add_argument("--include-raw", action="store_true", help="Also fetch optional original sources")
            scope.add_argument("--network-only", action="store_true", help="Only fetch the original full STRING file")
            scope.add_argument("--mapping-only", action="store_true",
                               help="Only install the archived zebrafish NCBI mapping")
        if action == "weights":
            p.add_argument("--encoder", nargs="+", choices=[*WEIGHTS, "enformer", "main", "all"],
                           required=True, help="One or more keys, main for NT and AgroNT, or all")
            mode = p.add_mutually_exclusive_group()
            mode.add_argument("--archive", type=Path, help="Use an authorized local ZIP instead of the Hub")
            mode.add_argument("--offline", action="store_true", help="Use only the local Hugging Face cache")
            mode.add_argument("--verify-only", action="store_true", help="Check installed files without writing")
            mode.add_argument("--list-only", action="store_true", help="List pinned versions and sizes")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if root.is_relative_to(ROOT):
        parser.error("Choose an initialized external directory")
    if args.action != "weights" or not args.list_only:
        check_sources(root)
    if args.action == "restore":
        restore(root, args.task, args.comparisons, args.source.resolve() if args.source else None)
    elif args.action == "verify":
        records = select(ASSETS, args.task, args.comparisons)
        for r in records:
            check_file(safe(root, r["file"]), r)
        print(len(records), "input hashes matched")
    elif args.action == "expression":
        if (args.crayfish_only or args.bgee_only) and args.download_gtex:
            parser.error("--download-gtex cannot be combined with --crayfish-only or --bgee-only")
        restore_expression(root, args.source or ROOT / "private_sources", gtex_only=args.gtex_only,
                           download_gtex=args.download_gtex, crayfish_only=args.crayfish_only,
                           bgee_only=args.bgee_only)
    elif args.action == "genome":
        download(root, args.species, args.include_raw, args.network_only,
                 args.source.resolve() if args.source else None, args.resume,
                 mapping_only=args.mapping_only)
    elif args.action == "weights":
        restore_weights(root, args.archive, args.encoder, offline=args.offline,
                        verify_only=args.verify_only, list_only=args.list_only)
    elif args.action == "features":
        verify_features(root,args.task)
    else:
        preflight(root,args.task)


if __name__ == "__main__":
    main()

