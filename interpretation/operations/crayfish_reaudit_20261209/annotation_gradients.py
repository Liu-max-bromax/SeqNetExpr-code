"""Extend DNA attribution to the RefSeq coding genes outside the original expression task."""
import csv
import fcntl
import gzip
import json
import os
import sys
import time
from collections import Counter
from urllib.parse import unquote

from review import ALL, JOB, ROOT, SEQ, parts, status

OUT = JOB / "annotation"
MAPS = OUT / "gradients"
GRAPH = ALL / "new_crayfish/Results_STRING_PPI_Only/network"
RAW = ALL / "cross_species_v2/network_sources/raw/crayfish_refseq"
ASSEMBLY = "GCF_040958095.1_FALCON_Pclarkii_2.0"


def records(path, delimiter="\t"):
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as file:
        yield from csv.DictReader(file, delimiter=delimiter)


def save_table(path, columns, rows):
    tmp = path.with_suffix(".pending")
    with gzip.open(tmp, "wt", newline="") as file:
        writer = csv.DictWriter(file, columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def sequence(fasta, row):
    accession = row["accession"]
    length = fasta.get_reference_length(accession)
    ends = []
    for left, right, _, reverse in parts(row):
        stretch = ("N" * max(0, -left) + fasta.fetch(accession, max(0, left), min(length, right)).upper()
                   + "N" * max(0, right - length))
        if reverse:
            stretch = stretch.translate(str.maketrans("ACGTN", "TGCAN"))[::-1]
        assert len(stretch) == 3000 and set(stretch) <= set("ACGTN"), row
        ends.append(stretch)
    return "".join(ends)


def prepare():
    import pysam
    OUT.mkdir(exist_ok=True)
    MAPS.mkdir(exist_ok=True)
    primary = {r["gene"]: r for r in records(JOB / "cohort.csv", ",")}
    nodes = {r["gene_id"]: r["is_target"] for r in records(GRAPH / "graph_node_manifest.csv", ",")}
    assert {g for g in nodes if nodes[g] == "1"} == primary.keys()
    with (ALL / "crayfish/gene.tpm.matrix.annot.xls").open() as file:
        next(file)
        expression = {line.split("\t", 1)[0] for line in file}
    catalog = {}
    with gzip.open(RAW / (ASSEMBLY + "_genomic.gff.gz"), "rt") as file:
        for line in file:
            if line.startswith("#"):
                continue
            v = line.rstrip("\n").split("\t")
            if len(v) != 9 or v[2] != "gene":
                continue
            attrs = dict(item.split("=", 1) for item in v[8].split(";") if "=" in item)
            if attrs.get("gene_biotype") != "protein_coding":
                continue
            g = unquote(attrs["ID"])
            assert g not in catalog and v[6] in {"+", "-"}
            role = "heldout_target" if g in primary else ("archived_graph_neighbor" if g in nodes else "new_no_archived_edge")
            catalog[g] = dict(gene=g, accession=v[0], start=int(v[3]), end=int(v[4]), strand=v[6],
                              role=role, expression_present=int(g in expression), model_uid=primary[g]["uid"] if g in primary else "42")
    assert primary.keys() <= catalog.keys() and nodes.keys() <= catalog.keys()
    extra = sorted(catalog.keys() - primary.keys())
    with pysam.FastaFile(str(RAW / (ASSEMBLY + "_genomic.fna"))) as fasta:
        new_dna = {g: sequence(fasta, catalog[g]) for g in extra}
        # Verify both strands against existing input caches from this assembly.
        checks = {s: 0 for s in "+-"}
        for row in records(SEQ):
            g = row["gene_id"]
            if g in primary:
                strand = catalog[g]["strand"]
                if checks[strand] < 10:
                    assert sequence(fasta, catalog[g]) == row["sequence"].upper()
                    checks[strand] += 1
                if min(checks.values()) == 10:
                    break
        assert min(checks.values()) == 10
    old_neighbors = {r["gene_id"]: r["sequence"].upper() for r in
                     records(SEQ.with_name("string_ppi_neighbor_sequences_6000.tsv.gz"))}
    assert old_neighbors.keys() == nodes.keys() - primary.keys()
    assert all(new_dna[g] == dna for g, dna in old_neighbors.items())
    save_table(OUT / "genes.tsv.gz", list(next(iter(catalog.values()))), (catalog[g] for g in sorted(catalog)))
    save_table(OUT / "additional_sequences.tsv.gz", ["gene", "sequence"],
               (dict(gene=g, sequence=s) for g, s in new_dna.items()))
    status("annotation_scope", assembly=ASSEMBLY, total=len(catalog), original_targets=len(primary), additional=len(extra),
           roles=dict(Counter(r["role"] for r in catalog.values())), extra_with_expression=sum(g in expression for g in extra),
           exact_cache_checks=sum(checks.values())+len(old_neighbors), variant_input_used=False)


def compute(device):
    import numpy as np
    import torch
    sys.path.insert(0, str(ROOT / "operations/coding_oof_20261207"))
    from analyze_folds import AuditAdapter, FrozenSequenceEncoder, encoder_config
    from single_pass import single_pass
    from cuda_precision import FullPrecisionGraph
    from resident_gpu import pause_point

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(.60)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        assert json.loads((JOB / "pilot_cuda.json").read_text())["passed"]
    dna = {r["gene"]: r["sequence"] for r in records(OUT / "additional_sequences.tsv.gz")}
    rows = {r["gene"]: r for r in records(OUT / "genes.tsv.gz") if r["gene"] in dna}
    pending = [g for g in rows if not (MAPS / (g+".json")).exists()]
    if pending:
        adapter = AuditAdapter("crayfish", 42, JOB / "models/original", device).load()
        encoder = FrozenSequenceEncoder(encoder_config("crayfish"), torch.device("cpu"), 1)
        if device == "cuda":
            encoder.device = adapter.device
            encoder.model = encoder.model.to(adapter.device)
            adapter.model = FullPrecisionGraph(adapter.model).eval()
        adapter.model.requires_grad_(False)
        encoder.model.requires_grad_(False)
        original = adapter.predict_all()
        # One disconnected slot can be reused because no edge in this fixed
        # graph refers to any of the remaining annotation-only genes.
        windows = adapter.windows
        index = len(adapter.genes)
        assert windows["n_genes"] == index and len(windows["x"]) == index
        assert torch.equal(windows["gene_index"], torch.arange(index, device=adapter.device))
        assert all(not edges.numel() or int(edges.max()) < index for edges, _ in adapter.graph.values())
        windows["x"] = torch.cat((windows["x"], torch.zeros_like(windows["x"][:1])))
        windows["gene_index"] = torch.arange(index+1, device=adapter.device)
        windows["region"] = torch.cat((windows["region"], windows["region"].new_tensor([2])))
        windows["n_genes"] += 1
        adapter.baseline = adapter.predict_all().clone()
        original_shift = float((adapter.baseline[:index]-original).abs().max())
        assert original_shift < 1e-4, original_shift
        # Verify the added slot reproduces the output AND the sequence gradient
        # of an existing degree-zero target when given the very same features.
        degree = torch.zeros(index, dtype=torch.long, device=adapter.device)
        for edges, _ in adapter.graph.values():
            degree += torch.bincount(edges[1], minlength=index)
        candidate = next(g for g in sorted(adapter.old) if not int(degree[adapter.gene_index[g]])
                         and (JOB/"gradients/crayfish/42"/(g+".npz")).is_file())
        from review import sequences
        check_seq = sequences({candidate})[candidate]
        existing = adapter.gene_index[candidate]
        windows["x"][index] = windows["x"][existing]
        adapter.baseline = adapter.predict_all().clone()
        assert abs(float(adapter.baseline[index]-original[existing])) < 1e-4
        alias = "__disconnected_node_check__"
        adapter.gene_index[alias] = index
        check, _ = single_pass(adapter, encoder, alias, check_seq)
        with np.load(JOB/"gradients/crayfish/42"/(candidate+".npz")) as f:
            saved = f["first_order_delta"]
        assert check is not None and np.array_equal(np.isfinite(saved), np.isfinite(check))
        mask = np.isfinite(check)
        relative_error = float(np.linalg.norm(check[mask]-saved[mask])/max(np.linalg.norm(saved[mask]),1e-12))
        assert relative_error < .03, (candidate, relative_error)
        status("annotation_check_"+device, control=candidate, max_original_prediction_shift=original_shift,
               control_map_relative_error=relative_error, precision="float32")
        # Alternate contexts for the first genes so both paths are tested early.
        neighbors = sorted(g for g in pending if g in adapter.gene_index)
        isolated = sorted(set(pending)-set(neighbors))
        order = isolated[:1]+neighbors[:1]+neighbors[1:]+isolated[1:]
        if device=="cuda" and (JOB/"annotation_check_cpu.json").is_file():
            order.reverse()
        for g in order:
            if device == "cuda":
                pause_point()
            mark = MAPS / (g+".json")
            if mark.exists():
                continue
            lock_path = OUT / f"gene_lock_{int(rows[g]['start']) % 127}"
            with lock_path.open("a") as lock:
                try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError: continue
                if mark.exists(): continue
                added = rows[g]["role"] == "new_no_archived_edge"
                if added:
                    adapter.gene_index[g] = index
                    vector = encoder.encode([dna[g]])[0].to(adapter.device).clone()
                    windows["x"][index] = (vector - adapter.feature_mean) / adapter.feature_std
                    adapter.baseline[index] = adapter.predict_all()[index]
                elif adapter.gene_index[g] >= index:
                    raise ValueError(g)
                baseline = float(adapter.baseline[adapter.gene_index[g]])
                data, quality = single_pass(adapter, encoder, g, dna[g])
                if data is not None:
                    tmp = MAPS / (g+f".{os.getpid()}.tmp.npz")
                    np.savez_compressed(tmp, first_order_delta=data)
                    tmp.replace(mark.with_suffix(".npz"))
                status("annotation/gradients/"+g, gene=g, role=rows[g]["role"], model_uid=42, device=device,
                       expression_present=int(rows[g]["expression_present"]), precision="float32", model_reference=baseline, **quality)
                if added:
                    del adapter.gene_index[g]
    finished = {path.stem for path in MAPS.glob("*.json")}
    assert finished <= dna.keys()
    if finished == dna.keys():
        outcomes = Counter(json.loads(f.read_text())["status"] for f in MAPS.glob("*.json"))
        status("annotation_complete", processed=len(finished), outcomes=dict(outcomes))


def summarize():
    import numpy as np
    flags = [JOB/"gradients_complete.json", JOB/"annotation_complete.json"]
    while not all(f.is_file() for f in flags):
        time.sleep(60)
    totals = {}
    inventory = []
    for row in records(OUT/"genes.tsv.gz"):
        role, g = row["role"], row["gene"]
        folder = JOB/"gradients/crayfish"/row["model_uid"] if role=="heldout_target" else MAPS
        meta = json.loads((folder/(g+".json")).read_text())
        assert meta["gene"] == g
        row["status"] = meta["status"]
        row["gradient_file"] = ""
        if meta["status"] == "scored":
            path = folder/(g+".npz")
            with np.load(path) as data:
                delta = data["first_order_delta"]
            assert delta.shape == (6000, 4)
            values = np.abs(delta).sum(axis=1, dtype=np.float64)/3
            finite = np.isfinite(values)
            assert finite.sum() == meta["covered_bases"]
            for group in ("all", role):
                if group not in totals:
                    totals[group] = (np.zeros(6000), np.zeros(6000, dtype=np.int64))
                scores, counts = totals[group]
                scores[finite] += values[finite]
                counts[finite] += 1
            row["gradient_file"] = str(path.relative_to(JOB))
        inventory.append(row)
    assert len(inventory) == len({r["gene"] for r in inventory}) == json.loads((JOB/"annotation_scope.json").read_text())["total"]
    save_table(OUT/"gradient_inventory.tsv.gz", list(inventory[0]), inventory)
    def profile():
        for group, (sums, counts) in totals.items():
            for ix, (total, n) in enumerate(zip(sums, counts)):
                yield dict(group=group, offset0=ix, end="tss" if ix<3000 else "tts",
                           relative_bp=ix-2000 if ix<3000 else ix-4000,
                           covered_genes=int(n), mean_abs_delta=total/n if n else "")
    save_table(OUT/"gradient_profile.tsv.gz", ["group","offset0","end","relative_bp","covered_genes","mean_abs_delta"],profile())
    status("annotation_summary", total=len(inventory), outcomes=dict(Counter(r["status"] for r in inventory)))


if __name__ == "__main__":
    mode=sys.argv[1]
    try:
        if mode=="prepare":
            prepare()
        elif mode=="summarize":
            summarize()
        elif mode in ("cpu","cuda"):
            compute(mode)
        else:
            raise ValueError(mode)
    except Exception as error:
        status("annotation_error_"+mode, error=repr(error))
        raise
