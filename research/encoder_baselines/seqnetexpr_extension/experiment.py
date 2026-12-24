"""Run the existing SeqNetExpr expression benchmark with additional frozen bases."""

import argparse
from contextlib import contextmanager
from copy import copy
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from protocol import (ALL, ENCODERS, JOURNAL, MODELS, SEEDS, TASKS, Task,
                      add_project_imports, matches_protocol, pairs, paper_graph_choices,
                      uses_original_merged_head)


FISH_LABELS = JOURNAL / "zebrafish_bgee_trial/candidate_labels.tsv"
CRAYFISH_B = JOURNAL / "crayfish_b/labels.csv"


def write_json(path, value, require_match=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if require_match and path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Run inputs have changed: {path}")
        return
    with NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as fp:
        temporary = Path(fp.name)
        json.dump(value, fp, indent=2)
        fp.write("\n")
    temporary.replace(path)


def variants(task, grid, backbone_supplement=False, paper_supplement=False):
    if paper_supplement:
        yield from dict.fromkeys((*variants(task, False, True), *paper_graph_choices(task)))
        return
    if backbone_supplement:
        modes = ("sequence_only", "hgnt", "randomized_graph")
        if task.species == "rice":
            modes += ("graph_no_edges",)
    else:
        modes = task.modes()
    for mode in modes:
        yield mode, "none" if mode == "sequence_only" else task.graph_variant
    if grid and not backbone_supplement:
        for architecture in task.grid():
            yield architecture, architecture


def options(args):
    if getattr(args, "epochs", 300) < 1 or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Expected positive epochs and distinct split seeds")
    tasks = list(TASKS.values()) if not args.tasks else [TASKS[name] for name in args.tasks]
    selected = list(pairs(args.models, tasks, args.both_kingdoms))
    if not selected:
        raise ValueError("No matching model and dataset pairs")
    return selected


def plan(args):
    records = []
    for model, task in options(args):
        for condition, architecture in variants(task, args.architectures, args.backbone_supplement,
                                                args.paper_supplement):
            for seed in args.seeds:
                records.append({"task": task.key, "model": model, "species": task.species,
                                "condition": condition, "architecture": architecture, "seed": seed})
    if args.output_dir:
        write_json(args.output_dir / "experiment_matrix.json", records)
    else:
        for row in records:
            print(row["task"], row["model"], row["condition"], row["architecture"], row["seed"], sep="\t")
    print(f"{len(records)} jobs in the experiment matrix", flush=True)


def paths_for(task, seeds):
    from encode import sequence_sources

    source, _ = sequence_sources(task.species)
    species = task.species
    if species in ("rice", "zebrafish"):
        root = ALL / ("new_rice" if species == "rice" else "new_zebrafish") / "prepared"
        source.extend([root / "string700_gene_edges.tsv", root / (
            "plantregmap_tf_target_edges.tsv" if species == "rice" else "tflink_tf_target_edges.tsv"),
            FISH_LABELS if species == "zebrafish" and task.cohort == "b" else root / "candidate_labels.tsv"])
        source.extend(root / f"target_split_seed_{seed}.tsv" for seed in seeds)
    elif species in ("human", "mouse"):
        from run_alt_expression_backbones import TASKS as alternative
        from train_HGNT_new_graphs import GRAPH_DIR, GTF_PATHS, LABEL_DIR, SPLIT_DIR, embedding_path

        source.extend([Path(GTF_PATHS[species]), LABEL_DIR / f"{species}.csv", SPLIT_DIR / f"{species}.csv",
                       embedding_path(species),
                       *(GRAPH_DIR / f"{species}_{kind}_strict.pt"
                      for kind in ("ppi", "tf"))])
        if task.cohort == "b":
            path = alternative["human_hpa" if species == "human" else "mouse_ebi"][1]
            source.extend(path / f"target_manifest_seed_{seed}.csv" for seed in seeds)
    elif species == "crayfish":
        from string_ppi_backbone_task import NETWORK, NEIGHBOR_EMBEDDINGS, TARGET_EMBEDDINGS
        from train_refseq_protein_coding_baselines import LABELS
        source.extend([NETWORK / "ppi_edges.tsv", TARGET_EMBEDDINGS, NEIGHBOR_EMBEDDINGS,
                       CRAYFISH_B if task.cohort == "b" else LABELS])
    else:
        from train_HGNT import SPECIES_GTF_MAP, SPECIES_ROOT_TPM_MAP, SPECIES_TPM_MAP, data_path

        graph = ALL / "cross_species_v2/network_sources/processed/graphs"
        source.extend(graph / f"{species}_{kind}_strict.pt" for kind in ("ppi", "tf"))
        source.append(Path(data_path(SPECIES_GTF_MAP[species])))
        if task.plant_source == "external":
            source.append(ALL / "new_plant/external_expression/processed" / f"{species}_{task.tissue}_labels.csv")
        else:
            name = (SPECIES_ROOT_TPM_MAP if task.tissue == "root" else SPECIES_TPM_MAP)[species]
            source.append(Path(data_path(f"tpm_counts/{name}")))
    return source


def preflight(args):
    covered = {}
    audit = []
    for model, task in options(args):
        if task.key not in covered:
            covered[task.key] = [str(path) for path in paths_for(task, args.seeds) if not path.is_file()]
        absent = covered[task.key].copy()
        checkpoint = ENCODERS / "weights" / MODELS[model][0] / "source_manifest.json"
        if not checkpoint.is_file():
            absent.append(str(checkpoint))
        if args.features_dir:
            feature = args.features_dir / model / task.species / "config.json"
            if not feature.is_file():
                absent.append(str(feature))
        audit.append({"task": task.key, "model": model, "missing": absent})
        print(task.key, model, "ready for load checks" if not absent else "missing", *absent, sep="\t")
    if args.output_dir:
        write_json(args.output_dir / "input_availability.json", audit)


@contextmanager
def label_environment(task):
    change = {"PLANT_EXPRESSION_SOURCE": task.plant_source, "CRAYFISH_LABELS_FILE": None}
    if task.species == "crayfish" and task.cohort == "b":
        change["CRAYFISH_LABELS_FILE"] = str(CRAYFISH_B)
    original = {name: os.environ.get(name) for name in change}
    try:
        for name, value in change.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        yield
    finally:
        for name, value in original.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def assemble(task, seed, output):
    """Read existing label, chromosome, feature-index, and network sources."""
    import torch
    import train_backbone_comparison as baseline

    species = task.species
    if species == "rice":
        import train_rice_hgnt as rice
        root = rice.HERE / "prepared"
        genes, reference = rice.load_inputs(root / "embeddings/rice_agro_embeddings.pt")
        index = {gene: i for i, gene in enumerate(genes)}
        graph = {"ppi": rice.load_graph(root / "string700_gene_edges.tsv", index, True),
                 "tf": rice.load_graph(root / "plantregmap_tf_target_edges.tsv", index, False)}
        labels, indices, _ = rice.load_target_data(task.tissue, seed, index)
        return genes, reference, graph, labels, indices, None, None
    if species == "zebrafish":
        import train_multistage as fish
        root = fish.HERE / "prepared"
        reference = torch.load(root / "embeddings/fish_nt_embeddings.pt", map_location="cpu",
                               weights_only=False)
        genes = list(reference["gene_ids"])
        index = {gene: i for i, gene in enumerate(genes)}
        graph = {"ppi": fish.load_graph(root / "string700_gene_edges.tsv", index, True),
                 "tf": fish.load_graph(root / "tflink_tf_target_edges.tsv", index, False)}
        label_path = FISH_LABELS if task.cohort == "b" else None
        labels, stage_cols, indices, _ = fish.load_data(seed, genes, label_path)
        if len(stage_cols) != (18 if task.cohort == "a" else 8):
            raise ValueError(f"Wrong output columns for {task.key}")
        return genes, reference["x"], graph, labels, indices, None, label_path
    bundle = baseline.build_task(species, seed, output)
    if species in ("human", "mouse") and task.cohort == "b":
        from run_alt_expression_backbones import apply_manifest
        apply_manifest(bundle, "human_hpa" if species == "human" else "mouse_ebi", species, seed)
    labels, indices, _ = baseline.task_labels(species, task.tissue, seed, bundle)
    graph = {key: edges for key, (edges, _) in bundle["graph"].items()}
    return bundle["genes"], bundle["reference"], graph, labels, indices, bundle, None


def split_record(genes, graph, labels, indices):
    import torch

    sets = {name: set(rows.tolist()) for name, rows in indices.items()}
    if len(sets) != 3 or sum(map(len, sets.values())) != len(set.union(*sets.values())):
        raise ValueError("Target genes overlap between chromosome splits")
    if any(len(rows) < 2 for rows in sets.values()) or len(genes) != len(set(genes)):
        raise ValueError("Insufficient targets or duplicate graph-node IDs")
    digests = {}
    for part, rows in indices.items():
        ids = "\n".join(genes[i] for i in rows.tolist()).encode()
        outcomes = labels[rows].detach().contiguous()
        if not torch.isfinite(outcomes).all():
            raise ValueError(f"Nonfinite labels in {part}")
        digests[part] = sha256(ids + b"\0" + outcomes.numpy().tobytes()).hexdigest()
    incoming = {key: torch.bincount(edges[1, edges[0] != edges[1]], minlength=len(genes))
                for key, edges in graph.items()}
    return {"sha256": digests,
            "graph_sha256": {key: sha256(edges.contiguous().numpy().tobytes()).hexdigest()
                             for key, edges in graph.items()},
            "test_edges": {genes[i]: {key: int(degrees[i]) for key, degrees in incoming.items()}
                           for i in indices["test"].tolist()}}


def merged_graph(graph, count):
    import torch
    from torch_geometric.utils import coalesce

    result = dict(graph)
    result["ppi"] = coalesce(torch.cat(tuple(graph.values()), dim=1), num_nodes=count)
    result["tf"] = result["tf"][:, :0]
    return result


def make_factory(task, architecture):
    from run_crayfish_single_ppi_graph_grid import CrayfishGridRegressor
    from run_plantcad2_graph_grid import PlantCAD2Variant, graph_depth
    if task.species in ("human", "mouse") and "__" in architecture:
        from torch import nn
        from train_backbone_comparison import WindowAggregator, initialized
        from train_HGNT_fusion_depth_grid import FusionDepthRegressor

        class WindowFusionDepthRegressor(nn.Module):
            def __init__(self, dim, dropout, seed):
                super().__init__()
                self.aggregate = WindowAggregator(dim, seed=seed)
                self.head = initialized(lambda: FusionDepthRegressor(512, 512, dropout, architecture),
                                        seed + 202)

            def forward(self, windows, graphs):
                sequence = self.aggregate(windows["x"], windows["gene_index"],
                                          windows["region"], windows["n_genes"])
                return self.head(sequence, graphs).reshape(-1)

        return lambda dim, mode, dropout, seed: WindowFusionDepthRegressor(dim, dropout, seed)

    if task.species == "crayfish":
        operator, fusion = architecture.split("_")
        depth = graph_depth(operator)
        base = operator[:-1] if depth > 1 else operator
        return lambda dim, mode, dropout, seed: CrayfishGridRegressor(dim, dropout, seed, base, depth, fusion)
    return lambda dim, mode, dropout, seed: PlantCAD2Variant(dim, "hgnt", dropout, seed, architecture)


def execute(task, model, label, architecture, seed, data, feature, args):
    import train_backbone_comparison as baseline

    genes, reference, graph, _, _, bundle, label_path = data
    option = copy(args)
    slot = label
    if architecture not in ("none", task.graph_variant, label):
        slot = f"{label}__{architecture}"
    record_dir = args.output_dir / "runs" / task.key / model / slot / f"seed_{seed}"
    original_merged = label == "unified_graph" and uses_original_merged_head(task)
    option.output_dir = record_dir / "original_single_relation" if original_merged else record_dir
    option.plant_expression_source = task.plant_source
    if label == "unified_graph" and not original_merged:
        graph = merged_graph(graph, len(genes))
    prediction_name = "test_predictions.csv"
    if task.species == "zebrafish":
        import train_fish_backbone_graph as fish
        option.labels_file = label_path
        mode = {"hgnt": architecture, "unified_graph": architecture,
                "graph_no_edges": "empty_graph"}.get(label, label)
        fish.train_one(model, mode, seed, genes, feature, graph, option)
        result = option.output_dir / model / mode / f"seed_{seed}" / "result.json"
        prediction_name = "test_predictions.tsv"
    elif task.species == "rice":
        if label == "sequence_only":
            from train_rice_backbone import train_one
            option.overwrite = False
            train_one(model, task.tissue, seed, genes, reference, feature, option)
            result = option.output_dir / model / task.tissue / f"seed_{seed}" / "result.json"
        else:
            from train_rice_plantcad2_graph import train_one
            option.backbone, option.variant, option.extra_operator = model, architecture, None
            option.graph_mode = {"graph_no_edges": "empty", "randomized_graph": "randomized",
                                 "tf_only": "tf_only", "ppi_only": "ppi_only"}.get(label, "real")
            train_one(task.tissue, seed, genes, feature, graph, option)
            location = option.output_dir / model
            if architecture != "gcn2_qv":
                location /= architecture
            if option.graph_mode != "real":
                location /= label.replace("graph_no_edges", "empty_graph")
            result = location / task.tissue / f"seed_{seed}" / "result.json"
    else:
        mode = label if label in ("sequence_only", "unified_graph", *baseline.GRAPH_CONTROLS) else "hgnt"
        factory = make_factory(task, architecture) if mode not in ("sequence_only", "unified_graph") else None
        if "__" in architecture:
            option.epochs = min(args.epochs, 200)
        fusion = architecture.split("__", 1)[1] if "__" in architecture else architecture.rsplit("_", 1)[-1]
        detail = {"graph_variant": architecture if mode != "sequence_only" else None,
                  "graph": label, "graph_fusion": fusion if mode != "sequence_only" else None,
                  "cohort": task.cohort}
        baseline.train_run(option, model, task.species, task.tissue, seed, mode, bundle, feature,
                           model_factory=factory, experiment_config=detail)
        result = option.output_dir / model / task.species / task.tissue / mode / f"seed_{seed}" / "result.json"
    predictions = result.with_name(prediction_name)
    if not result.is_file() or not predictions.is_file():
        raise ValueError(f"Incomplete experiment outputs: {result}")
    record_path = record_dir / "run_record.json"
    if original_merged and record_path.is_file():
        previous = json.loads(record_path.read_text())
        if not matches_protocol(previous):
            write_json(record_dir / "previous_merged_inputs.json", previous, require_match=True)
    record = {
        "task": task.key, "model": model, "condition": label, "architecture": architecture,
        "seed": seed, "result": result.relative_to(args.output_dir).as_posix(),
        "predictions": predictions.relative_to(args.output_dir).as_posix(),
    }
    if original_merged:
        record["graph_implementation"] = "original_single_relation"
    write_json(record_path, record)


def run(args):
    from fcntl import LOCK_EX, flock

    import torch
    import train_backbone_comparison as baseline

    torch.set_num_threads(4)
    if args.epochs != 300 and not args.pilot:
        raise ValueError("Use --pilot for smaller development runs")
    prefix = {"epochs": args.epochs, "device": args.device, "learning_rate": 1e-4,
              "weight_decay": 1e-3, "dropout": 0.3, "patience": 15, "lr_patience": 5,
              "min_lr": 1e-6, "feature_normalization": "train_zscore", "pilot": args.pilot}
    args.__dict__.update(prefix)
    write_json(args.output_dir / "protocol.json", prefix, require_match=True)
    completed = 0
    skipped = 0
    for model, task in options(args):
        required = paths_for(task, args.seeds)
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            print(f"SKIPPED {task.key}/{model}: missing inputs: {', '.join(missing)}", flush=True)
            skipped += 1
            continue
        config = args.features_dir / model / task.species / "config.json"
        if not config.is_file():
            print(f"SKIPPED {task.key}/{model}: missing features: {config}", flush=True)
            skipped += 1
            continue
        write_json(args.output_dir / "feature_manifests" / model / f"{task.species}.json",
                   json.loads(config.read_text()), require_match=True)
        with label_environment(task):
            for seed in args.seeds:
                split = args.output_dir / "splits" / task.key / f"seed_{seed}"
                split.mkdir(parents=True, exist_ok=True)
                with (split / ".run.lock").open("a") as lock:
                    flock(lock.fileno(), LOCK_EX)
                    data = assemble(task, seed, split / "legacy")
                    genes, reference, graph, labels, indices, *_ = data
                    write_json(split / "audit.json", split_record(genes, graph, labels, indices), require_match=True)
                    feature = baseline.load_windows(model, task.species, genes, reference, args.features_dir)
                    for condition, architecture in variants(task, args.architectures, args.backbone_supplement,
                                                            args.paper_supplement):
                        execute(task, model, condition, architecture, seed, data, feature, args)
                        completed += 1
    print(f"Verified {completed} seed-level outputs, skipped {skipped} model-task pairs", flush=True)
    if not completed:
        raise SystemExit("No experiment ran. Resolve the missing source or feature files listed above.")


def smoke():
    import torch
    import train_backbone_comparison as baseline
    import train_fish_backbone_graph as fish

    torch.set_num_threads(2)
    baseline.smoke_test()
    for task in (Task("human", "a"), Task("crayfish", "a"), Task("rice", "a", "leaf")):
        graph = {"ppi": (torch.tensor([[0, 1], [1, 2]]), torch.ones(2))}
        if task.species != "crayfish":
            graph["tf"] = (torch.tensor([[0], [2]]), torch.ones(1))
        for architecture in (task.graph_variant, *task.grid()):
            model = make_factory(task, architecture)(16, "hgnt", 0.3, 42)
            windows = {"x": torch.randn(5, 16), "gene_index": torch.arange(5),
                       "region": torch.full((5,), 2), "n_genes": 5}
            output = model(windows, graph)
            assert output.shape == (5,) and torch.isfinite(output).all()
    with TemporaryDirectory() as directory:
        genes = [f"gene{i}" for i in range(12)]
        edges = torch.tensor([[0, 1, 2, 3, 4, 5, 9], [1, 2, 3, 4, 5, 8, 10]])
        graph = {"ppi": edges, "tf": edges[:, :1]}
        labels = torch.arange(12, dtype=torch.float32)
        index = {"train": torch.arange(6), "val": torch.arange(6, 8), "test": torch.arange(8, 12)}
        bundle = {"genes": genes, "labels_raw": labels, "indices": index,
                  "graph": {key: (edge, torch.ones(edge.shape[1])) for key, edge in graph.items()},
                  "audit": {"synthetic": True}}
        task = Task("human", "a")
        args = argparse.Namespace(output_dir=Path(directory), epochs=1, device="cpu", learning_rate=1e-4,
                                  weight_decay=1e-3, dropout=0.3, patience=15, lr_patience=5,
                                  min_lr=1e-6, feature_normalization="train_zscore")
        data = genes, None, graph, labels, index, bundle, None
        feature = {"x": torch.randn(12, 16), "gene_index": torch.arange(12),
                   "region": torch.full((12,), 2), "source": "synthetic"}
        for mode in task.modes():
            execute(task, "plantgfm", mode, task.graph_variant, 42, data, feature, args)
        write_json(args.output_dir / "splits/human_a/seed_42/audit.json", split_record(genes, graph, labels, index))
        from report import summarize
        summarize(args.output_dir)
        assert (args.output_dir / "tables/paired_by_seed.csv").stat().st_size > 0
    edges = torch.tensor([[0], [1]])
    graphs = {"ppi": (edges, torch.ones(1)), "tf": (edges, torch.ones(1))}
    for outputs in (18, 8):
        model = fish.FishWindowRegressor(16, "gcn2_qv", 0.3, 42, outputs)
        assert model(windows, graphs).shape == (5, outputs)
    print("SeqNetExpr dataset, variant, training and summary smoke checks passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "preflight", "run", "smoke"))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--tasks", nargs="+", choices=TASKS)
    parser.add_argument("--both-kingdoms", action="store_true")
    parser.add_argument("--architectures", action="store_true")
    parser.add_argument("--backbone-supplement", action="store_true",
                        help="Run the paper's backbone comparisons, including the two rice zero-edge rows")
    parser.add_argument("--paper-supplement", action="store_true",
                        help="Run the backbone comparisons and the matched network and architecture supplement")
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--features-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if sum((args.backbone_supplement, args.paper_supplement, args.architectures)) > 1:
        parser.error("Select only one experiment scope")
    if args.paper_supplement and args.both_kingdoms:
        parser.error("The paper supplement uses each backbone on its assigned taxa")
    if args.action == "run" and (args.features_dir is None or args.output_dir is None):
        parser.error("--features-dir and --output-dir are required for run")
    add_project_imports()
    if args.action == "smoke":
        smoke()
    else:
        {"plan": plan, "preflight": preflight, "run": run}[args.action](args)


if __name__ == "__main__":
    main()
