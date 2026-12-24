"""Build SeqNetExpr's frozen 6 kb feature caches from the new checkpoints."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from types import ModuleType

from protocol import ALL, ENCODERS, MODELS, TASKS, add_project_imports


def sequence_sources(species):
    add_project_imports()
    if species == "rice":
        from extract_rice_backbone import CACHE, FASTA, rice_sequences
        return [CACHE, FASTA], rice_sequences
    if species == "zebrafish":
        from extract_fish_backbones import CACHE, FASTA, fish_sequences
        return [CACHE, FASTA], fish_sequences
    import extract_window_embeddings as existing

    paths = existing.source_paths(species)
    if species in ("human", "mouse"):
        tail = Path(species) / "seed_42/data/graph_node_manifest.csv"
        manifest = existing.ANIMAL_NODE_DIR / tail
        backup = ALL / "unified_interpretability/results_unified/splits"
        if not manifest.is_file() and (backup / tail).is_file():
            def load_from_verified_manifest(selected):
                original = existing.ANIMAL_NODE_DIR
                existing.ANIMAL_NODE_DIR = backup
                try:
                    return existing.load_sequences(selected)
                finally:
                    existing.ANIMAL_NODE_DIR = original

            return [*paths, backup / tail], load_from_verified_manifest
        paths.append(manifest)
    elif species == "crayfish":
        paths.append(ALL / "new_crayfish/Results_STRING_PPI_Only/network/graph_node_manifest.csv")
    else:
        paths.append(ALL / "new_plant/Results_Plant_AgroNT/embeddings" /
                     f"{species}_agro_embeddings.pt")
    return paths, existing.load_sequences


def use_reference_scan():
    """Use the upstream Mamba reference implementation when the CUDA extension cannot link."""
    if "mamba_ssm" in sys.modules:
        raise RuntimeError("Start a fresh process for the Mamba reference backend")

    def unsupported(*args, **kwargs):
        raise RuntimeError("This Caduceus run uses Mamba's PyTorch reference scan")

    blocked = ModuleType("selective_scan_cuda")
    blocked.fwd = blocked.bwd = unsupported
    sys.modules["selective_scan_cuda"] = blocked
    from mamba_ssm.modules import mamba_simple
    from mamba_ssm.ops.selective_scan_interface import selective_scan_ref

    mamba_simple.selective_scan_fn = selective_scan_ref
    return mamba_simple.Mamba


def load(model_name, directory, device, reference_scan=False):
    from transformers import AutoModelForMaskedLM, AutoTokenizer, PreTrainedTokenizerFast

    local = {"local_files_only": True, "output_loading_info": True}
    if model_name == "plantgfm":
        sys.path.insert(0, str(directory))
        from plantgfm.modeling_plantgfm import PlantGFMForCausalLM
        tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(directory / "tokenizer.json"))
        model, info = PlantGFMForCausalLM.from_pretrained(directory, **local)
        backbone = model.get_decoder()
    else:
        dependency_dir = ALL.parent / "operations/seqnetexpr_backbone_extension" / (
            "caduceus_deps_225" if reference_scan else "caduceus_runtime")
        if dependency_dir.is_dir() and str(dependency_dir) not in sys.path:
            sys.path.insert(0, str(dependency_dir))
        mamba_layer = use_reference_scan() if reference_scan else None
        tokenizer = AutoTokenizer.from_pretrained(directory, trust_remote_code=True,
                                                   local_files_only=True)
        model, info = AutoModelForMaskedLM.from_pretrained(
            directory, trust_remote_code=True, **local)
        backbone = model.caduceus
        if mamba_layer is not None:
            for module in backbone.modules():
                if isinstance(module, mamba_layer):
                    module.use_fast_path = False
    errors = {key: info[key] for key in ("missing_keys", "unexpected_keys", "mismatched_keys",
                                        "error_msgs") if info.get(key)}
    if errors:
        raise RuntimeError(f"Checkpoint weights did not load exactly: {errors}")
    return tokenizer, backbone.to(device).eval().requires_grad_(False)


def pool(model_name, tokenizer, encoder, sequences, device):
    import torch

    seqs = [" ".join(sequence) for sequence in sequences] if model_name == "plantgfm" else sequences
    length = len(sequences[0])
    if any(len(sequence) != length for sequence in sequences):
        raise ValueError("Mixed-length sequences in the same encoder batch")
    with_specials = True
    tokenized = tokenizer(seqs, add_special_tokens=with_specials, truncation=False,
                          return_special_tokens_mask=True, return_tensors="pt")
    ids = tokenized["input_ids"].to(device)
    valid = tokenized["special_tokens_mask"].to(device).eq(0)
    if not valid.sum(dim=1).eq(length).all():
        raise ValueError(f"{model_name}: tokenizer did not retain exactly one token per DNA base")
    with torch.inference_mode():
        hidden = encoder(input_ids=ids, return_dict=True).last_hidden_state
        expected = (*ids.shape, MODELS[model_name][1])
        if hidden.shape != expected:
            raise ValueError(f"{model_name}: got {hidden.shape}, expected {expected}")
        pooled = hidden.float().masked_fill(~valid.unsqueeze(-1), 0).sum(1) / length
    features = pooled.cpu()
    features = features.half()
    if not torch.isfinite(features).all():
        raise ValueError(f"{model_name} returned non-finite features")
    return features


def source_signature(genes, sequences):
    digest = sha256()
    for gene, sequence in zip(genes, sequences, strict=True):
        digest.update(f"{gene}\t{sequence}\n".encode())
    return digest.hexdigest()


def encode(args):
    import torch

    if args.model == "caduceus_ph" and not args.device.startswith("cuda"):
        raise ValueError("Caduceus-Ph uses the official Mamba CUDA runtime")
    folder, dim = MODELS[args.model]
    pooling = "mean final base embeddings excluding added specials and padding"
    weights = args.weights_dir / folder
    manifest = weights / "source_manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"No verified checkpoint manifest: {manifest}")
    if args.probe:
        tok, model = load(args.model, weights, args.device, args.reference_scan)
        sequence = "ACGTN" * 1200
        output = pool(args.model, tok, model, [sequence], args.device)
        print(f"{args.model}: 6000 bp -> {tuple(output.shape)}; finite frozen features", flush=True)
        return
    model = None
    for species in args.species:
        paths, read = sequence_sources(species)
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"{species}: missing frozen input {path}")
        genes, sequences = read(species)
        if args.limit_genes:
            genes, sequences = genes[:args.limit_genes], sequences[:args.limit_genes]
        destination = args.output_dir / args.model / species
        destination.mkdir(parents=True, exist_ok=True)
        config = {"model": args.model, "species": species, "n_genes": len(genes),
                  "checkpoint_manifest_sha256": sha256(manifest.read_bytes()).hexdigest(),
                  "sequence_sha256": source_signature(genes, sequences),
                  "source_sequences": [str(path) for path in paths], "embedding_dim": dim,
                  "window_rule": "Transcription-oriented 6 kb, no truncation",
                  "pooling": pooling,
                  "device_type": args.device.split(":", 1)[0], "chunk_size": args.chunk_size,
                  "batch_size": args.batch_size, "torch_version": str(torch.__version__)}
        if args.model == "caduceus_ph":
            config["mamba_backend"] = "reference" if args.reference_scan else "compiled"
        config_path = destination / "config.json"
        try:
            with config_path.open("x") as handle:
                json.dump(config, handle, indent=2)
        except FileExistsError:
            if json.loads(config_path.read_text()) != config:
                raise ValueError(f"{config_path}: cache configuration changed")
        if model is None:
            tok, model = load(args.model, weights, args.device, args.reference_scan)
        for left in range(0, len(genes), args.chunk_size):
            right = min(left + args.chunk_size, len(genes))
            chunk_path = destination / f"chunk_{left:06d}_{right:06d}.pt"
            if chunk_path.exists():
                saved = torch.load(chunk_path, map_location="cpu", weights_only=True)
                if (saved["gene_ids"] != genes[left:right] or
                        saved["window_x"].shape != (right - left, dim) or
                        not torch.isfinite(saved["window_x"]).all()):
                    raise ValueError(f"Invalid cached chunk: {chunk_path}")
                continue
            chunks = [pool(args.model, tok, model, sequences[i:min(i + args.batch_size, right)],
                           args.device)
                      for i in range(left, right, args.batch_size)]
            record = {"gene_ids": genes[left:right], "window_x": torch.cat(chunks),
                      "offsets": torch.arange(right - left + 1),
                      "window_bp": torch.tensor([[0, 6000]] * (right - left), dtype=torch.int16),
                      "model": args.model, "species": species}
            with NamedTemporaryFile(dir=destination, delete=False) as temp:
                temp_path = Path(temp.name)
                torch.save(record, temp)
            temp_path.replace(chunk_path)
            print(f"{args.model}/{species}: {right}/{len(genes)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--species", nargs="+", choices=sorted({task.species for task in TASKS.values()}))
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--reference-scan", action="store_true",
                        help="Use the official Mamba PyTorch reference scan for Caduceus-Ph")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--weights-dir", type=Path, default=ENCODERS / "weights")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--limit-genes", type=int, default=0)
    args = parser.parse_args()
    if not args.probe and (not args.species or args.output_dir is None):
        parser.error("--species and --output-dir are required for feature extraction")
    if min(args.batch_size, args.chunk_size) < 1 or args.limit_genes < 0:
        parser.error("Invalid batch, chunk, or gene count")
    if args.reference_scan and args.model != "caduceus_ph":
        parser.error("--reference-scan is specific to Caduceus-Ph")
    encode(args)


if __name__ == "__main__":
    main()
