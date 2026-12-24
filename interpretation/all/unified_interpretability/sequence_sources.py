"""Recover the exact 6 kb input DNA for a small set of target genes."""

from __future__ import annotations

import csv
import gzip
from pathlib import Path

from train_unified import ALL


def load_sequences(species: str, gene_ids: list[str]) -> dict[str, str]:
    wanted = set(gene_ids)
    if species == "human":
        context = (ALL / "new_human_mouse/processed_features/new_graph_context"
                   / "human_new_graph_context_6kb.tsv.gz")
        if not context.exists():
            context = ALL / "encoder_baselines/sequences/human_new_graph_context_6kb.tsv.gz"
        paths = [ALL / "cross_species_v2/sequences/human_canonical_6kb.tsv.gz", context]
    elif species == "crayfish":
        paths = [ALL / "new_crayfish/refseq_sequence_cache/crayfish_sequences_6000.tsv.gz",
                 ALL / "new_crayfish/refseq_sequence_cache/string_ppi_neighbor_sequences_6000.tsv.gz"]
    elif species == "zea":
        paths = [ALL / "encoder_baselines/sequences/zea_shared_6kb.tsv.gz"]
    else:
        raise ValueError(f"Unsupported species: {species}")
    sequences = {}
    for path in paths:
        with gzip.open(path, "rt") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            if not {"gene_id", "sequence"}.issubset(reader.fieldnames or []):
                raise ValueError(f"Invalid sequence columns in {path}")
            for row in reader:
                gene = row["gene_id"].split(".")[0] if species == "human" else row["gene_id"]
                if gene not in wanted:
                    continue
                raw = row["sequence"].upper()
                sequence = "".join(base if base in "ACGTN" else "N" for base in raw)
                if gene in sequences and sequences[gene] != sequence:
                    raise ValueError(f"Conflicting 6 kb sequence for {gene}")
                sequences[gene] = sequence
    missing = wanted - sequences.keys()
    if missing:
        raise ValueError(f"No 6 kb sequence for {len(missing)} genes: {sorted(missing)[:5]}")
    malformed = [gene for gene, seq in sequences.items() if len(seq) != 6000]
    if malformed:
        raise ValueError(f"Non-6 kb sequence(s): {malformed[:5]}")
    return sequences


def encoder_config(species: str) -> dict:
    if species == "zea":
        return {"kind": "agro_nt",
                "model_path": str(ALL / "pretrain_model/agro-nucleotide-transformer-1b"),
                "max_tokens": 1024, "sequence_length": 6000}
    if species in {"human", "crayfish"}:
        return {"kind": "nucleotide_transformer",
                "model_path": str(ALL / "pretrain_model/Nucleotide-Transformer"),
                "max_tokens": 1000, "sequence_length": 6000}
    raise ValueError(species)
