#!/usr/bin/env python3
"""Prepare complete protein-coding inputs for the updated human/mouse baselines."""

from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pyfaidx import Fasta

from train_HGNT_new_graphs import HERE, V2


ORIGINAL = HERE.parent / "human_mouse"
OUTPUT = HERE / "UpdatedBaselines" / "inputs"
BASELINE = HERE / "Results_NT_Frozen_MLP_ProteinCoding_ThreeSeed_ChrSplit"
GTFS = {
    "human": ORIGINAL / "gencode.v49.primary_assembly.basic.annotation.gtf",
    "mouse": ORIGINAL / "gencode.vM38.primary_assembly.basic.annotation.gtf",
}
GENOMES = {
    "human": ORIGINAL / "GRCh38.primary_assembly.genome.fa",
    "mouse": ORIGINAL / "GRCm39.primary_assembly.genome.fa",
}
ID_PATTERN = re.compile(r'gene_id "([^"]+)"')
BASE_MAP = np.full(256, -1, dtype=np.int8)
for base, channel in (("A", 0), ("T", 1), ("G", 2), ("C", 3)):
    BASE_MAP[ord(base)] = channel


def target_manifest(species):
    path = BASELINE / species / "sequence_only" / "seed_42" / "target_manifest.csv"
    frame = pd.read_csv(path, dtype={"gene_id": str, "chromosome": str, "split": str})
    if frame["gene_id"].duplicated().any() or not frame["label"].notna().all():
        raise ValueError(f"Invalid canonical target manifest: {path}")
    return frame


def old_features(species):
    folder = ORIGINAL / "generated_features"
    paths = list(folder.glob(f"{species}_*_features.csv"))
    if len(paths) != 1:
        raise ValueError(f"Expected one old feature table for {species}: {paths}")
    frame = pd.read_csv(paths[0])
    frame["gene_id"] = frame["gene_id"].astype(str).str.split(".").str[0]
    if frame["gene_id"].duplicated().any():
        raise ValueError("Duplicate canonical IDs in old ML features")
    return frame, paths[0]


def gc(sequence):
    return (sequence.count("G") + sequence.count("C")) / len(sequence) if sequence else 0.0


def cpg(sequence):
    return sequence.count("CG") / len(sequence) * 100 if sequence else 0.0


def parse_relevant_gtf(species, genes):
    locations, cds_limits = {}, {}
    utrs = defaultdict(list)
    with GTFS[species].open("rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9 or fields[2] not in ("gene", "CDS", "UTR"):
                continue
            match = ID_PATTERN.search(fields[8])
            if match is None:
                continue
            gene = match.group(1).split(".")[0]
            if gene not in genes:
                continue
            start0, end = int(fields[3]) - 1, int(fields[4])
            if fields[2] == "gene":
                if gene in locations:
                    raise ValueError(f"Duplicate gene feature for {gene}")
                locations[gene] = (fields[0], start0, end, fields[6])
            elif fields[2] == "CDS":
                current = cds_limits.get(gene)
                cds_limits[gene] = (
                    min(current[0], start0) if current else start0,
                    max(current[1], end) if current else end,
                )
            else:
                utrs[gene].append((start0, end))
    if set(locations) != genes:
        raise ValueError(f"Missing gene annotations: {len(genes - set(locations))}")
    return locations, cds_limits, utrs


def make_ml_features(species, manifest, output_dir):
    output_path = output_dir / f"{species}_ml_features.csv"
    if output_path.exists():
        print(f"ML features already exist: {output_path}", flush=True)
        return output_path
    old, old_path = old_features(species)
    targets = set(manifest["gene_id"])
    missing = targets - set(old["gene_id"])
    if not missing:
        result = old[old["gene_id"].isin(targets)].copy()
    else:
        print(f"{species}: computing ML features for {len(missing):,} missing targets", flush=True)
        locations, cds_limits, utrs = parse_relevant_gtf(species, missing)
        genome = Fasta(str(GENOMES[species]), sequence_always_upper=True)
        records = []
        for count, gene in enumerate(sorted(missing), 1):
            chrom, start, end, strand = locations[gene]
            chrom_len = len(genome[chrom])
            if strand == "+":
                promoter = (max(1, start - 1000), min(chrom_len, start + 500))
                terminator = (max(1, end - 500), min(chrom_len, end + 1000))
            else:
                promoter = (max(1, end - 500), min(chrom_len, end + 1000))
                terminator = (max(1, start - 1000), min(chrom_len, start + 500))
            def fetch(bounds):
                piece = genome[chrom][bounds[0] - 1:bounds[1]]
                return str(piece.reverse.complement.seq if strand == "-" else piece.seq).upper()
            p_seq, t_seq = fetch(promoter), fetch(terminator)
            row = {
                "gene_id": gene, "Chromosome": chrom, "Strand": strand,
                "GC_promoter": gc(p_seq), "CpG_promoter": cpg(p_seq),
                "GC_terminator": gc(t_seq), "CpG_terminator": cpg(t_seq),
                "UTR5_length": 0, "UTR5_GC": 0.0,
                "UTR3_length": 0, "UTR3_GC": 0.0,
            }
            limits = cds_limits.get(gene)
            if limits:
                for utr_start, utr_end in utrs.get(gene, ()):
                    utr_length = utr_end - utr_start
                    midpoint = (utr_start + utr_end) / 2
                    five_prime = midpoint < limits[0] if strand == "+" else midpoint > limits[1]
                    prefix = "UTR5" if five_prime else "UTR3"
                    if utr_length > row[f"{prefix}_length"]:
                        u_piece = genome[chrom][utr_start - 1:utr_end]
                        u_seq = str(u_piece.reverse.complement.seq if strand == "-" else u_piece.seq).upper()
                        row[f"{prefix}_length"] = utr_length
                        row[f"{prefix}_GC"] = gc(u_seq)
            records.append(row)
            if count % 3000 == 0:
                print(f"{species}: computed {count:,}/{len(missing):,} missing ML features", flush=True)
        result = pd.concat((old[old["gene_id"].isin(targets)], pd.DataFrame(records)), ignore_index=True)
    result = manifest[["gene_id"]].merge(result, on="gene_id", how="left", validate="one_to_one")
    if result.isna().any().any() or len(result) != len(manifest):
        raise ValueError(f"Incomplete or nonfinite ML features for {species}")
    result.to_csv(output_path, index=False)
    print(f"Saved {species} ML features: {len(result):,} targets -> {output_path}", flush=True)
    return output_path


def crop_3kb(sequence, strand):
    if len(sequence) != 6000 or strand not in ("+", "-"):
        raise ValueError("Expected strand-aware 6kb DNA input")
    tss_start, tts_start = (1001, 500) if strand == "+" else (1000, 499)
    return sequence[tss_start:tss_start + 1500] + sequence[3000 + tts_start:3000 + tts_start + 1500]


def make_human_3kb(manifest, output_dir):
    output_path = output_dir / "human_3kb_targets.pt"
    if output_path.exists():
        print(f"3kb cache already exists: {output_path}", flush=True)
        return output_path
    ids = manifest["gene_id"].tolist()
    wanted = set(ids)
    sequence_path = V2 / "sequences" / "human_canonical_6kb.tsv.gz"
    matrix = np.zeros((len(ids), 4, 3000), dtype=np.uint8)
    index = {gene: i for i, gene in enumerate(ids)}
    seen = set()
    with gzip.open(sequence_path, "rt") as handle:
        header = next(handle).rstrip("\n").split("\t")
        gene_col, strand_col, seq_col = (header.index(name) for name in ("gene_id", "strand", "sequence"))
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            gene = fields[gene_col]
            if gene not in wanted:
                continue
            if gene in seen:
                raise ValueError(f"Duplicate canonical DNA input: {gene}")
            cropped = crop_3kb(fields[seq_col], fields[strand_col])
            encoded = BASE_MAP[np.frombuffer(cropped.encode("ascii"), dtype=np.uint8)]
            valid = encoded >= 0
            positions = np.flatnonzero(valid)
            matrix[index[gene], encoded[valid], positions] = 1
            seen.add(gene)
            if len(seen) % 3000 == 0:
                print(f"human: encoded {len(seen):,}/{len(ids):,} target 3kb sequences", flush=True)
    if seen != wanted:
        raise ValueError(f"Human canonical sequence source misses {len(wanted - seen)} targets")
    old = torch.load(HERE / "precomputed_sequences" / "human_sequences.pt", map_location="cpu", weights_only=False)
    old_index = {str(gene).split(".")[0]: i for i, gene in enumerate(old["target_genes"])}
    overlap = [gene for gene in ids if gene in old_index]
    chosen = overlap[:min(100, len(overlap))]
    mismatches = [gene for gene in chosen if not np.array_equal(matrix[index[gene]], old["sequences"][old_index[gene]].numpy())]
    if mismatches:
        raise ValueError(f"3kb crop differs from old sequence cache: {mismatches[:5]}")
    print(f"Human 3kb crop exactly matches {len(chosen)} overlapping old genes", flush=True)
    torch.save({
        "sequences": torch.from_numpy(matrix), "target_genes": ids,
        "species": "human", "source": str(sequence_path),
        "crop": {"positive": [1001, 500], "negative": [1000, 499]},
        "channels": ["A", "T", "G", "C"], "length": 3000,
    }, output_path)
    print(f"Saved human 3kb cache: {matrix.shape} -> {output_path}", flush=True)
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", choices=("human", "mouse", "all"), default="all")
    parser.add_argument("--output_dir", type=Path, default=OUTPUT)
    parser.add_argument("--ml_only", action="store_true")
    parser.add_argument("--sequence_only", action="store_true")
    args = parser.parse_args()
    if args.ml_only and args.sequence_only:
        parser.error("Choose at most one of --ml_only or --sequence_only")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    species_list = ("human", "mouse") if args.species == "all" else (args.species,)
    for species in species_list:
        manifest = target_manifest(species)
        if not args.sequence_only:
            make_ml_features(species, manifest, args.output_dir)
        if not args.ml_only and species == "human":
            make_human_3kb(manifest, args.output_dir)
    (args.output_dir / "source_audit.json").write_text(json.dumps({
        "targets": {species: len(target_manifest(species)) for species in species_list},
        "reference": str(BASELINE), "original_directories_modified": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
