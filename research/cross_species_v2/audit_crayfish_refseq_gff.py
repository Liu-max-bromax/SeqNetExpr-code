#!/usr/bin/env python3
"""Audit the assembly-matched Procambarus clarkii RefSeq GFF before extraction."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
RAW = HERE / "network_sources" / "raw" / "crayfish_refseq"
GFF = RAW / "GCF_040958095.1_FALCON_Pclarkii_2.0_genomic.gff.gz"
ASSEMBLY = RAW / "GCF_040958095.1_FALCON_Pclarkii_2.0_assembly_report.txt"
PROTEIN = RAW / "GCF_040958095.1_FALCON_Pclarkii_2.0_protein.faa.gz"
MANIFEST = HERE / "gene_manifests" / "crayfish.csv"
REPORT_DIR = HERE / "reports" / "crayfish_refseq_audit"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def attrs(text: str) -> dict[str, str]:
    result = {}
    for token in text.rstrip().split(";"):
        if "=" in token:
            key, value = token.split("=", 1)
            result[key] = value
    return result


def assembly_sequences() -> tuple[dict[str, dict], Counter]:
    sequences = {}
    roles = Counter()
    with ASSEMBLY.open(errors="replace") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9:
                continue
            sequence_name, role, assigned, _, genbank, _, refseq, _, length = fields[:9]
            record = {
                "sequence_name": sequence_name,
                "role": role,
                "assigned_molecule": assigned,
                "genbank": genbank,
                "refseq": refseq,
                "length": int(length),
            }
            sequences[refseq] = record
            roles[role] += 1
    return sequences, roles


def protein_ids() -> set[str]:
    identifiers = set()
    with gzip.open(PROTEIN, "rt") as handle:
        for line in handle:
            if line.startswith(">"):
                identifiers.add(line[1:].split(None, 1)[0])
    return identifiers


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open(newline="") as handle:
        task_rows = list(csv.DictReader(handle))
    task_genes = {row["gene_id"] for row in task_rows}

    assembly, assembly_roles = assembly_sequences()
    fasta_proteins = protein_ids()
    metadata = {}
    sequence_regions = {}
    feature_counts = Counter()
    gene_biotypes = Counter()
    gene_strands = Counter()
    gene_records = {}
    transcripts_by_gene = defaultdict(set)
    proteins_by_gene = defaultdict(set)
    cds_proteins = set()
    unknown_sequence_rows = 0

    with gzip.open(GFF, "rt") as handle:
        for line in handle:
            if line.startswith("#!"):
                key, _, value = line[2:].partition(" ")
                metadata[key] = value.strip()
                continue
            if line.startswith("##sequence-region"):
                _, accession, start, end = line.rstrip().split()
                sequence_regions[accession] = (int(start), int(end))
                continue
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9:
                continue
            accession, source, feature, start, end, _, strand, _, attribute_text = fields
            feature_counts[feature] += 1
            if accession not in assembly:
                unknown_sequence_rows += 1
            attribute = attrs(attribute_text)
            if feature in {"gene", "pseudogene"}:
                gene_id = attribute.get("ID", "")
                if gene_id:
                    gene_records[gene_id] = {
                        "accession": accession,
                        "chromosome": assembly.get(accession, {}).get("assigned_molecule", ""),
                        "start": int(start),
                        "end": int(end),
                        "strand": strand,
                        "feature": feature,
                        "biotype": attribute.get("gene_biotype", "unknown"),
                        "gene_symbol": attribute.get("gene", attribute.get("Name", "")),
                        "source": source,
                    }
                    gene_biotypes[attribute.get("gene_biotype", "unknown")] += 1
                    gene_strands[strand] += 1
            parent = attribute.get("Parent", "")
            if feature in {"mRNA", "transcript", "lnc_RNA", "ncRNA", "tRNA", "rRNA"}:
                for gene_id in parent.split(","):
                    if gene_id.startswith("gene-"):
                        transcripts_by_gene[gene_id].add(attribute.get("ID", ""))
            if feature == "CDS":
                protein = attribute.get("protein_id", "")
                gene_symbol = attribute.get("gene", "")
                gene_id = f"gene-{gene_symbol}" if gene_symbol else ""
                if protein:
                    cds_proteins.add(protein)
                if gene_id and protein:
                    proteins_by_gene[gene_id].add(protein)

    task_matched = task_genes & set(gene_records)
    unmatched = sorted(task_genes - set(gene_records))
    task_records = [gene_records[gene] for gene in task_matched]
    task_biotypes = Counter(record["biotype"] for record in task_records)
    task_strands = Counter(record["strand"] for record in task_records)
    task_chromosomes = Counter(record["chromosome"] for record in task_records)
    task_with_transcript = {gene for gene in task_matched if transcripts_by_gene.get(gene)}
    task_with_protein = {gene for gene in task_matched if proteins_by_gene.get(gene)}
    missing_proteins = sorted(cds_proteins - fasta_proteins)

    region_mismatches = []
    for accession, (start, end) in sequence_regions.items():
        record = assembly.get(accession)
        if record is None or start != 1 or end != record["length"]:
            region_mismatches.append({
                "accession": accession,
                "gff_start": start,
                "gff_end": end,
                "assembly_length": record["length"] if record else None,
            })

    summary = {
        "files": {
            "gff": str(GFF),
            "assembly_report": str(ASSEMBLY),
            "protein_fasta": str(PROTEIN),
            "task_manifest": str(MANIFEST),
        },
        "checksums_sha256": {str(path): sha256(path) for path in (GFF, ASSEMBLY, PROTEIN)},
        "gff_metadata": metadata,
        "assembly": {
            "sequence_count": len(assembly),
            "role_counts": dict(assembly_roles),
            "sequence_region_count": len(sequence_regions),
            "sequence_region_mismatches": region_mismatches,
            "feature_rows_on_unknown_sequences": unknown_sequence_rows,
        },
        "annotation": {
            "feature_counts": dict(feature_counts),
            "gene_count": len(gene_records),
            "gene_biotype_counts": dict(gene_biotypes),
            "gene_strand_counts": dict(gene_strands),
            "genes_with_transcript": sum(bool(value) for value in transcripts_by_gene.values()),
            "genes_with_protein": sum(bool(value) for value in proteins_by_gene.values()),
            "unique_cds_proteins": len(cds_proteins),
            "protein_fasta_records": len(fasta_proteins),
            "cds_proteins_missing_from_fasta": len(missing_proteins),
        },
        "task_mapping": {
            "task_gene_count": len(task_genes),
            "exact_gff_matches": len(task_matched),
            "exact_match_pct": round(100 * len(task_matched) / len(task_genes), 4),
            "unmatched": len(unmatched),
            "matched_with_transcript": len(task_with_transcript),
            "matched_with_protein": len(task_with_protein),
            "matched_biotype_counts": dict(task_biotypes),
            "matched_strand_counts": dict(task_strands),
            "matched_chromosome_counts": dict(sorted(task_chromosomes.items(), key=lambda item: int(item[0]) if item[0].isdigit() else 10**9)),
        },
        "status": "PASS" if not region_mismatches and not unknown_sequence_rows and len(task_matched) else "REVIEW",
    }
    (REPORT_DIR / "crayfish_refseq_gff_audit.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    (REPORT_DIR / "unmatched_task_genes.txt").write_text("\n".join(unmatched) + "\n")
    with (REPORT_DIR / "matched_task_gene_coordinates.tsv").open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["gene_id", "chromosome", "refseq_accession", "start", "end", "strand", "biotype", "transcript_count", "protein_count"])
        for gene in sorted(task_matched):
            record = gene_records[gene]
            writer.writerow([
                gene, record["chromosome"], record["accession"], record["start"], record["end"],
                record["strand"], record["biotype"], len(transcripts_by_gene.get(gene, ())),
                len(proteins_by_gene.get(gene, ())),
            ])

    lines = [
        "# 小龙虾 RefSeq GFF 提取前审计",
        "",
        f"- 状态：**{summary['status']}**",
        f"- 组装：`{metadata.get('genome-build-accession', '')}` / `{metadata.get('genome-build', '')}`",
        f"- 注释：`{metadata.get('annotation-source', '')}`，日期 `{metadata.get('annotation-date', '')}`",
        f"- Assembly report 序列：{len(assembly):,}；GFF sequence-region：{len(sequence_regions):,}",
        f"- GFF 基因/假基因记录：{len(gene_records):,}",
        f"- 任务基因：{len(task_genes):,}",
        f"- 精确匹配：{len(task_matched):,}（{summary['task_mapping']['exact_match_pct']:.2f}%）",
        f"- 未匹配：{len(unmatched):,}",
        f"- 匹配且有转录本：{len(task_with_transcript):,}",
        f"- 匹配且有 RefSeq 蛋白：{len(task_with_protein):,}",
        f"- 匹配基因链方向：`+` {task_strands.get('+', 0):,}；`-` {task_strands.get('-', 0):,}",
        f"- GFF/assembly 长度不一致：{len(region_mismatches)}",
        f"- 未知 sequence 上的 feature 行：{unknown_sequence_rows}",
        f"- CDS protein_id 在 protein FASTA 中缺失：{len(missing_proteins)}",
        "",
        "## 任务基因 biotype",
        "",
        "| biotype | 基因数 |",
        "|---|---:|",
    ]
    lines.extend(f"| {key} | {value:,} |" for key, value in task_biotypes.most_common())
    lines.extend([
        "",
        "## 提取前结论",
        "",
        "GFF 可用于按真实链方向确定 gene-level TSS/TTS。未匹配任务基因必须单独处理；在用户确认片段长度、部位和未匹配策略前，不生成序列缓存。",
        "",
    ])
    (REPORT_DIR / "CRAYFISH_REFSEQ_GFF_AUDIT.md").write_text("\n".join(lines))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
