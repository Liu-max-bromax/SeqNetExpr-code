#!/usr/bin/env python3
"""Validate final graph caches and regenerate provenance-locked summary files."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch

import build_final_networks as build


RAW_ROWS = {
    ("human", "ppi"): 236000,
    ("human", "tf"): 178848,
    ("mouse", "ppi"): 200983,
    ("mouse", "tf"): 72547,
    ("zea", "ppi"): 463918,
    ("zea", "tf"): 304994,
    ("sol", "ppi"): 251123,
    ("sol", "tf"): 325621,
    ("ara", "ppi"): 330243,
    ("ara", "tf"): 687733,
    ("sor", "ppi"): 208228,
    ("sor", "tf"): 382981,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_view(path: Path, strict: dict) -> dict:
    view = torch.load(path, map_location="cpu", weights_only=False)
    if view["gene_ids"] != strict["gene_ids"][: len(view["gene_ids"])]:
        # Plant/human task filtering need not be a prefix, so compare uniqueness below.
        if not set(view["gene_ids"]).issubset(set(strict["gene_ids"])):
            raise ValueError(f"{path.name}: view genes are absent from strict graph")
    if view.get("contains_expression_derived_edges") or view.get("contains_coexpression_edges"):
        raise ValueError(f"{path.name}: expression-derived edge contamination")
    edge_count = view["edge_index"].shape[1]
    for key in ("train_induced_mask", "val_inductive_mask", "test_inductive_mask"):
        if view[key].numel() != edge_count:
            raise ValueError(f"{path.name}: malformed {key}")
    split = view["node_split"]
    edges = view["edge_index"]
    left, right = split[edges[0]], split[edges[1]]
    train = view["train_induced_mask"]
    if bool(((left[train] != 0) | (right[train] != 0)).any()):
        raise ValueError(f"{path.name}: non-training node visible in training graph")
    return {
        "view_nodes": len(view["gene_ids"]),
        "view_edges": edge_count,
        "train_visible_edges": int(train.sum()),
        "val_visible_edges": int(view["val_inductive_mask"].sum()),
        "test_visible_edges": int(view["test_inductive_mask"].sum()),
    }


def main() -> None:
    rows = []
    checksums = []
    for species in build.SPECIES:
        for relation in ("ppi", "tf"):
            strict_path = build.OUTPUT / f"{species}_{relation}_strict.pt"
            view_path = build.OUTPUT / f"{species}_{relation}_views.pt"
            build.validate_graph(strict_path)
            strict = torch.load(strict_path, map_location="cpu", weights_only=False)
            view_stats = validate_view(view_path, strict)
            if relation == "tf" and strict["edge_evidence_mask"].numel() != strict["edge_index"].shape[1]:
                raise ValueError(f"{strict_path.name}: evidence masks are not edge-aligned")
            provenance = strict["provenance"]
            row = {
                "species": species,
                "relation": relation,
                "database": provenance["database"],
                "version": provenance["version"],
                "strict_nodes": len(strict["gene_ids"]),
                "raw_rows": RAW_ROWS[(species, relation)],
                "strict_edges": int(strict["edge_index"].shape[1]),
                **view_stats,
                "directed": bool(strict["directed"]),
                "contains_coexpression_edges": bool(strict["contains_coexpression_edges"]),
                "strict_cache": str(strict_path),
                "view_cache": str(view_path),
            }
            rows.append(row)
            checksums.extend([(sha256(strict_path), strict_path), (sha256(view_path), view_path)])

    reports = build.REPORTS
    reports.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(reports / "final_network_summary.csv", index=False)
    (reports / "final_network_summary.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n"
    )
    (reports / "final_cache_checksums.sha256").write_text(
        "".join(f"{checksum}  {path}\n" for checksum, path in checksums)
    )

    table = [
        "| 物种 | 网络 | 数据库版本 | 原始行 | strict 边 | 训练任务边 |",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in rows:
        table.append(
            f"| {row['species']} | {row['relation']} | {row['database']} {row['version']} | "
            f"{row['raw_rows']:,} | {row['strict_edges']:,} | {row['view_edges']:,} |"
        )
    document = f"""# 最终 PPI 与 TF 网络缓存

生成与复核时间：{datetime.now(timezone.utc).isoformat()}

## 固定网络

- PPI：STRING v12.0 `protein.links`，`combined_score >= 700`，去自环与 AB/BA 重复，边权为 `combined_score / 1000`。论文中应称“蛋白功能关联网络”，不能全部表述为直接物理结合。
- 人类/小鼠 TF：RegNetwork 2025 core TF-target；core 的数据库定义为 `S_final >= 0.8`。官方文本未发布逐边分值，因此使用单位边权。
- 四个植物 TF：PlantRegMap `Regulation merged`，归档日期 2026-09-27。使用单位边权，原始 motif、FunTFBS、ChIP-seq、literature 等证据编码于 `edge_evidence_mask`。
- 共表达网络：不再使用。配置 `COEXPRESSION_ENABLED=False`，全部缓存同时标记 `contains_expression_derived_edges=False` 与 `contains_coexpression_edges=False`。

## 缓存规模

{chr(10).join(table)}

`strict 边`对应完整参考注释节点集合；`训练任务边`对应去掉非核染色体等不参与任务基因后的 `*_views.pt`。

## ID 对齐

- 人鼠：STRING/BioMart 和 NCBI GeneID→GENCODE Ensembl。RegNetwork 一对多映射只接受当前基因集合中的唯一候选。
- 玉米表达、序列及最终训练清单均为 NAM5/v5 `Zm00001eb*`。PlantRegMap 的 B73 v3 `GRMZM2G*` 通过 `B73v3_to_B73v5.tsv`；STRING 的 v4 `Zm00001d*` 通过 `ppi_data/gene_mapping.json`。显式的一对多组装映射按转换表展开并记录，不混用两份映射表。
- 番茄使用 SL3.0 ID 与 BioMart STRING 映射；拟南芥使用 TAIR locus；高粱规范化 `Sobic.*`/`SORBI_3*`。
- leaf/root 共享同一物种网络，任何表达标签均未参与构边。

## 官方来源和官方建议引用

1. STRING 官网与下载：https://string-db.org/ ，https://string-db.org/cgi/download  
   Szklarczyk D, et al. *The STRING database in 2023: protein-protein association networks and functional enrichment analyses for any sequenced genome of interest.* Nucleic Acids Research. 2023;51(D1):D638-D646. doi:10.1093/nar/gkac1000.
2. RegNetwork 2025 官网与下载：https://www.zpliulab.cn/RegNetwork/ ，https://www.zpliulab.cn/RegNetwork/download  
   Li B, Wang C, Wang Y, Li P, Liu ZP. *RegNetwork 2025: an integrative data repository for gene regulatory networks in human and mouse.* Nucleic Acids Research. 2026;54(D1):D1234-D1241. doi:10.1093/nar/gkaf779.
3. PlantRegMap 官网与下载：https://plantregmap.gao-lab.org/ ，https://plantregmap.gao-lab.org/download.php  
   Tian F, Yang DC, Meng YQ, Jin J, Gao G. *PlantRegMap: charting functional regulatory maps in plants.* Nucleic Acids Research. 2020;48(D1):D1104-D1113. doi:10.1093/nar/gkz1020.

BibTeX：`CITATIONS.bib`。机器可读来源：`SOURCES.tsv`。缓存校验值：`processed/reports/final_cache_checksums.sha256`。
"""
    (build.HERE / "FINAL_NETWORKS.md").write_text(document)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
