#!/usr/bin/env python3
"""Build the final external PPI and TF graph caches for the six reference species."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch


HERE = Path(__file__).resolve().parent
V2 = HERE.parent
ALL = V2.parent
HM = ALL / "human_mouse"
PLANT = ALL / "plant"
OLD_GRAPHS = V2 / "graphs"
OUTPUT = HERE / "processed" / "graphs"
REPORTS = HERE / "processed" / "reports"
SPLITS = V2 / "splits"

SPECIES = {
    "human": {"taxid": "9606", "group": "animal"},
    "mouse": {"taxid": "10090", "group": "animal"},
    "zea": {"taxid": "4577", "plant_code": "Zma"},
    "sol": {"taxid": "4081", "plant_code": "Sly"},
    "ara": {"taxid": "3702", "plant_code": "Ath"},
    "sor": {"taxid": "4558", "plant_code": "Sbi"},
}

EVIDENCE_BITS = {
    "motif": 1,
    "motif_CE": 2,
    "FunTFBS": 4,
    "literature": 8,
    "motif_DGF (seedling)": 16,
    "motif_DGF (seed coat)": 32,
    "motif_DGF (root)": 64,
    "motif_DGF (root non hair)": 128,
    "ChIP-seq (seedling)": 256,
    "ChIP-seq (inflorescence)": 512,
}

STRING_CITATION = (
    "Szklarczyk D, et al. The STRING database in 2023. Nucleic Acids Res. "
    "2023;51(D1):D638-D646. doi:10.1093/nar/gkac1000."
)
REGNETWORK_CITATION = (
    "Li B, et al. RegNetwork 2025: an integrative data repository for gene "
    "regulatory networks in human and mouse. Nucleic Acids Res. "
    "2026;54(D1):D1234-D1241. doi:10.1093/nar/gkaf779."
)
PLANTREGMAP_CITATION = (
    "Tian F, Yang DC, Meng YQ, Jin J, Gao G. PlantRegMap: charting functional "
    "regulatory maps in plants. Nucleic Acids Res. 2020;48(D1):D1104-D1113. "
    "doi:10.1093/nar/gkz1020."
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clean(value: object, species: str | None = None) -> str:
    if value is None or pd.isna(value):
        return ""
    result = str(value).strip().upper()
    if re.match(r"^\d+\.", result):
        result = result.split(".", 1)[1]
    if species == "sor" and "SOBIC" in result:
        result = result.replace("SOBIC.", "SORBI_3").replace("SOBIC", "SORBI_3")
    if species == "zea":
        match = re.search(r"(ZM00001[A-Z][0-9]+)", result)
        if match:
            result = match.group(1)
    result = result.split(".", 1)[0]
    return result.replace("_", "") if species else result


def graph_genes(species: str) -> list[str]:
    graph = torch.load(
        OLD_GRAPHS / f"{species}_ppi_strict.pt", map_location="cpu", weights_only=False
    )
    return [str(gene) for gene in graph["gene_ids"]]


def file_record(path: Path) -> dict:
    return {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size}


def save_graph(
    species: str,
    relation: str,
    gene_ids: list[str],
    edge_data: dict[tuple[int, int], tuple[float, int]],
    directed: bool,
    provenance: dict,
) -> Path:
    ordered = sorted(edge_data)
    edge_index = torch.tensor(ordered, dtype=torch.long).t().contiguous()
    if not ordered:
        edge_index = torch.empty((2, 0), dtype=torch.long)
    edge_weight = torch.tensor([edge_data[edge][0] for edge in ordered], dtype=torch.float32)
    payload = {
        "edge_index": edge_index,
        "edge_weight": edge_weight,
        "gene_ids": gene_ids,
        "species": species,
        "relation": relation,
        "directed": directed,
        "provenance": provenance,
        "contains_expression_derived_edges": False,
        "contains_coexpression_edges": False,
        "network_contract_version": "final-external-v1",
    }
    if relation == "tf":
        payload["edge_evidence_mask"] = torch.tensor(
            [edge_data[edge][1] for edge in ordered], dtype=torch.int16
        )
        payload["evidence_bit_schema"] = EVIDENCE_BITS if species not in ("human", "mouse") else {}
    path = OUTPUT / f"{species}_{relation}_strict.pt"
    torch.save(payload, path)
    return path


def build_hm_ppi(species: str, cfg: dict, genes: list[str]) -> dict:
    mart = HM / f"mart_export_{species}.txt"
    links = HM / f"{cfg['taxid']}.protein.links.v12.0.min700.onlyAB.txt.gz"
    gene_index = {clean(gene): index for index, gene in enumerate(genes)}
    protein_to_gene = defaultdict(set)
    frame = pd.read_csv(mart, sep="\t")
    for _, row in frame.iterrows():
        gene = clean(row.get("Gene stable ID"))
        if gene not in gene_index:
            continue
        for column in ("STRING ID", "Protein stable ID"):
            protein = clean(row.get(column))
            if protein:
                protein_to_gene[protein].add(gene)

    edges = {}
    raw = mapped = ambiguous = 0
    with gzip.open(links, "rt") as handle:
        next(handle)
        for line in handle:
            raw += 1
            p1, p2, score = line.split()
            left = protein_to_gene.get(clean(p1), set())
            right = protein_to_gene.get(clean(p2), set())
            if len(left) != 1 or len(right) != 1:
                ambiguous += bool(left and right)
                continue
            i = gene_index[next(iter(left))]
            j = gene_index[next(iter(right))]
            if i == j:
                continue
            mapped += 1
            edge = (i, j) if i < j else (j, i)
            weight = float(score) / 1000.0
            edges[edge] = (max(weight, edges.get(edge, (0.0, 0))[0]), 0)

    provenance = {
        "database": "STRING",
        "version": "12.0",
        "network_semantics": "protein functional association; not restricted to physical binding",
        "official_download_page": "https://string-db.org/cgi/download",
        "filter": "combined_score >= 700; onlyAB reciprocal deduplication",
        "edge_weight": "combined_score / 1000; duplicate gene edges retain maximum",
        "mapping": "STRING/protein stable ID to a unique current Ensembl gene via archived BioMart",
        "source_files": [file_record(links), file_record(mart)],
        "citation": STRING_CITATION,
    }
    output = save_graph(species, "ppi", genes, edges, False, provenance)
    return summary(species, "ppi", genes, raw, mapped, ambiguous, edges, output, provenance)


def load_maize_crosswalk() -> tuple[Path, dict[str, set[str]]]:
    path = PLANT / "TF-Target" / "B73v3_to_B73v5.tsv"
    mapping = defaultdict(set)
    with path.open() as handle:
        for line in handle:
            old, new = line.rstrip("\n").split("\t", 1)
            mapping[clean(old, "zea")].update(clean(item, "zea") for item in new.split(",") if item)
    return path, mapping


def load_maize_ppi_crosswalk() -> tuple[Path, dict[str, set[str]]]:
    path = PLANT / "ppi_data" / "gene_mapping.json"
    raw = json.loads(path.read_text())
    mapping = defaultdict(set)
    for old, new_values in raw.get("v4_to_v5", {}).items():
        mapping[clean(old, "zea")].update(
            clean(item, "zea") for item in new_values if item
        )
    return path, mapping


def plant_string_map(
    species: str, taxid: str, genes: list[str], wanted: set[str]
) -> tuple[dict, list[Path]]:
    normalized = defaultdict(set)
    for gene in genes:
        normalized[clean(gene, species)].add(gene)
    maize_path, maize = load_maize_ppi_crosswalk()
    sol_path = PLANT / "ppi_data" / "mart_export.txt"
    sol = {}
    if species == "sol":
        for _, row in pd.read_csv(sol_path, sep="\t").iterrows():
            string_id = str(row.get("STRING ID", "")).strip()
            if string_id and string_id.lower() != "nan":
                sol[string_id] = clean(row.get("Gene stable ID"), species)
    mapping = defaultdict(set)
    source_files = []
    for suffix in ("info", "aliases"):
        path = PLANT / "ppi_data" / f"{taxid}.protein.{suffix}.v12.0.txt.gz"
        source_files.append(path)
        with gzip.open(path, "rt") as handle:
            next(handle)
            for line in handle:
                fields = line.rstrip("\n").split("\t")
                if len(fields) < 2:
                    continue
                string_id, alias = fields[0], fields[1]
                if string_id not in wanted:
                    continue
                key = clean(alias, species)
                candidates = maize.get(key, {key}) if species == "zea" else {sol.get(string_id, key)}
                resolved = {gene for candidate in candidates for gene in normalized.get(candidate, set())}
                if resolved:
                    mapping[string_id].update(resolved)
    if species == "zea":
        source_files.append(maize_path)
    if species == "sol":
        source_files.append(sol_path)
    return mapping, source_files


def build_plant_ppi(species: str, cfg: dict, genes: list[str]) -> dict:
    links = PLANT / "ppi_data" / f"{cfg['taxid']}.protein.links.v12.0.min700.onlyAB.txt.gz"
    wanted = set()
    with gzip.open(links, "rt") as handle:
        next(handle)
        for line in handle:
            p1, p2, _ = line.split()
            wanted.add(p1)
            wanted.add(p2)
    mapping, mapping_files = plant_string_map(species, cfg["taxid"], genes, wanted)
    gene_index = {gene: index for index, gene in enumerate(genes)}
    edges = {}
    raw = mapped = ambiguous = 0
    with gzip.open(links, "rt") as handle:
        next(handle)
        for line in handle:
            raw += 1
            p1, p2, score = line.split()
            left, right = mapping.get(p1, set()), mapping.get(p2, set())
            if not left or not right:
                continue
            ambiguous += len(left) > 1 or len(right) > 1
            for left_gene in left:
                for right_gene in right:
                    i, j = gene_index[left_gene], gene_index[right_gene]
                    if i == j:
                        continue
                    mapped += 1
                    edge = (i, j) if i < j else (j, i)
                    weight = float(score) / 1000.0
                    edges[edge] = (max(weight, edges.get(edge, (0.0, 0))[0]), 0)
    provenance = {
        "database": "STRING",
        "version": "12.0",
        "network_semantics": "protein functional association; not restricted to physical binding",
        "official_download_page": "https://string-db.org/cgi/download",
        "filter": "combined_score >= 700; onlyAB reciprocal deduplication",
        "edge_weight": "combined_score / 1000; duplicate gene edges retain maximum",
        "mapping": "STRING aliases plus explicit assembly crosswalks; one-to-many assembly mappings are expanded and counted",
        "source_files": [file_record(path) for path in [links, *mapping_files]],
        "citation": STRING_CITATION,
    }
    output = save_graph(species, "ppi", genes, edges, False, provenance)
    return summary(species, "ppi", genes, raw, mapped, ambiguous, edges, output, provenance)


def ncbi_to_ensembl(species: str, genes: list[str]) -> tuple[dict[str, set[str]], list[Path]]:
    current = {gene.split(".", 1)[0] for gene in genes}
    mapping = defaultdict(set)
    mart = HM / f"mart_export_{species}.txt"
    with mart.open(newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            ncbi = row.get("NCBI gene (formerly Entrezgene) ID", "").strip()
            ensembl = row.get("Gene stable ID", "").strip().split(".", 1)[0]
            if ncbi and ensembl in current:
                mapping[ncbi].add(ensembl)
    gene2ensembl = HERE / "raw" / "ncbi" / "gene2ensembl_human_mouse_2026-09-25.tsv.gz"
    taxid = SPECIES[species]["taxid"]
    with gzip.open(gene2ensembl, "rt", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row.get("#tax_id") != taxid:
                continue
            ncbi = row.get("GeneID", "").strip()
            ensembl = row.get("Ensembl_gene_identifier", "").strip().split(".", 1)[0]
            if ncbi and ensembl in current:
                mapping[ncbi].add(ensembl)
    return mapping, [mart, gene2ensembl]


def build_regnetwork(species: str, genes: list[str]) -> dict:
    source = HERE / "raw" / "regnetwork2025" / f"{species}_core" / f"{species}_core_TF_Target.txt"
    mapping, mapping_files = ncbi_to_ensembl(species, genes)
    gene_index = {gene.split(".", 1)[0]: index for index, gene in enumerate(genes)}
    edges = {}
    raw = mapped = ambiguous = 0
    with source.open() as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 6:
                continue
            raw += 1
            left = mapping.get(fields[1].removeprefix("NCBI:"), set())
            right = mapping.get(fields[3].removeprefix("NCBI:"), set())
            if len(left) != 1 or len(right) != 1:
                ambiguous += bool(left and right)
                continue
            edge = (gene_index[next(iter(left))], gene_index[next(iter(right))])
            if edge[0] == edge[1]:
                continue
            mapped += 1
            edges[edge] = (1.0, 0)
    provenance = {
        "database": "RegNetwork",
        "version": "2025 core",
        "official_download_page": "https://www.zpliulab.cn/RegNetwork/download",
        "filter": "official core TF-target set; database paper defines S_final >= 0.8",
        "edge_weight": "unit weight; downloaded core files do not expose per-edge S_final",
        "mapping": "NCBI Gene ID to exactly one current GENCODE Ensembl gene via archived NCBI gene2ensembl and BioMart; ambiguous mappings excluded",
        "source_files": [file_record(path) for path in [source, *mapping_files]],
        "citation": REGNETWORK_CITATION,
    }
    output = save_graph(species, "tf", genes, edges, True, provenance)
    return summary(species, "tf", genes, raw, mapped, ambiguous, edges, output, provenance)


def build_plant_tf(species: str, cfg: dict, genes: list[str]) -> dict:
    source = PLANT / "TF-Target" / f"regulation_merged_{cfg['plant_code']}.txt"
    normalized = defaultdict(set)
    for gene in genes:
        normalized[clean(gene, species)].add(gene)
    maize_path, maize = load_maize_crosswalk()
    gene_index = {gene: index for index, gene in enumerate(genes)}

    def resolve(raw_id: str) -> set[str]:
        key = clean(raw_id, species)
        candidates = maize.get(key, {key}) if species == "zea" else {key}
        return {gene for candidate in candidates for gene in normalized.get(candidate, set())}

    edges = {}
    raw = mapped = ambiguous = 0
    with source.open(errors="replace") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 5:
                continue
            raw += 1
            left, right = resolve(fields[0]), resolve(fields[2])
            if not left or not right:
                continue
            mask = 0
            for evidence in (item.strip() for item in fields[4].split(",")):
                if evidence not in EVIDENCE_BITS:
                    raise ValueError(f"Unknown PlantRegMap evidence: {evidence}")
                mask |= EVIDENCE_BITS[evidence]
            ambiguous += len(left) > 1 or len(right) > 1
            for left_gene in left:
                for right_gene in right:
                    edge = (gene_index[left_gene], gene_index[right_gene])
                    if edge[0] == edge[1]:
                        continue
                    mapped += 1
                    old_mask = edges.get(edge, (1.0, 0))[1]
                    edges[edge] = (1.0, old_mask | mask)
    files = [source]
    if species == "zea":
        files.append(maize_path)
    provenance = {
        "database": "PlantRegMap",
        "version": "official Regulation merged download archived 2026-09-27",
        "official_download_page": "https://plantregmap.gao-lab.org/download.php",
        "filter": "all Regulation merged edges whose endpoints map uniquely to the current assembly",
        "edge_weight": "unit weight; source evidence retained in edge_evidence_mask",
        "mapping": "stable-ID normalization; explicit maize B73 v3 to NAM5 one-to-many mappings are expanded and counted",
        "source_files": [file_record(path) for path in files],
        "citation": PLANTREGMAP_CITATION,
    }
    output = save_graph(species, "tf", genes, edges, True, provenance)
    return summary(species, "tf", genes, raw, mapped, ambiguous, edges, output, provenance)


def summary(species, relation, genes, raw, mapped, ambiguous, edges, output, provenance):
    return {
        "species": species,
        "relation": relation,
        "database": provenance["database"],
        "version": provenance["version"],
        "nodes": len(genes),
        "raw_rows": raw,
        "mapped_rows_before_deduplication": mapped,
        "ambiguous_mapped_rows_excluded": ambiguous,
        "unique_edges": len(edges),
        "output": str(output),
    }


def split_path(species: str) -> Path:
    direct = SPLITS / f"{species}.csv"
    return direct if direct.exists() else SPLITS / f"{species}_leaf.csv"


def build_view(species: str, relation: str) -> dict:
    graph_path = OUTPUT / f"{species}_{relation}_strict.pt"
    graph = torch.load(graph_path, map_location="cpu", weights_only=False)
    frame = pd.read_csv(split_path(species), dtype=str)
    assignment = dict(zip(frame["gene_id"], frame["split"]))
    split_code = {"train": 0, "val": 1, "test": 2}
    old_ids = graph["gene_ids"]
    retained = [i for i, gene in enumerate(old_ids) if gene in assignment]
    old_to_new = torch.full((len(old_ids),), -1, dtype=torch.long)
    old_to_new[retained] = torch.arange(len(retained))
    genes = [old_ids[i] for i in retained]
    node_split = torch.tensor([split_code[assignment[g]] for g in genes], dtype=torch.int8)
    keep = (old_to_new[graph["edge_index"][0]] >= 0) & (old_to_new[graph["edge_index"][1]] >= 0)
    edges = old_to_new[graph["edge_index"][:, keep]]
    source_split, target_split = node_split[edges[0]], node_split[edges[1]]
    train = (source_split == 0) & (target_split == 0)
    if graph["directed"]:
        val_cross = (source_split == 0) & (target_split == 1)
        test_cross = (source_split == 0) & (target_split == 2)
    else:
        val_cross = ((source_split == 0) & (target_split == 1)) | ((source_split == 1) & (target_split == 0))
        test_cross = ((source_split == 0) & (target_split == 2)) | ((source_split == 2) & (target_split == 0))
    payload = {
        "edge_index": edges,
        "edge_weight": graph["edge_weight"][keep],
        "gene_ids": genes,
        "node_split": node_split,
        "split_code": split_code,
        "train_induced_mask": train,
        "val_inductive_mask": train | val_cross,
        "test_inductive_mask": train | test_cross,
        "full_external_prior_mask": torch.ones(edges.shape[1], dtype=torch.bool),
        "directed": graph["directed"],
        "relation": relation,
        "species": species,
        "visibility_contract": {
            "train": "train-train edges only",
            "validation": "train graph plus train-to-validation external-prior edges",
            "test": "train graph plus train-to-test external-prior edges",
            "full_external_prior": "transductive supplement only; prohibited in strict inductive main results",
        },
        "provenance": graph["provenance"],
        "contains_expression_derived_edges": False,
        "contains_coexpression_edges": False,
        "network_contract_version": graph["network_contract_version"],
    }
    if relation == "tf":
        payload["edge_evidence_mask"] = graph["edge_evidence_mask"][keep]
        payload["evidence_bit_schema"] = graph["evidence_bit_schema"]
    output = OUTPUT / f"{species}_{relation}_views.pt"
    torch.save(payload, output)
    return {
        "species": species,
        "relation": relation,
        "view_nodes": len(genes),
        "view_edges": int(edges.shape[1]),
        "train_edges": int(train.sum()),
        "val_visible_edges": int((train | val_cross).sum()),
        "test_visible_edges": int((train | test_cross).sum()),
        "output": str(output),
    }


def validate_graph(path: Path) -> None:
    graph = torch.load(path, map_location="cpu", weights_only=False)
    edges = graph["edge_index"]
    weights = graph["edge_weight"]
    if edges.ndim != 2 or edges.shape[0] != 2 or edges.shape[1] != weights.numel():
        raise ValueError(f"{path.name}: malformed edge tensors")
    if edges.numel() and (int(edges.min()) < 0 or int(edges.max()) >= len(graph["gene_ids"])):
        raise ValueError(f"{path.name}: edge index outside node range")
    if edges.numel() and bool((edges[0] == edges[1]).any()):
        raise ValueError(f"{path.name}: self-loop found")
    if not bool(torch.isfinite(weights).all()) or bool(((weights < 0) | (weights > 1)).any()):
        raise ValueError(f"{path.name}: invalid edge weights")
    pairs = list(map(tuple, edges.t().tolist()))
    if len(pairs) != len(set(pairs)):
        raise ValueError(f"{path.name}: duplicate edges")
    if graph.get("contains_expression_derived_edges") or graph.get("contains_coexpression_edges"):
        raise ValueError(f"{path.name}: prohibited expression-derived edges")


def write_document(rows: list[dict], views: list[dict]) -> None:
    table = [
        "| 物种 | 网络 | 数据库版本 | 原始行 | 唯一边 | 歧义映射丢弃 |",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in rows:
        table.append(
            f"| {row['species']} | {row['relation']} | {row['database']} {row['version']} | "
            f"{row['raw_rows']:,} | {row['unique_edges']:,} | {row['ambiguous_mapped_rows_excluded']:,} |"
        )
    text = f"""# 最终 PPI 与 TF 网络缓存

生成时间：{datetime.now(timezone.utc).isoformat()}

## 固定版本

- PPI：STRING v12.0 `protein.links`，`combined_score >= 700`，仅保留 AB，边权为 `combined_score / 1000`。准确名称是蛋白功能关联网络，不宣称全部为直接物理结合。
- 人类/小鼠 TF：RegNetwork 2025 core TF-target；数据库论文中 core 定义为 `S_final >= 0.8`，下载文件不提供逐边分值，因此缓存使用单位边权。
- 四个植物 TF：PlantRegMap `Regulation merged`，来源快照归档于 2026-09-27；单位边权，并在 `edge_evidence_mask` 中保留 motif、FunTFBS、ChIP-seq、literature 等原始证据。
- 共表达网络：永久排除。所有缓存均标记 `contains_expression_derived_edges=False` 和 `contains_coexpression_edges=False`。

## 最终规模

{chr(10).join(table)}

## 映射与防泄漏

- 人鼠 RegNetwork 的 NCBI-to-Ensembl 一对多映射采用保守规则：只接受当前基因集合中的唯一候选。
- 植物跨组装映射来自显式版本转换表；玉米 TF 的 B73 v3-to-NAM5 和 PPI 的 v4-to-v5 一对多关系按转换表展开，并单独报告受影响的原始行数。
- 自环删除，重复边合并；STRING 重复基因边取最大 combined score。
- `*_views.pt` 保存严格归纳可见性：训练仅 train-train；验证/测试只额外开放 train 到对应集合的外部先验边。
- leaf/root 共享同一物种网络，表达标签不参与网络构建。

## 官方来源与引用

1. STRING 下载页：https://string-db.org/cgi/download  
   {STRING_CITATION}
2. RegNetwork 2025 下载页：https://www.zpliulab.cn/RegNetwork/download  
   {REGNETWORK_CITATION}
3. PlantRegMap 下载页：https://plantregmap.gao-lab.org/download.php  
   {PLANTREGMAP_CITATION}

BibTeX 见 `../../CITATIONS.bib`，原始文件校验值见 `../../checksums/SHA256SUMS`。
"""
    (HERE / "FINAL_NETWORKS.md").write_text(text)
    contract = {
        "version": "final-external-v1",
        "relations": ["ppi", "tf"],
        "coexpression_enabled": False,
        "graph_directory": str(OUTPUT),
        "species": list(SPECIES),
        "strict_cache_pattern": "{species}_{relation}_strict.pt",
        "training_cache_pattern": "{species}_{relation}_views.pt",
    }
    (HERE / "network_contract.json").write_text(json.dumps(contract, indent=2) + "\n")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    rows = []
    for species in SPECIES:
        cfg = SPECIES[species]
        print(f"Building final networks: {species}", flush=True)
        genes = graph_genes(species)
        if cfg.get("group") == "animal":
            rows.append(build_hm_ppi(species, cfg, genes))
            rows.append(build_regnetwork(species, genes))
        else:
            rows.append(build_plant_ppi(species, cfg, genes))
            rows.append(build_plant_tf(species, cfg, genes))
    views = []
    for species in SPECIES:
        for relation in ("ppi", "tf"):
            validate_graph(OUTPUT / f"{species}_{relation}_strict.pt")
            views.append(build_view(species, relation))
            validate_graph(OUTPUT / f"{species}_{relation}_views.pt")
    pd.DataFrame(rows).to_csv(REPORTS / "final_network_summary.csv", index=False)
    pd.DataFrame(views).to_csv(REPORTS / "final_graph_view_summary.csv", index=False)
    (REPORTS / "final_network_summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    (REPORTS / "final_graph_view_summary.json").write_text(json.dumps(views, indent=2) + "\n")
    write_document(rows, views)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
