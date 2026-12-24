"""Map TFLink Danio rerio NCBI Gene IDs to Ensembl GRCz11 gene IDs."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from prepare_new_species import annotation


BASE = Path(__file__).resolve().parent / "new_zebrafish"
GTF = BASE / "raw/ensembl_116/Danio_rerio.GRCz11.116.gtf.gz"
ZFIN = BASE / "raw/zfin_2026-10-27"
TFLINK = BASE / "raw/tflink_v1/TFLink_Danio_rerio_interactions_All_simpleFormat_v1.0.tsv"


def main():
    genes, _ = annotation(GTF, "gtf", {str(i) for i in range(1, 26)})
    zfin_to_ensembl = defaultdict(set)
    with (ZFIN / "ensembl_1_to_1.txt").open() as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 4:
                continue
            ens = fields[3]
            if ens in genes:
                zfin_to_ensembl[fields[0]].add(ens)
    ncbi_to_zfin = defaultdict(set)
    with (ZFIN / "gene.txt").open() as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 4 or not fields[3].isdigit():
                continue
            ncbi_to_zfin[fields[3]].add(fields[0])
    ncbi_map = defaultdict(set)
    for ncbi, zfin_ids in ncbi_to_zfin.items():
        if len(zfin_ids) == 1:
            ncbi_map[ncbi].update(zfin_to_ensembl[next(iter(zfin_ids))])
    unique = {key: next(iter(value)) for key, value in ncbi_map.items() if len(value) == 1}
    ambiguous = {key for key, value in ncbi_map.items() if len(value) > 1}
    edges = set()
    stats = Counter()
    with TFLINK.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            stats["source_rows"] += 1
            tf = unique.get(row["NCBI.GeneID.TF"])
            target = unique.get(row["NCBI.GeneID.Target"])
            if not tf or not target:
                stats["unmapped_rows"] += 1
                continue
            if tf == target:
                stats["self_rows"] += 1
                continue
            edges.add((tf, target))
    out = BASE / "prepared/tflink_tf_target_edges.tsv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["tf_gene", "target_gene"])
        writer.writerows(sorted(edges))
    targets = {target for _, target in edges}
    report = {
        **stats,
        "zfin_ids_with_ensembl_match": len(zfin_to_ensembl),
        "ncbi_ids_with_unique_ensembl_match": len(unique),
        "ncbi_ids_with_ambiguous_ensembl_match": len(ambiguous),
        "unique_directed_edges": len(edges),
        "unique_tfs": len({tf for tf, _ in edges}),
        "unique_targets": len(targets),
        "protein_coding_targets": sum(genes[t][1] == "protein_coding" for t in targets),
        "file": str(out),
    }
    with (BASE / "prepared/tflink_report.json").open("w") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
