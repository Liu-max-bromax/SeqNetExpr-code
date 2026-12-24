"""Map official PlantRegMap Osj TF regulations to RAP/Ensembl rice genes."""

import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from prepare_new_species import annotation


BASE = Path(__file__).resolve().parent / "new_rice"
GFF = BASE / "raw/ensembl_plants_63/Oryza_sativa.IRGSP-1.0.63.gff3.gz"
RAP_MSU = BASE / "raw/rapdb/RAP-MSU_2022-09-01.txt.gz"
SOURCE = BASE / "raw/plantregmap/regulation_merged_Osj.txt"


def main():
    genes, _ = annotation(GFF, "gff3", {str(i) for i in range(1, 13)})
    msu_to_rap = defaultdict(set)
    with gzip.open(RAP_MSU, "rt") as handle:
        for line in handle:
            rap, msu = line.rstrip("\n").split("\t", 1)
            if rap not in genes:
                continue
            for locus in msu.split(","):
                msu_to_rap[locus.split(".")[0]].add(rap)
    unique = {key: next(iter(value)) for key, value in msu_to_rap.items() if len(value) == 1}
    ambiguous = {key for key, value in msu_to_rap.items() if len(value) > 1}

    def resolve(value):
        if value in genes:
            return value
        return unique.get(value.split(".")[0])

    evidence = defaultdict(set)
    stats = Counter()
    with SOURCE.open() as handle:
        for line in handle:
            row = line.rstrip("\n").split("\t")
            if len(row) < 5 or row[1] != "regulates":
                continue
            stats["source_rows"] += 1
            tf, target = resolve(row[0]), resolve(row[2])
            if not tf or not target:
                stats["unmapped_rows"] += 1
                continue
            if tf == target:
                stats["self_rows"] += 1
                continue
            evidence[(tf, target)].update(item.strip() for item in row[4].split(","))
    out = BASE / "prepared/plantregmap_tf_target_edges.tsv"
    with out.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["tf_gene", "target_gene"])
        writer.writerows(sorted(evidence))
    evidence_file = BASE / "prepared/plantregmap_tf_target_evidence.tsv"
    with evidence_file.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["tf_gene", "target_gene", "evidence"])
        writer.writerows((tf, target, ",".join(sorted(evidence[(tf, target)])))
                         for tf, target in sorted(evidence))
    targets = {target for _, target in evidence}
    report = {
        **stats,
        "unique_msu_to_rap": len(unique),
        "ambiguous_msu_to_rap": len(ambiguous),
        "unique_directed_edges": len(evidence),
        "unique_tfs": len({tf for tf, _ in evidence}),
        "unique_targets": len(targets),
        "protein_coding_targets": sum(genes[t][1] == "protein_coding" for t in targets),
        "edge_file": str(out),
        "evidence_file": str(evidence_file),
    }
    with (BASE / "prepared/plantregmap_report.json").open("w") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
