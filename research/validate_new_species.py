"""Validate label, graph, and DNA cache joins without loading DNA into RAM."""

import csv
import gzip
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def ids(path, column):
    with path.open(newline="") as handle:
        return {row[column] for row in csv.DictReader(handle, delimiter="\t")}


def edges(path):
    with path.open(newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        next(reader)
        return {node for row in reader for node in row}


def check_sequences(path, expected_length):
    count = 0
    with gzip.open(path, "rt") as handle:
        while header := handle.readline():
            seq = handle.readline().strip()
            if not header.startswith(">") or len(seq) != expected_length:
                raise ValueError(f"Invalid {path.name} record {count + 1}")
            if set(seq) - set("ACGTN"):
                raise ValueError(f"Unexpected DNA character in {path.name} record {count + 1}")
            count += 1
    return count


def main():
    for name in ("rice", "zebrafish"):
        base = ROOT / f"new_{name}" / "prepared"
        metadata = ids(base / "all_annotated_genes_6kb_metadata.tsv", "gene_id")
        labels = ids(base / "candidate_labels.tsv", "gene_id")
        ppi_nodes = edges(base / "string700_gene_edges.tsv")
        tf_file = ("tflink_tf_target_edges.tsv" if name == "zebrafish"
                   else "plantregmap_tf_target_edges.tsv")
        tf_nodes = edges(base / tf_file)
        counts = {}
        for length in (3, 6):
            suffix = "3kb_standard" if length == 3 else "6kb"
            counts[str(length)] = check_sequences(base / f"all_annotated_genes_{suffix}.fa.gz", length * 1000)
        if counts["3"] != counts["6"] or counts["6"] != len(metadata):
            raise ValueError(f"Sequence count mismatch: {name}")
        if not labels <= metadata or not ppi_nodes <= metadata or not tf_nodes <= metadata:
            raise ValueError(f"Missing sequence for label or graph node: {name}")
        report = {
            "species": name,
            "sequence_records": counts,
            "label_genes": len(labels),
            "label_genes_with_ppi": len(labels & ppi_nodes),
            "label_genes_with_tf": len(labels & tf_nodes),
            "ppi_graph_nodes": len(ppi_nodes),
            "tf_graph_nodes": len(tf_nodes),
            "non_target_graph_neighbours": len((ppi_nodes | tf_nodes) - labels),
        }
        with (base / "validation_report.json").open("w") as handle:
            json.dump(report, handle, indent=2)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
