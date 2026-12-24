"""Build strand-oriented 6 kb inputs for any species in a new directory."""
import argparse
from contextlib import contextmanager
import csv
import gzip
import json
from pathlib import Path
import shutil
import tempfile

from .assets import GENOMES, check_file, files_for_genome, safe

GENES = ["gene_id", "chromosome", "start_1based", "end_1based", "strand"]
SCHEME = "gene-boundaries-v1"
SPECIES = sorted({item["species"] for item in GENOMES})


def gene_table(rows):
    genes = {}
    for gene, chrom, start, end, strand in rows:
        start, end = int(start), int(end)
        if (gene in genes or not gene.isascii() or not gene or ">" in gene or not chrom
                or any(c.isspace() for c in gene + chrom) or strand not in ("+", "-")
                or not 1 <= start <= end):
            raise ValueError(f"Invalid gene or duplicate ID: {gene}")
        genes[gene] = (chrom, start, end, strand)
    if not genes:
        raise ValueError("No genes selected")
    return genes


def join_windows(genome, chrom, start, end, strand):
    """Map a 1-based inclusive gene interval to two oriented half-open windows."""
    from research.extract_new_species_sequences import region
    if chrom not in genome or not 1 <= start <= end <= len(genome[chrom]) or strand not in ("+", "-"):
        raise ValueError(f"Invalid genome interval {chrom} {start} {end} {strand}")
    left, right = start - 1, end
    tss, tts = (left, right) if strand == "+" else (right, left)
    sequence = (region(genome, chrom, tss, -2000, 1000, strand)
                + region(genome, chrom, tts, -1000, 2000, strand))
    if len(sequence) != 6000 or set(sequence) - set("ACGTN") or sequence.count("N") == 6000:
        raise ValueError(f"Check sequence alphabet and assembly at {chrom} {start} {end}")
    return sequence


@contextmanager
def staging(output):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "prepared"
        staged.mkdir()
        yield staged
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        staged.rename(output)


def write_sequences(genes, fasta, staged):
    """Temporary indexes and decompression never alter the reference assembly."""
    from pyfaidx import Fasta
    scratch = staged.parent
    if fasta.suffix == ".gz":
        source = scratch / "assembly.fa"
        with gzip.open(fasta, "rb") as src, source.open("xb") as dst:
            shutil.copyfileobj(src, dst, 1024 * 1024)
        fasta = source
    bases_n = 0
    with Fasta(str(fasta), indexname=str(scratch / "assembly.fai"), as_raw=True,
               sequence_always_upper=True) as genome, gzip.open(
            staged / "all_annotated_genes_6kb.fa.gz", "wt", encoding="ascii", newline="\n") as dest:
        for gene, coords in genes.items():
            sequence = join_windows(genome, *coords)
            dest.write(f">{gene}\n{sequence}\n")
            bases_n += sequence.count("N")
    with (staged / "all_annotated_genes_6kb_metadata.tsv").open("x", encoding="utf8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(GENES)
        writer.writerows((g, *coords) for g, coords in genes.items())
    return dict(coordinate_scheme=SCHEME, nodes=len(genes), N_bases_including_padding=bases_n)


def select_genes(annotation, ids, key):
    """Keep requested gene rows in user order. Do not strip aliases or versions."""
    from research.extract_new_species_sequences import attributes
    with ids.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f, delimiter="\t")
        if next(rows, []) != ["gene_id"]:
            raise ValueError("Expected a single gene_id column")
        order = [gene for gene, in rows]
    wanted = set(order)
    if not wanted or len(wanted) != len(order) or "" in wanted:
        raise ValueError("Supply unique, nonempty gene IDs")
    fmt = "gtf" if ".gtf" in annotation.suffixes else "gff3"
    opener = gzip.open if annotation.suffix == ".gz" else open
    matches = {}
    with opener(annotation, "rt", encoding="utf8") as f:
        for line in f:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != 9 or fields[2] != "gene":
                continue
            gene = attributes(fields[8], fmt).get(key)
            if gene in wanted:
                if gene in matches:
                    raise ValueError(f"Ambiguous annotation ID: {gene}")
                matches[gene] = (fields[0], fields[3], fields[4], fields[6])
    missing = wanted - matches.keys()
    if missing:
        raise ValueError(f"{len(missing)} IDs missing for {key}, including {min(missing)}")
    return gene_table((g, *matches[g]) for g in order)


def registered(root, species, ids, output, key=None):
    refs = {item["category"]: item for item in files_for_genome(species)}
    paths = {k: safe(root, rec["path"]) for k, rec in refs.items()}
    for k, rec in refs.items():
        check_file(paths[k], rec)
    key = key or ("Name" if species == "crayfish" else "gene_id")
    genes = select_genes(paths["annotation"], ids, key)
    with staging(output) as staged:
        report = write_sequences(genes, paths["genome"], staged)
        report.update(species=species, id_attribute=key,
                      reference_sha256={k: rec["sha256"] for k, rec in refs.items()})
        (staged / "input_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Workspace with installed references")
    parser.add_argument("--species", choices=SPECIES, required=True)
    parser.add_argument("--ids", type=Path, required=True, help="One gene_id column, in output order")
    parser.add_argument("--id-attribute", help="Exact GTF/GFF3 attribute used by the ID list")
    parser.add_argument("--out", type=Path, required=True, help="New directory for sequence inputs")
    args = parser.parse_args(argv)
    print(json.dumps(registered(args.root, args.species, args.ids, args.out, args.id_attribute), indent=2))


if __name__ == "__main__":
    main()
