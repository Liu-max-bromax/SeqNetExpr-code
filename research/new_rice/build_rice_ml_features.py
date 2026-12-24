"""Build the ten established plant ML features for rice graph-node genes."""

import csv
import gzip
from pathlib import Path

import torch
from pyfaidx import Fasta

from extract_rice_backbone import fasta_records


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "raw/ensembl_plants_63"
GFF = SOURCE / "Oryza_sativa.IRGSP-1.0.63.gff3.gz"
GENOME = SOURCE / "Oryza_sativa.IRGSP-1.0.dna.toplevel.fa"
OUT = HERE / "prepared/ml_features.tsv"
FIELDS = ("GC_promoter", "CpG_promoter", "GC_terminator", "CpG_terminator",
          "UTR5_length", "UTR5_GC", "UTR5_CpG",
          "UTR3_length", "UTR3_GC", "UTR3_CpG")


def attributes(text):
    return dict(part.split("=", 1) for part in text.strip().split(";") if "=" in part)


def composition(sequence):
    sequence = str(sequence).upper()
    if not sequence:
        return 0.0, 0.0
    return ((sequence.count("G") + sequence.count("C")) / len(sequence),
            sequence.count("CG") / len(sequence) * 100.0)


def collect_utrs(target_genes):
    transcript_gene, best = {}, {}
    with gzip.open(GFF, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9:
                raise ValueError("Malformed GFF3 row")
            chrom, _, kind, start, end, _, strand, _, raw = fields
            if kind not in ("mRNA", "transcript", "five_prime_UTR", "three_prime_UTR"):
                continue
            attr = attributes(raw)
            if kind in ("mRNA", "transcript"):
                gene = attr.get("Parent", "").removeprefix("gene:")
                if gene in target_genes:
                    transcript_gene[attr["ID"]] = gene
            else:
                for parent in attr.get("Parent", "").split(","):
                    gene = transcript_gene.get(parent)
                    if gene is None:
                        continue
                    key = (gene, "UTR5" if kind == "five_prime_UTR" else "UTR3")
                    begin, stop = int(start) - 1, int(end)
                    if begin < 0 or stop <= begin:
                        raise ValueError(f"Invalid UTR coordinates for {gene}")
                    candidate = (stop - begin, chrom, begin, stop, strand)
                    if key not in best or candidate[0] > best[key][0]:
                        best[key] = candidate
    return best


def main():
    reference = torch.load(HERE / "prepared/embeddings/rice_agro_embeddings.pt",
                           map_location="cpu", weights_only=False)
    genes = list(reference["gene_ids"])
    source = dict(fasta_records(HERE / "prepared/all_annotated_genes_6kb.fa.gz"))
    if len(genes) != len(set(genes)) or set(source) != set(genes):
        raise ValueError("Sequence genes differ from AgroNT graph nodes")
    best = collect_utrs(set(genes))
    genome = Fasta(str(GENOME), as_raw=True, sequence_always_upper=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("gene_id", *FIELDS), delimiter="\t")
        writer.writeheader()
        for gene in genes:
            sequence = source[gene]
            if len(sequence) != 6000:
                raise ValueError(f"Non-6kb sequence: {gene}")
            p_gc, p_cpg = composition(sequence[1000:2500])
            t_gc, t_cpg = composition(sequence[3500:5000])
            row = {"gene_id": gene, "GC_promoter": p_gc, "CpG_promoter": p_cpg,
                   "GC_terminator": t_gc, "CpG_terminator": t_cpg}
            for kind in ("UTR5", "UTR3"):
                length, gc, cpg = 0, 0.0, 0.0
                if (gene, kind) in best:
                    length, chrom, begin, stop, _ = best[gene, kind]
                    gc, cpg = composition(genome[chrom][begin:stop])
                row[f"{kind}_length"] = length
                row[f"{kind}_GC"] = gc
                row[f"{kind}_CpG"] = cpg
            writer.writerow(row)
    print(f"Saved {len(genes)} genes, {len(FIELDS)} ML features to {OUT}", flush=True)
    print(f"Genes with UTR5: {sum((g, 'UTR5') in best for g in genes)}; "
          f"UTR3: {sum((g, 'UTR3') in best for g in genes)}", flush=True)


if __name__ == "__main__":
    main()
