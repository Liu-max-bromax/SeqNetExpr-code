"""Build matched 10-feature sequence/UTR descriptors for zebrafish genes."""

import csv
import gzip
import re
from pathlib import Path

import torch
from pyfaidx import Fasta

from extract_fish_backbones import fasta_records


HERE = Path(__file__).resolve().parent
GTF = HERE / "raw/ensembl_116/Danio_rerio.GRCz11.116.gtf.gz"
GENOME = HERE / "raw/ensembl_116/Danio_rerio.GRCz11.dna.primary_assembly.fa"
OUT = HERE / "prepared/ml_features.tsv"
FIELDS = ("GC_promoter", "CpG_promoter", "GC_terminator", "CpG_terminator",
          "UTR5_length", "UTR5_GC", "UTR5_CpG",
          "UTR3_length", "UTR3_GC", "UTR3_CpG")
GENE = re.compile(r'(?:^|;\s*)gene_id "([^"]+)"')


def composition(sequence):
    sequence = str(sequence).upper()
    if not sequence:
        return 0.0, 0.0
    return ((sequence.count("G") + sequence.count("C")) / len(sequence),
            sequence.count("CG") / len(sequence) * 100.0)


def longest_utrs(genes):
    best = {}
    with gzip.open(GTF, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9:
                raise ValueError("Malformed fish GTF row")
            chrom, _, kind, start, end, _, _, _, attrs = fields
            if kind not in ("five_prime_utr", "three_prime_utr"):
                continue
            match = GENE.search(attrs)
            if match is None or match.group(1) not in genes:
                continue
            gene = match.group(1)
            key = (gene, "UTR5" if kind == "five_prime_utr" else "UTR3")
            begin, stop = int(start) - 1, int(end)
            if begin < 0 or stop <= begin:
                raise ValueError(f"Invalid UTR coordinates for {gene}")
            candidate = (stop - begin, chrom, begin, stop)
            if key not in best or candidate[0] > best[key][0]:
                best[key] = candidate
    return best


def main():
    reference = torch.load(HERE / "prepared/embeddings/fish_nt_embeddings.pt",
                           map_location="cpu", weights_only=False)
    genes = list(reference["gene_ids"])
    source = dict(fasta_records(HERE / "prepared/all_annotated_genes_6kb.fa.gz"))
    if len(genes) != len(set(genes)) or set(source) != set(genes):
        raise ValueError("Fish DNA and graph-node cache disagree")
    best = longest_utrs(set(genes))
    genome = Fasta(str(GENOME), as_raw=True, sequence_always_upper=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("gene_id", *FIELDS), delimiter="\t")
        writer.writeheader()
        for gene in genes:
            sequence = source[gene]
            if len(sequence) != 6000:
                raise ValueError(f"Non-6kb DNA for {gene}")
            p_gc, p_cpg = composition(sequence[1000:2500])
            t_gc, t_cpg = composition(sequence[3500:5000])
            row = {"gene_id": gene, "GC_promoter": p_gc, "CpG_promoter": p_cpg,
                   "GC_terminator": t_gc, "CpG_terminator": t_cpg}
            for kind in ("UTR5", "UTR3"):
                length, gc, cpg = 0, 0.0, 0.0
                if (gene, kind) in best:
                    length, chrom, begin, stop = best[gene, kind]
                    gc, cpg = composition(genome[chrom][begin:stop])
                row[f"{kind}_length"] = length
                row[f"{kind}_GC"] = gc
                row[f"{kind}_CpG"] = cpg
            writer.writerow(row)
    print(f"Saved {len(genes)} fish genes with {len(FIELDS)} features", flush=True)
    print(f"UTR5: {sum((g, 'UTR5') in best for g in genes)}, "
          f"UTR3: {sum((g, 'UTR3') in best for g in genes)}", flush=True)


if __name__ == "__main__":
    main()
