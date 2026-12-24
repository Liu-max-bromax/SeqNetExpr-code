"""Cache shared 3 kb ATGC one-hot DNA for fish CNN comparisons."""

import gzip
import os
from pathlib import Path

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "prepared/all_annotated_genes_3kb_standard.fa.gz"
OUT = HERE / "prepared/fish_3kb_atgc_onehot.pt"


def records(path):
    with gzip.open(path, "rt") as handle:
        while header := handle.readline():
            sequence = handle.readline().strip().upper()
            if not header.startswith(">") or len(sequence) != 3000:
                raise ValueError("Malformed fish 3 kb FASTA")
            yield header[1:].strip().split()[0], sequence


def main():
    reference = torch.load(HERE / "prepared/embeddings/fish_nt_embeddings.pt",
                           map_location="cpu", weights_only=False)
    expected = list(reference["gene_ids"])
    if OUT.exists():
        cache = torch.load(OUT, map_location="cpu", weights_only=False)
        if cache["gene_ids"] == expected and cache["sequences"].shape == (len(expected), 4, 3000):
            print(f"Already complete: {OUT}", flush=True)
            return
        raise ValueError("Existing fish 3 kb cache differs from reference nodes")
    sequences = torch.empty((len(expected), 4, 3000), dtype=torch.uint8)
    count = 0
    allowed = np.frombuffer(b"ACGTRYSWKMBDHVN", dtype=np.uint8)
    for i, (gene, dna) in enumerate(records(SOURCE)):
        if i >= len(expected) or gene != expected[i]:
            raise ValueError(f"FASTA order mismatch at {i}: {gene}")
        bases = np.frombuffer(dna.encode("ascii"), dtype=np.uint8)
        if not np.isin(bases, allowed).all():
            raise ValueError(f"Unexpected DNA symbol in {gene}")
        for channel, base in enumerate(b"ATGC"):
            sequences[i, channel] = torch.from_numpy((bases == base).astype(np.uint8))
        count += 1
    if count != len(expected):
        raise ValueError(f"Incomplete fish 3 kb cache: {count}/{len(expected)}")
    payload = {"gene_ids": expected, "sequences": sequences,
               "channel_order": "ATGC", "sequence_length": 3000,
               "source": str(SOURCE), "species": "zebrafish"}
    temp = OUT.with_suffix(".tmp")
    torch.save(payload, temp)
    os.replace(temp, OUT)
    print(f"Saved {OUT}: {tuple(sequences.shape)}", flush=True)


if __name__ == "__main__":
    main()
