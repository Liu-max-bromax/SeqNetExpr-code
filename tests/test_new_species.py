"""Offline checks on synthetic assemblies. No fitted models or downloads."""
import csv
import gzip
import hashlib
from importlib.util import find_spec
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from seqnetexpr import coordinates as coords, new_species as ns

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/new_species"


def reverse(seq):
    return seq.translate(str.maketrans("ACGTN", "TGCAN"))[::-1]


def read_sequences(folder):
    with gzip.open(folder / "all_annotated_genes_6kb.fa.gz", "rt") as stream:
        return {line.strip()[1:]: next(stream).strip() for line in stream}


class InputTest(unittest.TestCase):
    def test_tables(self):
        genes, names, labels, report = ns.check_inputs(EXAMPLE)
        self.assertEqual((len(genes), len(labels), names), (7, 6, ["leaf"]))
        self.assertEqual(labels["G03"], ["0"])
        self.assertNotIn("G07", labels)
        self.assertEqual(report["isolated_targets"], 1)
        self.assertEqual(report["edge_counts"], {"ppi.tsv": 3, "tf.tsv": 2})
        self.assertEqual(set(report["assignments"]), {42, 456, 1024})
        for folds in report["assignments"].values():
            self.assertEqual(set(folds.values()), {"train", "val", "test"})

    def test_reject_invalid_inputs(self):
        for name, row in [("ppi", "G07\tG01"), ("ppi", "G01\tG01"), ("tf", "G05\tBAD"),
                          ("labels", "G07\tnan"), ("genes", "G08\tchr3\t0\t10\t+")]:
            with self.subTest(row=row), TemporaryDirectory() as tmp:
                folder = shutil.copytree(EXAMPLE, Path(tmp) / "tables")
                with (folder / (name + ".tsv")).open("a") as dest:
                    dest.write(row + "\n")
                with self.assertRaises(ValueError):
                    ns.check_inputs(folder)


@unittest.skipUnless(find_spec("pyfaidx"), "Assembly tests need pyfaidx")
class WindowTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        rng = random.Random(53)
        self.ref = {f"chr{i}": "".join(rng.choices("ACGT", k=12000)) for i in (1, 2, 3)}
        self.fa = self.base / "source.fa"
        self.fa.write_text("".join(f">{k}\n{v.lower()}\n" for k, v in self.ref.items()),
                           encoding="ascii", newline="\n")

    def test_strands_overlap_and_padding(self):
        dest = self.base / "out"
        result = ns.prepare(EXAMPLE, self.fa, dest)
        seq = read_sequences(dest)
        a, b, c = self.ref.values()
        self.assertEqual(seq["G01"], a[3000:6000] + a[8000:11000])
        self.assertEqual(seq["G02"], reverse(seq["G01"]))
        self.assertEqual(seq["G03"], "N" * 1900 + b[:1100] + b[500:3500])
        self.assertEqual(seq["G06"], "N" * 1990 + reverse(c[10990:]) + reverse(c[6700:9700]))
        self.assertEqual(seq["G05"], c[500:3500] + c[2500:5500])
        self.assertEqual(list(seq), [f"G0{i}" for i in range(1, 8)])
        self.assertTrue(all(len(s) == 6000 for s in seq.values()))
        self.assertEqual(result["N_bases_including_padding"], 3890)
        self.assertFalse(self.fa.with_suffix(".fa.fai").exists())
        for seed in (42, 456, 1024):
            with (dest / f"target_split_seed_{seed}.tsv").open() as source:
                rows = list(csv.DictReader(source, delimiter="\t"))
            self.assertEqual(len(rows), 6)
            self.assertEqual(len({(row["chromosome"], row["split"]) for row in rows}), 3)
        with self.assertRaises(FileExistsError):
            ns.prepare(EXAMPLE, self.fa, dest)

    def test_both_contig_edges_and_invalid_bounds(self):
        ref = {"c": "ACT"}
        plus = "N" * 2000 + "ACT" + "N" * 997 + "N" * 997 + "ACT" + "N" * 2000
        for strand, expected in [("+", plus), ("-", reverse(plus))]:
            self.assertEqual(coords.join_windows(ref, "c", 1, 3, strand), expected)
        for start, end, strand in [(0, 1, "+"), (2, 1, "-"), (1, 4, "+"), (1, 3, ".")]:
            with self.assertRaises(ValueError):
                coords.join_windows(ref, "c", start, end, strand)

    def test_registry_and_custom_inputs_agree(self):
        ids = self.base / "ids.tsv"
        genes = ns.check_inputs(EXAMPLE)[0]
        ids.write_text("gene_id\n" + "\n".join(genes) + "\n")
        custom = self.base / "custom"
        ns.prepare(EXAMPLE, self.fa, custom)
        expected = read_sequences(custom)
        self.assertEqual(len(coords.SPECIES), 9)
        for sp in coords.SPECIES:
            with self.subTest(species=sp):
                records = [dict(rec) for rec in coords.files_for_genome(sp)]
                for rec in records:
                    path = self.base / rec["path"]
                    path.parent.mkdir(exist_ok=True, parents=True)
                    data = self.fa.read_bytes()
                    if rec["category"] == "annotation":
                        lines = []
                        for g, (c, s, e, d) in reversed(list(genes.items())):
                            attr = (f'gene_id "{g}";' if ".gtf" in path.suffixes else
                                    f"ID=gene-{g};Name={g}" if sp == "crayfish" else f"gene_id={g}")
                            lines.append(f"{c}\t.\tgene\t{s}\t{e}\t.\t{d}\t.\t{attr}\n")
                        data = "".join(lines).encode()
                    data = gzip.compress(data) if path.suffix == ".gz" else data
                    path.write_bytes(data)
                    rec.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
                out = self.base / sp
                with patch.object(coords, "files_for_genome", return_value=records):
                    result = coords.registered(self.base, sp, ids, out)
                self.assertEqual(result["coordinate_scheme"], coords.SCHEME)
                self.assertEqual(read_sequences(out), expected)
                self.assertEqual(list(read_sequences(out)), list(genes))

    def test_unknown_id_stops_annotation_join(self):
        ids = self.base / "ids.tsv"
        ids.write_text("gene_id\nG01\n")
        annotation = self.base / "annotation.gtf"
        annotation.write_text('chr1\t.\tgene\t1\t4\t.\t+\t.\tgene_id "G01.1";\n')
        with self.assertRaisesRegex(ValueError, "missing"):
            coords.select_genes(annotation, ids, "gene_id")


if __name__ == "__main__":
    unittest.main()
