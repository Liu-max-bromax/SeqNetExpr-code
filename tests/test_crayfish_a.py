"""Offline cohort A input checks. No expression-model training."""

import csv
import gzip
import tempfile
import unittest
from pathlib import Path

from seqnetexpr.crayfish_a import expression_labels, sample_ids


class CrayfishAInputs(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.vcf = Path(folder.name) / "samples.vcf.gz"
        self.matrix = Path(folder.name) / "tpm.tsv"
        self.samples = [f"id_{i:03}" for i in range(400)]
        self.targets = [("gene-example", "7")]
        self.write_vcf(self.samples)

    def write_vcf(self, names):
        with gzip.open(self.vcf, "wt") as f:
            f.write("##fileformat=VCFv4.2\n")
            f.write("\t".join("#CHROM POS ID REF ALT QUAL FILTER INFO FORMAT".split() + names) + "\n")

    def write_matrix(self, names, *values):
        with self.matrix.open("w", newline="") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow(["Gene ID", "Name", "Description", "Length", *names])
            for i, row in enumerate(values):
                writer.writerow([f"gene-example.{i}", "", "", 30, *row])

    def test_reordered_samples_ignore_extra_columns(self):
        ids = self.samples[::-1]
        values = [0] * 200 + [3] * 200
        for k in range(11):
            ids.insert(7 * k, f"extra_{k}")
            values.insert(7 * k, "unrelated")
        self.write_matrix(ids, values)
        self.assertEqual(expression_labels(self.matrix, self.vcf, self.targets),
                         [("gene-example", "7", 1.0)])

    def test_pool_versioned_rows_before_transform(self):
        self.write_matrix(self.samples, [2] * 400, [4] * 400)
        self.assertEqual(expression_labels(self.matrix, self.vcf, self.targets)[0][2], 2.0)

    def test_wrong_or_duplicate_vcf_ids(self):
        for ids in (self.samples[:399], self.samples + ["extra"],
                    self.samples[:399] + self.samples[:1]):
            self.write_vcf(ids)
            with self.assertRaisesRegex(ValueError, "400 distinct"):
                sample_ids(self.vcf)

    def test_missing_and_duplicate_expression_ids(self):
        for ids in (self.samples[:399] + ["other"], self.samples + self.samples[:1]):
            self.write_matrix(ids, [0] * len(ids))
            with self.assertRaisesRegex(ValueError, "exactly once"):
                expression_labels(self.matrix, self.vcf, self.targets)

    def test_invalid_matched_values(self):
        for bad in ("", "nan", "inf", "-1"):
            self.write_matrix(self.samples, [0] * 399 + [bad])
            with self.assertRaisesRegex(ValueError, "Invalid TPM"):
                expression_labels(self.matrix, self.vcf, self.targets)
