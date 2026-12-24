"""Offline integration checks using synthetic sequences and an encoder test double."""

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

import torch

from examples.rice_demo.extract import agro_tokens, embed, read_fasta
from examples.rice_demo.model import normalize
from examples.rice_demo.train import get_split, load_targets, main
from seqnetexpr.weights import ENCODERS, fetch, verify


class FakeTokenizer:
    pad_token_id = 0
    all_special_ids = [0, 1, 2]

    def __call__(self, batch, **kwargs):
        return {"input_ids": [[1, 3, 4 + i, 2] for i, _ in enumerate(batch)]}


class FakeModel:
    def base_model(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=input_ids.float().unsqueeze(-1))


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            example = Path(folder) / "example"
            example.write_bytes(b"abc")
            info = {"example": {"bytes": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}}
            verify(folder, info)
            example.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "Checksum"):
                verify(folder, info)
        with patch.dict(ENCODERS, {"unknown": {"revision": None, "repo": "example"}}):
            with self.assertRaisesRegex(ValueError, "Historical"):
                fetch("unknown", offline=True)

    def test_registry(self):
        self.assertEqual(len(ENCODERS), 8)
        for spec in ENCODERS.values():
            self.assertRegex(spec["revision"], r"^[a-f0-9]{40}$")
            self.assertTrue(spec["files"])
            for item in spec["files"].values():
                self.assertGreater(item["bytes"], 0)
                self.assertRegex(item["sha256"], r"^[a-f0-9]{64}$")

    def test_pooling(self):
        x = embed("agront", FakeTokenizer(), FakeModel(), ["A", "C"], "cpu")
        torch.testing.assert_close(x, torch.tensor([[3.5], [4.0]]))

    def test_crop(self):
        class Long(FakeTokenizer):
            def __call__(self, *args, **kwargs):
                return {"input_ids": [list(range(1200))]}
        ids, _ = agro_tokens(Long(), ["A"], "cpu")
        self.assertEqual(ids[0].tolist(), list(range(512)) + list(range(688, 1200)))

    def test_direction_and_isolates(self):
        g, available = normalize([(0, 1), (0, 1)], 3, False)
        self.assertEqual(available.tolist(), [False, True, False])
        torch.testing.assert_close(g.to_dense(), torch.tensor([[1., 0., 0.],
                                   [2**-0.5, 0.5, 0.], [0., 0., 1.]]))
        ppi, available = normalize([(0, 1)], 3, True)
        self.assertEqual(available.tolist(), [True, True, False])
        torch.testing.assert_close(ppi.to_dense(), ppi.to_dense().T)

    def test_reject_leakage(self):
        split = get_split(42)
        split["test_chromosomes"] = split["train_chromosomes"]
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            load_targets(None, {}, split)

    def test_synthetic_pipeline(self):
        with tempfile.TemporaryDirectory() as folder:
            self.run_example(Path(folder))

    def run_example(self, base):
        genes = [f"gene{i}" for i in range(12)]
        fasta = base / "input.fa"
        fasta.write_text("".join(f">{g}\n" + "ACGT" * 1500 + "\n" for g in genes))
        seqs = read_fasta(fasta)
        vector = embed("agront", FakeTokenizer(), FakeModel(), list(seqs.values()), "cpu")
        x = torch.zeros(12, 1500)
        x[:, :1] = vector
        features = base / "features.pt"
        torch.save(dict(gene_ids=list(seqs), x=x, encoder="agront",
                        revision=ENCODERS["agront"]["revision"]), features)
        labels = base / "labels.tsv"
        labels.write_text("gene_id\tchromosome\tlog2_mean_tpm_plus_1\n" +
                          "".join(f"{g}\t{i+1}\t{i%5}\n" for i, g in enumerate(genes)))
        graph = base / "edges.tsv"
        graph.write_text("source\ttarget\ngene0\tgene2\ngene1\tgene3\n")
        split = dict(get_split(42), train_n="8", val_n="2", test_n="2")
        output = base / "results"
        with patch("examples.rice_demo.train.get_split", return_value=split), redirect_stdout(io.StringIO()):
            main(features, labels, graph, graph, 42, output, "cpu", 2)
        metrics = json.loads((output / "metrics.json").read_text())
        self.assertEqual(metrics["counts"], dict(train=8, val=2, test=2))
        self.assertEqual({p.name for p in output.iterdir()}, {"metrics.json", "test.csv"})
        self.assertEqual([r.split(",")[0] for r in (output / "test.csv").read_text().splitlines()[1:]],
                         ["gene1", "gene10"])
