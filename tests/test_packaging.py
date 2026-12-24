"""Offline packaging checks. No model, network, shell worker or GPU is used."""
from contextlib import redirect_stdout
import csv
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

from seqnetexpr import assets, environment, folds, inputs, plan, prepare, reproduce


class PackageTest(unittest.TestCase):
    def test_provenance(self):
        providers, items, files = inputs.inventory()
        self.assertEqual(len(items), 184 + 5 + 22 + 22)
        self.assertEqual(set(providers), {p for row in items for p in row['providers'].split()})
        for provider in providers.values():
            self.assertIn(provider["handling"], {"provider", "hold", "credit", "academic"})
            link = provider["evidence"]
            self.assertTrue(link.startswith("https://") or (reproduce.ROOT / link).is_file())
        for record in items:
            self.assertEqual(len(files[record["collection"], record["file"]]["sha256"]), 64)

    def test_inputs_per_task(self):
        for task, spec in reproduce.TASKS.items():
            with self.subTest(task=task):
                base = {row["file"] for row in inputs.select(assets.ASSETS, [task])}
                extended = {row["file"] for row in inputs.select(assets.ASSETS, [task], True)}
                self.assertLessEqual(base, extended)
                for species in inputs.species_for([task]):
                    self.assertLessEqual(set(assets.required(species)), base)
                sp = spec["species"]
                self.assertEqual(any("crayfish" in path for path in extended), sp == "crayfish")
                self.assertTrue(set("cache_reference/" + f for f in prepare.ml_files(sp)) <= extended)
                if sp in assets.PLANTS:
                    self.assertTrue({"plant/ppi_data/mart_export.txt",
                                     "plant/ppi_data/gene_mapping.json"} <= extended)
                if task in ("human_b", "mouse_b"):
                    self.assertLessEqual({i["input_file"] for i in reproduce.rows("restored_inputs.csv")}, base)
                if sp in ("rice", "zebrafish"):
                    extra = {path for path in extended if not path.startswith("new_" + sp + "/")}
                    expected = {"journal_materials/zebrafish_bgee_trial/candidate_labels.tsv"}
                    self.assertEqual(extra, expected if sp == "zebrafish" else set())
                    self.assertEqual(sum("target_split" in path for path in base), 3)

    def test_original_scope(self):
        self.assertIs(inputs.select(assets.ASSETS), assets.ASSETS)
        steps = list(plan.steps(list(reproduce.TASKS), Path("new"), comparisons=True))
        self.assertNotIn("--task", steps[1])
        self.assertEqual(sum(s[0] == "train" for s in steps), 78)
        self.assertEqual(sum(s[:2] == ("comparisons", "baseline") for s in steps), 212)
        self.assertEqual(sum(s[0] == "extract" for s in steps), 45)

    def test_scoped_plan(self):
        for task in reproduce.TASKS:
            steps = list(plan.steps([task], Path("new"), comparisons=True))
            for line in steps:
                if line[:2] in (("assets", "restore"), ("assets", "verify"), ("comparisons", "inputs")):
                    self.assertIn("--task", line)
                    self.assertIn(task, line)
            raw = [s for s in steps if s[:2] == ("assets", "expression")]
            self.assertEqual(len(raw), int(task.startswith("human_")))
            if raw:
                self.assertIn("--gtex-only", raw[0])
                self.assertIn("--download-gtex", raw[0])
            self.assertEqual(len([s for s in steps if s[0] == "train"]), 3)

    def test_read_only_source_and_wrong_version(self):
        with TemporaryDirectory() as td:
            base = Path(td)
            src = base / "input"
            src.mkdir()
            rec = {"file": "item", "bytes": 3, "parts": ["not-in-bundle"],
                   "sha256": hashlib.sha256(b"abc").hexdigest()}
            with patch.object(assets, "ASSETS", [rec]), redirect_stdout(io.StringIO()):
                (src / "item").write_bytes(b"abc")
                assets.restore(base / "out", source=src)
                self.assertEqual((base / "out/item").read_bytes(), b"abc")
                (src / "item").write_bytes(b"xyz")
                with self.assertRaises(ValueError):
                    assets.restore(base / "bad", source=src)
                self.assertFalse((base / "bad/item").exists())

    def test_gtex_without_other_cohorts(self):
        with TemporaryDirectory() as td:
            base = Path(td)
            contents = b"test gzip bytes"
            raw = base / "GTEx_test.gct.gz"
            raw.write_bytes(contents)
            item = dict(file="all/human_mouse/" + raw.name, bytes=len(contents),
                        sha256=hashlib.sha256(contents).hexdigest())
            (base / "private_expression_files.json").write_text(json.dumps(
                [dict(file="all/crayfish/absent"), item, dict(file="absent")]))
            archive = base / "raw.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("private_sources/" + item["file"], contents)
            with patch.object(assets, "CONFIG", base), redirect_stdout(io.StringIO()):
                for i, source in enumerate((raw, base, archive)):
                    root = base / str(i) / "all"
                    assets.restore_expression(root, source, gtex_only=True)
                    self.assertEqual((root.parent / item["file"]).read_bytes(), contents)
                    self.assertFalse((root / "crayfish").exists())
                part = base / "file.part"
                part.write_bytes(contents)
                with patch.object(assets, "resume_file", return_value=part) as fetch:
                    root = base / "remote" / "all"
                    assets.restore_expression(root, base, download_gtex=True)
                    assets.restore_expression(root, base, download_gtex=True)
                    self.assertEqual(fetch.call_count, 1)
                    self.assertIn("/v11/rna-seq/GTEx_test", fetch.call_args.args[1]["url"])
                raw.write_bytes(b"wrong")
                with self.assertRaises(ValueError):
                    assets.restore_expression(base / "bad" / "all", raw, gtex_only=True)
                self.assertFalse((base / "bad" / item["file"]).exists())

    @unittest.skipUnless((folds.RECIPES / folds.WINDOWS).is_file(), "Authorized historical recipe required")
    def test_human_maize_projection_and_reuse(self):
        with TemporaryDirectory() as td, redirect_stdout(io.StringIO()):
            base = Path(td)
            folder = base / "pair"
            folds.prepare(folder, "human-maize")
            subset = folder / folds.WINDOWS
            with subset.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1944)
            self.assertEqual({r["species"] for r in rows}, {"human", "zea"})
            self.assertFalse((folder / folds.CRAYFISH).exists())
            self.assertEqual(len(list(folds.commands("human-maize"))), 2)
            self.assertEqual(len(list(folds.commands("crayfish"))), 2)
            self.assertEqual(len(list(folds.commands())), 4)
            folds.prepare(base / "second", "human-maize", subset)
            with self.assertRaises(ValueError):
                folds.prepare(base / "reject", "human-maize", folds.RECIPES / folds.WINDOWS)
            self.assertFalse((base / "reject").exists())

    def test_environment_records(self):
        with redirect_stdout(io.StringIO()):
            environment.check_records()
        self.assertEqual(environment.requirements("caduceus")["mamba-ssm"], "2.2.5")
        self.assertEqual(environment.requirements("plantcad2")["mamba-ssm"], "2.2.6.post3")
        self.assertFalse(list(environment.mismatches({"torch":"2.6.0"}, lambda _: "2.6.0+cu124")))
        self.assertTrue(list(environment.mismatches({"torch":"2.6.0"}, lambda _: "2.5.0")))


if __name__ == "__main__":
    unittest.main()
