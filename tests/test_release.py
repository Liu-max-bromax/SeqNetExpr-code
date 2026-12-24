"""Negative controls and metadata checks. Never fit a model or use a provider cache."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from seqnetexpr import assets
from seqnetexpr import reproduce as app


class TestRelease(unittest.TestCase):
    def test_private_plantcad_runtime_is_encoder_specific(self):
        with TemporaryDirectory() as work:
            base = Path(work).resolve() / "all"
            runtime = base.parent / "operations/plantcad2_runtime"
            self.assertEqual(app.encoder_environment(base, "plantcad2"), {})
            runtime.mkdir(parents=True)
            self.assertEqual(app.encoder_environment(base, "plantcad2"), {"PYTHONPATH": str(runtime)})
            for other in ("caduceus_ph", "plantgfm", "nt"):
                self.assertEqual(app.encoder_environment(base, other), {})

    def test_assets(self):
        records = assets.ASSETS
        self.assertEqual(len(records), len({r["file"] for r in records}))
        self.assertEqual(len([r for r in records if r["kind"] == "networks"]), 19)
        for r in records:
            self.assertGreater(r["bytes"], 0)
            self.assertEqual(len(bytes.fromhex(r["sha256"])), 32)
            self.assertTrue(r["parts"])
        self.assertEqual(len({r["species"] for r in assets.GENOMES}),9)
        for task, seed in app.RUNS:
            self.assertEqual(set(app.metadata(task,seed)["digests"]), {"train","val","test"})

    def test_missing_maize_stops_before_extraction(self):
        with TemporaryDirectory() as work:
            with self.assertRaisesRegex(ValueError, "zea_counts.csv"):
                assets.preflight(Path(work),"zea_leaf_a")

    def test_genome_offline_checks_uncompressed_and_raw_files(self):
        from unittest.mock import patch
        import gzip
        import hashlib
        with TemporaryDirectory() as td, patch.object(assets.urllib.request, "urlopen") as network:
            base = Path(td)
            dest = base / "input"
            packed = gzip.compress(b"ACGT")
            for action, expected in [("gunzip", b"ACGT"), ("copy", packed)]:
                r = dict(species="rice", category="genome", action=action, path=action,
                         url="https://example.org/build/raw.fa.gz", bytes=len(expected),
                         sha256=hashlib.sha256(expected).hexdigest())
                with patch.object(assets, "GENOMES", [r]):
                    (base / "raw.fa.gz").write_bytes(gzip.compress(b"TGCA"))
                    with self.assertRaises(ValueError):
                        assets.download(dest, "rice", False, source=base)
                    self.assertFalse((dest / action).exists())
                    (base / "raw.fa.gz").write_bytes(packed)
                    assets.download(dest, "rice", False, source=base)
                    self.assertEqual((dest / action).read_bytes(), expected)
            network.assert_not_called()

    def test_crayfish_offline_source_survives_assembly_decompression(self):
        from unittest.mock import patch
        import gzip
        import hashlib
        with TemporaryDirectory() as work, patch.object(assets.urllib.request, "urlopen") as net:
            source = Path(work)
            dest = source / "run"
            rows = []
            for kind, name in (("genome", "genome.fna.gz"), ("annotation", "models.gff.gz")):
                data = gzip.compress(kind.encode())
                (source / name).write_bytes(data)
                rows.append(dict(species="crayfish", category=kind, action="copy", path=name,
                                 url="https://example.org/" + name, bytes=len(data),
                                 sha256=hashlib.sha256(data).hexdigest()))
            with patch.object(assets, "GENOMES", rows):
                assets.download(dest, "crayfish", False, source=source)
                assets.download(dest, "crayfish", False, source=source)
            self.assertEqual((dest / "genome.fna").read_bytes(), b"genome")
            self.assertEqual((dest / "models.gff.gz").read_bytes(), data)
            net.assert_not_called()

    def test_wrong_cohort_rejected(self):
        for sp in ["crayfish","zebrafish"]:
            for seed in app.SEEDS:
                with TemporaryDirectory() as work:
                    path = Path(work)/"result.json"
                    path.write_text("{}")
                    src = sp + "_a"
                    wrong = app.RUNS[sp+"_b",seed]
                    with self.assertRaisesRegex(ValueError,"Unverified"):
                        app.require_identity(path,wrong)
                    spec = app.TASKS[src]
                    details = dict(task=src,seed=seed,split=app.metadata(src,seed),
                                   encoder=spec["encoder"],outputs=spec["outputs"],
                                   result_sha256=assets.digest(path),feature_files={"test":"example"})
                    path.with_name("result.json.seqnetexpr.json").write_text(json.dumps(details))
                    app.require_identity(path,app.RUNS[src,seed])
                    with self.assertRaisesRegex(ValueError,"Wrong task"):
                        app.require_identity(path,wrong)
                    path.write_text("changed")
                    with self.assertRaises(ValueError):
                        app.require_identity(path,app.RUNS[src,seed])

    def test_retry_retains_only_unfinished_transfer(self):
        from unittest.mock import patch
        import gzip
        import hashlib
        import subprocess
        with TemporaryDirectory() as td:
            base = Path(td).resolve()
            packed = gzip.compress(b"ACGT")
            rec = dict(species="rice", category="genome", action="gunzip", path="rice.fa",
                       url="https://example.org/raw.gz", bytes=4,
                       sha256=hashlib.sha256(b"ACGT").hexdigest())
            part = base / ".downloads" / (rec["sha256"] + ".part")
            def transfer(cmd, check):
                self.assertEqual(Path(cmd[cmd.index("--output") + 1]), part)
                self.assertEqual(cmd[cmd.index("--continue-at") + 1], "-")
                self.assertTrue(check)
                if not part.exists():
                    part.write_bytes(packed[:4])
                    raise subprocess.CalledProcessError(22, cmd)
                with part.open("ab") as f:
                    f.write(packed[4:])
            with patch.object(assets, "GENOMES", [rec]), patch.object(assets.shutil, "which", return_value="curl"), \
                    patch.object(assets.subprocess, "run", side_effect=transfer) as pull:
                with self.assertRaises(subprocess.CalledProcessError):
                    assets.download(base, "rice", False, resume=True)
                self.assertEqual(part.read_bytes(), packed[:4])
                self.assertFalse((base/"rice.fa").exists())
                assets.download(base, "rice", False, resume=True)
                assets.download(base, "rice", False, resume=True)
                self.assertEqual(pull.call_count, 2)
                self.assertEqual((base/"rice.fa").read_bytes(), b"ACGT")
                self.assertFalse(part.exists())

    def test_partial_response_restarts_curl_from_disk(self):
        from unittest.mock import patch
        import subprocess
        record = dict(url="https://example.org/raw.gz", sha256="a"*64)
        with TemporaryDirectory() as td, patch.object(assets.shutil, "which", return_value="curl"), \
                patch.object(assets.time, "sleep") as delay, \
                patch.object(assets.subprocess, "run", side_effect=[subprocess.CalledProcessError(18, "curl"), None]) as run:
            assets.resume_file(Path(td).resolve(), record)
            self.assertEqual(run.call_count, 2)
            delay.assert_called_once_with(1)

    def test_damaged_input_never_replaced(self):
        with TemporaryDirectory() as work:
            path = Path(work)/"input"
            path.write_bytes(b"existing")
            with self.assertRaises(ValueError):
                assets.install(path, {"sha256": "a"*64,"bytes":8}, lambda out: out.write(b"replaced"))
            self.assertEqual(path.read_bytes(),b"existing")

    def test_expression_install(self):
        from unittest.mock import patch
        import zipfile
        with TemporaryDirectory() as td:
            source = Path(td) / "private_sources"
            source.mkdir()
            cfg = Path(td) / "manifests"
            cfg.mkdir()
            rows = []
            names = ("all/crayfish/file.xls", "file.xls")
            for name in names:
                path = source / name
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_bytes(name.encode())
                rows.append(dict(file=name, bytes=path.stat().st_size, sha256=assets.digest(path)))
            (cfg / "private_expression_files.json").write_text(json.dumps(rows))
            archive = Path(td) / "inputs.zip"
            with zipfile.ZipFile(archive, "w") as out:
                for name in names:
                    out.write(source / name, "private_sources/" + name)
            with patch.object(assets, "CONFIG", cfg):
                for origin, dest in [(source, "folder"), (archive, "zip")]:
                    root = Path(td) / dest / "all"
                    assets.restore_expression(root, origin)
                    for name in names:
                        self.assertEqual((root.parent / name).read_bytes(), name.encode())
                    with self.assertRaisesRegex(ValueError, "ending in /all"):
                        assets.restore_expression(root.parent, origin)

    def test_network_download_selection(self):
        from unittest.mock import patch
        with TemporaryDirectory() as td, patch.object(assets, "install") as install:
            for species in ("rice", "zebrafish"):
                install.reset_mock()
                assets.download(Path(td), species, False, network_only=True)
                install.assert_called_once()
                self.assertEqual(install.call_args.args[1]["category"], "raw_network")
            with self.assertRaises(ValueError):
                assets.download(Path(td), "human", False, network_only=True)
