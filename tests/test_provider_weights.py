"""Small offline checks. No model imports, training, or connections to the Hub."""
import hashlib
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

from seqnetexpr import assets, enformer, plan, reproduce


def identity(content):
    return {"bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}


class WeightSelection(unittest.TestCase):
    def test_study_coverage(self):
        index = json.loads((assets.CONFIG / "upstream_archive.json").read_text())
        selected = {k: items for k, _, items in assets.provider_files(index, "all")}
        self.assertEqual(len(selected), 9)
        self.assertEqual(sum(map(len, selected.values())), 72)
        self.assertEqual(assets.provider_groups(["main", "nt"]), ("nt", "agront"))
        self.assertEqual(selected["plantgfm"]["plantgfm/__init__.py"][0], "plantgfm/__init__.py")
        for path, (remote, rec) in selected["enformer"].items():
            self.assertEqual(path, rec["revision"] + "/" + remote)
        self.assertEqual(len({r["revision"] for _, r in selected["enformer"].values()}), 2)
        self.assertEqual(enformer.REV, enformer.SPEC["revision"])

    def test_study_has_one_install_step(self):
        for comparisons, group in [(False, "main"), (True, "all")]:
            steps = list(plan.steps(list(reproduce.TASKS), Path("../study"), comparisons=comparisons))
            installs = [s for s in steps if s[:2] == ("assets", "weights")]
            self.assertEqual(len(installs), 1)
            self.assertEqual(installs[0][-1], group)
        steps = list(plan.steps(["mouse_b"], Path("../study"), comparisons=True, reference_enformer=True))
        installs = [s for s in steps if s[:2] == ("assets", "weights")]
        self.assertEqual(len(installs), 1)
        self.assertNotIn("enformer", installs[0])
        self.assertIn("nt", installs[0])

    def test_list_without_preparation(self):
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()) as text:
            path = Path(folder) / "all"
            assets.main(["weights", "--root", str(path), "--encoder", "main", "--list-only"])
            self.assertIn("agro-nucleotide-transformer-1b", text.getvalue())
            self.assertFalse(path.exists())


class WeightInstaller(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.root = self.folder / "study"
        self.dest = self.root / assets.WEIGHTS["nt"]
        self.data = {"sub/module.py": b"raise AssertionError()", "model.bin": b"synthetic test"}
        self.cfg = self.folder / "upstream_archive.json"
        self.archive = self.folder / "snapshot.zip"
        files = []
        with zipfile.ZipFile(self.archive, "w") as z:
            for name, data in self.data.items():
                p = self.folder / name
                p.parent.mkdir(exist_ok=True)
                p.write_bytes(data)
                z.writestr("nt/" + name, data)
                files.append(dict(file="nt/" + name, provider="example/model", revision="f" * 40,
                                  **identity(data)))
        self.index = dict(files=files, **identity(self.archive.read_bytes()))
        self.cfg.write_text(json.dumps(self.index))
        spec = dict(repo="example/model", revision="f" * 40, files={"model.bin": identity(self.data["model.bin"])})
        self.enterContext(patch.object(assets, "CONFIG", self.folder))
        self.enterContext(patch.dict(assets.ENCODERS, {"nt": spec}))
        self.client = Mock(side_effect=lambda **args: self.folder / args["filename"])
        self.enterContext(patch.dict("sys.modules", {"huggingface_hub": SimpleNamespace(hf_hub_download=self.client)}))
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_pinned_install_reuse_and_verify(self):
        assets.restore_weights(self.root, None, "nt")
        self.client.assert_any_call(repo_id="example/model", filename="sub/module.py",
                                    revision="f" * 40, local_files_only=False)
        self.assertEqual((self.dest / "sub/module.py").read_bytes(), self.data["sub/module.py"])
        self.client.reset_mock()
        reproduce.stage(self.root, "nt", offline=False)
        assets.restore_weights(self.root, None, "nt", verify_only=True)
        self.client.assert_not_called()

    def test_archive_is_local_and_validated(self):
        assets.restore_weights(self.root, self.archive, "nt")
        self.assertEqual((self.dest / "model.bin").read_bytes(), self.data["model.bin"])
        self.archive.write_bytes(b"invalid")
        with self.assertRaises(ValueError):
            assets.restore_weights(self.root, self.archive, "nt")
        self.client.assert_not_called()

    def test_wrong_bytes_fail_without_overwriting(self):
        p = self.folder / "model.bin"
        p.write_bytes(b"malformed data")
        with self.assertRaises(ValueError):
            assets.restore_weights(self.root, None, "nt", offline=True)
        self.assertFalse((self.dest / "model.bin").exists())
        self.assertTrue(all(call.kwargs["local_files_only"] for call in self.client.call_args_list))
        p.write_bytes(self.data["model.bin"])
        self.client.reset_mock()
        assets.restore_weights(self.root, None, "nt", offline=True)
        self.assertEqual(self.client.call_count, 1)
        (self.dest / "model.bin").write_bytes(b"keep")
        with self.assertRaises(ValueError):
            assets.restore_weights(self.root, None, "nt")
        self.assertEqual((self.dest / "model.bin").read_bytes(), b"keep")

    def test_missing_file_no_network(self):
        with self.assertRaises(ValueError):
            assets.restore_weights(self.root, None, "nt", verify_only=True)
        self.client.assert_not_called()
        self.assertFalse(self.root.exists())

    def test_no_floating_version_or_escape(self):
        for field, value in [("revision", "main"), ("file", "nt/../escape"), ("provider", "other/model")]:
            changed = json.loads(self.cfg.read_text())
            changed["files"][0][field] = value
            with self.assertRaises(ValueError):
                list(assets.provider_files(changed, "nt"))

    def test_no_fallback_or_token_in_error(self):
        self.client.side_effect = OSError("private information")
        with self.assertRaises(RuntimeError) as error:
            assets.restore_weights(self.root, None, "nt")
        self.assertNotIn("private information", str(error.exception))
        self.assertIn("example/model/tree/", str(error.exception))
        self.assertEqual(self.client.call_count, 1)
