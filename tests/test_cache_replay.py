"""No training, Hub access or benchmark execution."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch
import importlib.util
import zipfile

from seqnetexpr import assets, comparisons, enformer, prepare, reproduce, windows


class TestNewCheckout(TestCase):
    def test_all_preparation_recipes(self):
        matrix = json.loads(prepare.TENSOR_FILE.read_text())
        actual = []
        for species in prepare.SPECIES:
            actual.extend(prepare.outputs(species))
            for path in prepare.ml_files(species):
                self.assertIn("cache_reference/" + path, prepare.TABLE)
            for script, args, cwd in prepare.jobs(species):
                self.assertTrue((reproduce.SOURCE / script).is_file())
                self.assertNotIn("train", script)
        self.assertEqual(sorted(actual), sorted(v["file"] for v in matrix))
        self.assertEqual(len(matrix), 16)

    def test_recorded_extraction_settings(self):
        self.assertEqual(len(windows.RECIPES), 36)
        for key, r in windows.RECIPES.items():
            task = next(t for t, spec in reproduce.TASKS.items() if spec["species"] == r["species"])
            script, args, cwd = reproduce.features(task, r["model"])[0]
            self.assertTrue((reproduce.SOURCE / script).is_file())
            opts = dict(zip(args[::2], args[1::2]))
            self.assertEqual(int(opts.get("--batch_size", opts.get("--batch-size"))), r["batch_size"])
            self.assertEqual(int(opts.get("--chunk_size", opts.get("--chunk-size"))), r["chunk_size"])
            if key in windows.HISTORY:
                self.assertEqual(set(windows.HISTORY[key]), {"config.json", *dict(windows.chunks(r))})
            if r["model"] in reproduce.EXTENSION:
                target = Path("/parent/all") / opts["--output-dir"] / key
                self.assertEqual(target.resolve(), windows.native_dir(Path("/parent"), *key.split("/")).resolve())
                source = reproduce.CONFIG / (r["model"] + "_source.json")
                self.assertEqual(assets.digest(source), r["checkpoint_manifest_sha256"])

    def test_pinned_provider_layout(self):
        with TemporaryDirectory(dir=reproduce.ROOT.parent) as td:
            root = Path(td)
            contents = b"offline layout check"
            rec = {"sha256": hashlib.sha256(contents).hexdigest(), "bytes": len(contents)}
            src = root / enformer.STORE / enformer.REV
            src.mkdir(parents=True)
            with patch.dict(enformer.SPEC, {"files": {"config.json": rec, "pytorch_model.bin": rec}}):
                for name in enformer.SPEC["files"]:
                    (src / name).write_bytes(contents)
                env = enformer.stage_hub(root)
                self.assertEqual(env["HF_HUB_OFFLINE"], "1")
                folder = Path(env["HF_HUB_CACHE"]) / ("models--" + enformer.PROVIDER.replace("/", "--"))
                self.assertEqual((folder / "refs/main").read_text(), enformer.REV)
                (folder / "snapshots" / enformer.REV / "model.safetensors").write_bytes(b"wrong")
                with self.assertRaises(ValueError):
                    enformer.stage_hub(root)

    def test_tensor_metadata_is_excluded(self):
        with TemporaryDirectory() as td:
            path = Path(td) / "a.pt"
            def make(stamp, buf):
                with zipfile.ZipFile(path, "w") as z:
                    z.writestr("m/data.pkl", stamp)
                    z.writestr("m/data/0", buf)
                return prepare.storage_id(path)
            a = make("old", b"content")
            self.assertEqual(a, make("new", b"content"))
            self.assertNotEqual(a, make("new", b"changed"))

    def test_adapter_changes_one_guard(self):
        before = (comparisons.AUX / windows.CONTROL / "train_missing.py").read_text(encoding="utf8")
        after = windows.driver_bytes(comparisons.AUX).decode()
        self.assertEqual(before, after.replace(windows.LOCAL, windows.GUARD))
        self.assertNotIn("archive_verified.json", after)
        compile(after, "train_rebuilt.py", "exec")

    @skipUnless(importlib.util.find_spec("torch"), "CPU tensor validation requires torch")
    def test_invalid_features_and_coverage(self):
        import torch
        r = windows.RECIPES["dnabert2/human"]
        value = dict(model="dnabert2", species="human", gene_ids=["a"], token_limit=512,
                     offsets=torch.tensor([0, 2]), window_x=torch.zeros(2, 768, dtype=torch.float16),
                     window_bp=torch.tensor([[0,3000],[3000,6000]],dtype=torch.int16))
        self.assertEqual(windows.validate_chunk(value, r, 1), ["a"])
        value["window_bp"][0, 1] -= 1
        with self.assertRaises(ValueError):
            windows.validate_chunk(value, r, 1)
        value["window_bp"][0, 1] += 1
        value["window_x"][0, 0] = float("nan")
        with self.assertRaises(ValueError):
            windows.validate_chunk(value, r, 1)

    def test_study_plan_covers_each_seed_and_group(self):
        from seqnetexpr.plan import steps
        lines = list(steps(list(reproduce.TASKS), Path("../example"), comparisons=True))
        trained = [cmd for cmd in lines if cmd[0] == "train"]
        self.assertEqual(len(trained), 78)
        self.assertTrue(all("--run" not in cmd for cmd in trained))
        self.assertEqual(sum(cmd[0] == "extract" for cmd in lines), 45)
        self.assertEqual(sum(cmd[0] == "windows" for cmd in lines), 36)
        self.assertEqual(sum("--controls" in cmd for cmd in lines), 24)
        self.assertEqual(sum(cmd[:2] == ("comparisons", "baseline") for cmd in lines), 212)
        self.assertEqual(sum(cmd[:2] == ("enformer", "extract") for cmd in lines), 2)
        self.assertEqual(sum(cmd[:2] == ("prepare", "verify") for cmd in lines), 9)
        self.assertEqual({cmd[-1] for cmd in lines if cmd[0] == "check_baselines"}, set(reproduce.TASKS))
        self.assertEqual({cmd[-1] for cmd in lines if cmd[0] == "check_network"},
                         {task["species"] for task in reproduce.TASKS.values()})

    def test_single_task_plan_checks_only_requested_inputs(self):
        from seqnetexpr.plan import steps
        lines = list(steps(["mouse_b"], Path("../example"), comparisons=True))
        self.assertEqual([line[3:] for line in lines if line[0] in ("check_baselines", "check_network")],
                         [("--task", "mouse_b")] * 2)
        self.assertFalse(any(line[0].startswith("check_") and "--run" in line for line in lines))

    def test_reference_matrix_plan_keeps_extraction_separate(self):
        from seqnetexpr.plan import steps
        commands = steps(["human_a", "mouse_a"], Path("../reference"),
                         comparisons=True, reference_enformer=True)
        self.assertEqual([line[1] for line in commands if line[0] == "enformer"],
                         ["reference", "check", "reference", "check"])

    def test_network_condition_sets(self):
        from seqnetexpr.check_network import network_index
        from seqnetexpr.check_baselines import methods
        groups = [conditions for key in reproduce.TASKS for conditions in network_index(key).values()]
        self.assertEqual(len(groups), 130)
        self.assertEqual(sum(map(len, groups)), 770)
        self.assertEqual(sum(len(methods(t)) for t in reproduce.TASKS), 212)

    def test_plan_for_clean_human_inputs(self):
        from seqnetexpr.plan import main
        from contextlib import redirect_stdout
        from io import StringIO
        import shlex
        with redirect_stdout(StringIO()) as text:
            main(["--root", "../study", "--task", "human_a", "--comparisons", "--resume",
                  "--raw", "raw inputs.zip", "--archive", "provider.zip"])
        commands = [shlex.split(line) for line in text.getvalue().splitlines() if line.startswith("python ")]
        expr, = [cmd for cmd in commands if cmd[2:4] == ["seqnetexpr.assets", "expression"]]
        self.assertEqual(expr[-2:], ["--source", "raw inputs.zip"])
        genome, = [cmd for cmd in commands if cmd[2:4] == ["seqnetexpr.assets", "genome"]]
        self.assertIn("--resume", genome)
        training = [cmd for cmd in commands if cmd[2] == "seqnetexpr.train"]
        self.assertEqual(sum("--check-only" in cmd for cmd in training), 3)
        self.assertFalse(any("--run" in cmd for cmd in training))

    def test_control_adapter_refuses_changed_chunk(self):
        import json
        with TemporaryDirectory() as td:
            dest = Path(td) / "gena/mouse"
            dest.mkdir(parents=True)
            for name in ["chunk_000000_000001.pt", "config.json"]:
                (dest / name).write_bytes(b"test")
            hashes = {p.name: assets.digest(p) for p in dest.iterdir()}
            item = dict(origin="checked_local_extraction", key="gena/mouse", sha256=hashes)
            (dest / "reproduction_verified.json").write_text(json.dumps(item))
            from textwrap import dedent
            guard = compile(dedent(windows.LOCAL), "pre-fit receipt", "exec")
            env = dict(features=Path(td), model="gena", sp="mouse", json=json)
            exec(guard, env)
            (dest / "config.json").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                exec(guard, env)
