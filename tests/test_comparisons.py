"""Offline cross-checks. No training, downloads or access to private files."""
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest

from seqnetexpr import comparisons as app


class ComparisonTest(unittest.TestCase):
    def test_inventory(self):
        with redirect_stdout(StringIO()):
            app.validate()
        self.assertEqual(Counter(x["audit"] for x in app.rows("baseline_runs.csv")), {
            "matched_test_genes_and_labels": 252, "seed_metrics_only_no_prediction_file": 384})
        files = app.rows("comparison_files.csv")
        self.assertEqual(Counter(t["change"] for t in files),
                         {"exact": 17, "path_only": 2, "replay_adapter": 1})
        self.assertEqual({t["path"] for t in files},
                         {f.relative_to(app.AUX).as_posix() for f in app.AUX.rglob("*")
                          if f.is_file() and "__pycache__" not in f.parts})

    def test_original_baseline_options(self):
        presets = app.read_json("baselines.json")
        for key, job in presets.items():
            task, method = key.split("/")
            args = job["args"]
            self.assertEqual(args[args.index("--seeds") + 1:],
                             [str(x) for x in app.SEEDS])
            if method == "enformer":
                self.assertIn(task.split("_")[0], ("human", "mouse"))
            if task.split("_")[0] in ("sol", "ara", "zea", "sor"):
                a = task.endswith("_a")
                self.assertEqual(job["env"]["PLANT_EXPRESSION_SOURCE"],
                                 "original" if a else "external")
                if method == "svm":
                    self.assertIn("--use_rbf_svm" if a else "--use_linear_svm", args)
                if method in ("deepcre", "deepcba", "plantcre_basenji2"):
                    self.assertIn("--no_augment", args)
        self.assertIn("string_ppi", presets["crayfish_b/deepcba"]["script"])

    def test_paired_controls(self):
        index = app.rows("comparison_index.csv")
        net = {(x["task"], x["backbone"], x["condition"]): x["series"]
               for x in index if x["scope"] == "network"}
        self.assertEqual(len(net), 770)
        self.assertEqual(Counter(k[0] for k in net),
                         {k: 25 if k.startswith("crayfish") else 30 for k in app.TASKS})
        for task, backbone, condition in net:
            if task.startswith("crayfish"):
                self.assertNotIn((task, backbone, "tf_only"), net)
                self.assertEqual(net[task, backbone, "real_graph"], net[task, backbone, "ppi_only"])
        paper = next(x for x in index if x["scope"] == "fig3" and x["task"] == "zea_leaf_b"
                     and x["backbone"] == "PlantCAD2" and x["condition"] == "real_graph")
        self.assertIn("ppi_only", paper["series"])
        self.assertNotEqual(paper["series"], net["zea_leaf_b", "PlantCAD2", "real_graph"])

    def test_archived_settings(self):
        runs = {(x["series"], int(x["seed"])): json.loads(x["settings"])
                for x in app.rows("comparison_runs.csv")}
        self.assertEqual(len(runs), 4059)
        commands = app.read_json("comparison_commands.json")
        for row in app.rows("comparison_index.csv"):
            task = row["task"]
            spec = app.TASKS[task]
            args = commands[row["launch"]]["args"]
            source = "original" if task.endswith("_a") else "external"
            for seed in app.SEEDS:
                data = runs[row["series"], seed]
                self.assertEqual(data["seed"], seed)
                self.assertEqual(data.get("species", spec["species"]), spec["species"])
                self.assertEqual(data.get("tissue", spec["tissue"]), spec["tissue"])
                self.assertEqual(data.get("plant_expression_source", source), source)
                for switch, field in [("--model", "model"), ("--models", "model"),
                                      ("--modes", "mode"), ("--backbone", "model"),
                                      ("--feature_normalization", "feature_normalization"),
                                      ("--epochs", "epochs"), ("--tissues", "tissue"),
                                      ("--plant_expression_source", "plant_expression_source")]:
                    if switch in args and field in data:
                        self.assertEqual(args[args.index(switch) + 1], str(data[field]))

    def test_batch_inputs(self):
        pending = json.loads((app.AUX / app.CONTROL / "pending.json").read_text())
        self.assertEqual(len(pending), 549)
        cache = app.read_json("control_cache_sha256.json")
        self.assertEqual(set(cache), {t["model"] + "/" + t["species"] for t in pending})
        self.assertEqual(len(cache), 24)
        self.assertTrue(all("config.json" in value for value in cache.values()))
        self.assertEqual(len(app.rows("restored_inputs.csv")), 3)
        self.assertEqual(len(app.rows("baseline_inputs.csv")), 21)
        for item in app.rows("input_check.csv"):
            self.assertEqual(len(bytes.fromhex(item["test_gene_sha256"])), 32)

    def test_crayfish_b_caduceus_compact_grid(self):
        index = [row for row in app.rows("comparison_index.csv")
                 if row["scope"] == "architecture" and row["task"] == "crayfish_b"
                 and row["backbone"] == "Caduceus-Ph"]
        compact = {"gatv2_qv", "gatv22_qv", "gcn_qv", "gcn2_qv",
                   "sage_qv", "sage2_qv", "gcn2_concat", "gcn2_add"}
        self.assertTrue(compact.issubset({row["architecture"] for row in index}))
        commands = app.read_json("comparison_commands.json")
        for row in index:
            if row["architecture"] in compact - {"gatv2_qv"}:
                args = commands[row["launch"]]["args"]
                self.assertIn("--architectures", args)
                self.assertNotIn("--paper-supplement", args)

    def test_s8_completion_runs_match_original_grid(self):
        root = Path("operations/S8_crayfish_grid_20261224")
        manifest = json.loads((app.AUX / root / "grid.json").read_text())
        expected = set(map(tuple, manifest["need"]))
        commands = app.read_json("comparison_commands.json")
        seen = set()
        for row in app.rows("comparison_index.csv"):
            job = commands[row["launch"]]
            if job["script"] != (root / "run_grid.py").as_posix():
                continue
            args = job["args"]
            cohort = args[args.index("--cohort") + 1]
            model = args[args.index("--model") + 1]
            architecture = args[args.index("--architecture") + 1]
            self.assertEqual(row["task"], "crayfish_" + cohort)
            self.assertEqual(row["architecture"], architecture)
            seen.update((cohort, model, architecture, seed) for seed in app.SEEDS)
        self.assertEqual(len(seen), 387)
        self.assertEqual(seen, expected)

    def test_archived_extension_plan(self):
        sys.path.insert(0, str(app.SOURCE / "encoder_baselines/seqnetexpr_extension"))
        try:
            import experiment
            native = {(task.key, model, condition, head)
                      for model, task in experiment.pairs(
                          experiment.MODELS, experiment.TASKS.values(), False)
                      for condition, head in experiment.variants(task, False, False, True)}
        finally:
            sys.path.pop(0)
        indexed = {(row["task"], row["series"].split("/runs/")[1].split("/")[1],
                    row["condition"], row["architecture"])
                   for row in app.rows("comparison_index.csv") if row["scope"] == "extensions"}
        self.assertEqual(indexed, native)
        self.assertEqual(len(native), 316)

    def test_stage_and_preview(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as out:
            root = Path(tmp) / "working tree"
            app.stage(root)
            with self.assertRaisesRegex(ValueError, "Missing or different"):
                app.verify_inputs(root)
            with self.assertRaises(ValueError):
                app.stage(root)
            app.preview(app.read_json("baselines.json")["zea_leaf_b/svm"], root, True)
            self.assertIn("PLANT_EXPRESSION_SOURCE=external", out.getvalue())
            self.assertIn("all/new_plant", out.getvalue())
            self.assertFalse((root / "all/new_plant/baseline_outputs").exists())
            (root / app.CONTROL / "pending.json").write_text("[]")
            with self.assertRaises(ValueError):
                app.check_files(root)
