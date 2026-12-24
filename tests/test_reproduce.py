"""Registry and source checks. No network or model weights required."""
from collections import Counter
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from seqnetexpr import assets, reproduce as app


class ReplayTest(unittest.TestCase):
    def test_preflight_never_launches_a_fit(self):
        with tempfile.TemporaryDirectory() as work:
            args = ["train", "--root", work, "--task", "rice_leaf_a", "--seed", "42",
                    "--check-only"]
            with patch.object(app, "check_sources") as scripts, patch.object(app, "before_fit") as audit, \
                    patch.object(app, "launch") as dispatch, redirect_stdout(StringIO()):
                app.main(args)
                scripts.assert_called_once_with(Path(work).resolve())
                audit.assert_called_once_with(Path(work).resolve(), "rice_leaf_a", 42)
                audit.side_effect = ValueError("test mismatch")
                with self.assertRaisesRegex(ValueError, "test mismatch"):
                    app.main(args)
                dispatch.assert_not_called()

    def test_check_and_run_are_mutually_exclusive(self):
        from contextlib import redirect_stderr
        with patch.object(app, "launch") as dispatch, redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            app.main(["train", "--root", "../work", "--task", "rice_leaf_a", "--seed", "42",
                      "--check-only", "--run"])
        dispatch.assert_not_called()

    def test_registry(self):
        tasks = {x['task_id']: x for x in app.rows('tasks.csv')}
        splits = {(x['task'], int(x['seed'])): x for x in app.rows('splits.csv')}
        inputs = {(x['task'], int(x['seed'])): x for x in app.rows('input_check.csv')}
        self.assertEqual(len(tasks), 26)
        self.assertEqual(len(app.rows('reference_runs.csv')), 78)
        keys = {(t, seed) for t in tasks for seed in app.SEEDS}
        for reg in (app.RUNS, splits, inputs):
            self.assertEqual(set(reg), keys)
        self.assertEqual(set(app.TASKS), set(tasks))
        self.assertEqual(len({v['result_file'] for v in app.RUNS.values()}), 78)
        self.assertEqual(Counter(i['head'] for i in app.TASKS.values()),
                         {'gatv2_qv': 12, 'gatv22_qv': 4, 'gcn_qv': 2, 'gcn2_qv': 8})
        for key, row in app.RUNS.items():
            task, seed = key
            spec = app.TASKS[task]
            script, args, _ = app.train_plan(task, seed)
            self.assertTrue((app.SOURCE / script).is_file())
            self.assertEqual(args[args.index('--seeds') + 1], str(seed))
            self.assertEqual(row['test_n'], splits[key]['test_n'])
            self.assertEqual(str(spec['outputs']), tasks[task]['outputs'])
            self.assertEqual(spec['encoder'], tasks[task]['default_encoder'].lower())
            self.assertEqual(len(row['source_sha256']), 64)
            self.assertEqual(inputs[key]['feature_width'], '2560' if spec['encoder'] == 'nt' else '1500')
            self.assertEqual(len(inputs[key]['test_gene_sha256']), 64)
            self.assertIn(f"seed_{seed}/result.json", row['result_file'])
            self.assertFalse(Path(row['result_file']).is_absolute())
            self.assertNotIn('..', Path(row['result_file']).parts)

    def test_cohorts(self):
        for sp in ['zea', 'sol', 'ara', 'sor']:
            for tissue in ['leaf', 'root']:
                a = app.train_plan(f'{sp}_{tissue}_a', 42)
                b = app.train_plan(f'{sp}_{tissue}_b', 42)
                self.assertIn('original', a[1])
                self.assertNotEqual(a[0], b[0])
                self.assertIn(app.TASKS[f'{sp}_{tissue}_b']['head'], b[1])
        self.assertFalse(app.train_plan('crayfish_a', 42)[2])
        self.assertIn('CRAYFISH_LABELS_FILE', app.train_plan('crayfish_b', 42)[2])
        self.assertIn('--labels-file', app.train_plan('zebrafish_b', 42)[1])
        self.assertNotIn('--labels-file', app.train_plan('zebrafish_a', 42)[1])

    def test_extract(self):
        self.assertEqual(set(app.WEIGHTS), set(app.ENCODERS))
        self.assertEqual(len(app.WEIGHTS), 8)
        for key in app.TASKS:
            for script, args, cwd in app.features(key):
                self.assertTrue((app.SOURCE / script).is_file())
                self.assertTrue((app.SOURCE / cwd).is_dir())
        self.assertEqual([Path(c[0]).name for c in app.features('crayfish_a')],
                         ['embed_refseq_nt_backbone.py', 'embed_refseq_nt.py'])
        with self.assertRaises(ValueError):
            app.features('rice_leaf_a', 'nt')

    def test_full_extraction_settings(self):
        for task in ("human_a", "human_b"):
            self.assertEqual(app.features(task)[0][1], ["--batch_size", "16", "--chunk_size", "256"])
        for task in ("rice_leaf_a", "rice_root_a"):
            self.assertEqual(app.features(task)[0][1], ["--batch-size", "64"])

    def test_reference_feature_manifest(self):
        expected = {f for spec in app.TASKS.values() for f in assets.feature_paths(spec["species"])}
        expected.remove(assets.feature_paths("mouse")[1])
        self.assertEqual(set(assets.FEATURE_ORDER), expected)
        self.assertEqual(len(expected), 11)
        for row in assets.FEATURE_ORDER.values():
            self.assertRegex(row["tensor_sha256"], "^[0-9a-f]{64}$")
            self.assertRegex(row["gene_ids_sha256"], "^[0-9a-f]{64}$")
        self.assertEqual(assets.FEATURE_ORDER[assets.feature_paths("human")[1]]["rows"], "870")

    def test_order_binds_ids_to_rows(self):
        import hashlib
        entry = {"gene_ids_sha256": hashlib.sha256(b"a\nb\n").hexdigest(), "rows": "2"}
        with patch.dict(assets.FEATURE_ORDER, {"example": entry}):
            assets.verify_order(["a", "b"], "example")
            for ids in (["b", "a"], ["a"], ["a", "c"]):
                with self.assertRaisesRegex(ValueError, "gene order"):
                    assets.verify_order(ids, "example")

    def test_staging_and_dry_run(self):
        with tempfile.TemporaryDirectory() as d, redirect_stdout(StringIO()):
            dest = Path(d) / 'run'
            app.initialise(dest)
            with self.assertRaises(ValueError):
                app.initialise(dest)
            with patch.object(app.subprocess, 'run') as call:
                for task, seed in app.RUNS:
                    opts = ['--root', str(dest), '--task', task]
                    app.main(['train', *opts, '--seed', str(seed)])
                    app.main(['extract', *opts])
                call.assert_not_called()
            out = dest / app.RUNS['human_a', 42]['result_file']
            out.parent.mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                app.main(['train', '--task', 'human_a', '--seed', '42', '--root', str(dest), '--run'])
            (dest / app.TASKS['human_a']['script']).write_text('changed')
            with self.assertRaises(ValueError):
                app.check_sources(dest)

    def test_comparison(self):
        for key, row in app.RUNS.items():
            record = dict(row)
            record["configuration"] = dict(learning_rate=1e-4, weight_decay=1e-3,
                                           dropout=0.3, patience=15, epochs=300)
            record['metrics'] = {k: row[k] for k in ['pearson', 'spearman', 'r2']}
            record['metrics']['n'] = row['test_n']
            self.assertEqual(set(app.score(record, row).values()), {0.0})
            record['metrics']['n'] = 0
            with self.assertRaises(ValueError):
                app.score(record, row)

    def test_flows_and_original_files(self):
        manifest = {s['script'] for s in app.rows('source_files.csv')}
        app.check_sources(app.SOURCE)
        self.assertEqual(manifest, {p.relative_to(app.SOURCE).as_posix()
                                    for p in app.SOURCE.rglob('*.py')})
        for path in manifest:
            compile((app.SOURCE / path).read_bytes(), path, 'exec')
