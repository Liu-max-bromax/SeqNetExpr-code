"""Validate the historical argument parsers without extracting features or fitting."""
import argparse
import json
from collections import defaultdict
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from unittest.mock import patch

from seqnetexpr.reproduce import (
    CONFIG, SOURCE, TASKS, RUNS, WEIGHTS, check_sources, features, train_plan
)


def commands():
    calls = defaultdict(set)
    for task, seed in RUNS:
        script, args, _ = train_plan(task, seed)
        calls[script].add(tuple(args))
    for task in TASKS:
        for enc in WEIGHTS:
            try:
                steps = features(task, enc)
            except ValueError as exc:
                if "Unsupported paper pairing" in str(exc):
                    continue
                raise
            for script, args, _ in steps:
                calls[script].add(tuple(args))
    for job in json.loads((CONFIG / "baselines.json").read_text()).values():
        calls[job["script"]].add(tuple(job["args"]))
    for job in json.loads((CONFIG / "comparison_commands.json").read_text()).values():
        if job["script"].startswith("all/"):
            calls[job["script"][4:]].add(tuple(job["args"]))
    from seqnetexpr.prepare import jobs, SPECIES
    for species in SPECIES:
        for script, args, _ in jobs(species):
            if not script.endswith("_onehot.py"):  # both builders are argument-free
                calls[script].add(tuple(args))
        if species in ("ara", "sol", "sor", "zea"):
            calls["encoder_baselines/prepare_plant_sequences.py"].add(("--species", species))
    return calls


class Checked(BaseException):
    pass


def validate(script, cases):
    target = SOURCE / script
    original = argparse.ArgumentParser.parse_args

    def validate_parser(parser, *args, **kwargs):
        for argv in sorted(cases):
            original(parser, list(argv))
        raise Checked

    with tempfile.TemporaryDirectory() as folder:
        old = Path.cwd()
        sys.path.insert(0, str(target.parent))
        try:
            os.chdir(folder)
            if script == "human_mouse/go_to_embedding.py":
                assert cases == {()}
                runpy.run_path(str(target), run_name="_mouse_import_only")
                return
            with patch.object(argparse.ArgumentParser, "parse_args", validate_parser):
                runpy.run_path(str(target), run_name="__main__")
            raise RuntimeError(f"Parser not reached in {script}")
        except Checked:
            pass
        finally:
            os.chdir(old)
            sys.path.pop(0)


if __name__ == "__main__":
    calls = commands()
    if len(sys.argv) > 1:
        validate(sys.argv[1], calls[sys.argv[1]])
    else:
        check_sources(SOURCE)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="1")
        failed = []
        for filename in sorted(calls):
            p = subprocess.run([sys.executable, "-B", "-m", "paper.check_entrypoints", filename],
                               env=env)
            print("FAIL" if p.returncode else "OK", filename, len(calls[filename]), flush=True)
            if p.returncode:
                failed.append(filename)
        if failed:
            raise SystemExit(failed)
