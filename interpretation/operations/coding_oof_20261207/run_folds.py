"""Extend the archived chromosome splits without modifying the archived checkpoints."""
import argparse
import csv
import fcntl
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

JOB = Path(__file__).resolve().parent
ROOT = JOB.parents[1]
ALL = ROOT / "all"
MODELS = JOB / "models"
ARCHIVE = ALL / "unified_interpretability/results_unified"
TISSUE = {"human": "expression", "zea": "leaf"}
OLD = (456, 42, 1024)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def model_path(root, sp, seed):
    return root / sp / TISSUE[sp] / "full_graph" / f"seed_{seed}"

