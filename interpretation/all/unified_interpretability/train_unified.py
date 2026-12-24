"""Checkpointed GCN2/QV training for the three interpretation tasks."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
ALL = HERE.parent
sys.path.insert(0, str(ALL / "encoder_baselines"))


def gene_digest(genes):
    return hashlib.sha256("\n".join(map(str, genes)).encode()).hexdigest()


def graph_digest(graph):
    digest = hashlib.sha256()
    for name in sorted(graph):
        edge, weight = graph[name]
        digest.update(name.encode())
        digest.update(edge.detach().cpu().contiguous().numpy().tobytes())
        digest.update(weight.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def add_empty_tf(graph):
    if "tf" not in graph:
        import torch
        edge, weight = graph["ppi"]
        graph = {**graph, "tf": (torch.empty((2, 0), dtype=torch.long,
                                              device=edge.device), weight.new_empty((0,)))}
    return graph

