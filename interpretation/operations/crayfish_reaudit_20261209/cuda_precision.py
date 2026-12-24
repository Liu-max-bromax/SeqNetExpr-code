"""Run the archived expression head at CPU-equivalent precision and check a saved CPU map."""
import json

import numpy as np
import torch

from review import status


class FullPrecisionGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, windows, graph):
        with torch.autocast("cuda", enabled=False):
            return self.model(windows, graph)


def compare_cpu_map(adapter, encoder, sequences, directory, calculate):
    for path in sorted(directory.glob("*.json")):
        record = json.loads(path.read_text())
        if record["device"] == "cpu" and record["status"] == "scored":
            break
    else:
        raise RuntimeError(f"No scored CPU reference map in {directory}")
    gene = record["gene"]
    with np.load(path.with_suffix(".npz")) as data:
        cpu = data["first_order_delta"]
    gpu, info = calculate(adapter, encoder, gene, sequences[gene])
    if gpu is None or not np.array_equal(np.isfinite(cpu), np.isfinite(gpu)):
        raise RuntimeError(f"CUDA/CPU mask or reproduction mismatch for {gene}: {info}")
    valid = np.isfinite(cpu)
    a, b = (array[valid].astype(np.float64) for array in (cpu, gpu))
    relative_error = np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-12)
    cpu_prediction = record["model_reference"] + record["drift"]
    gpu_prediction = float(adapter.baseline[adapter.gene_index[gene]]) + info["drift"]
    difference = abs(cpu_prediction - gpu_prediction)
    passed = bool(relative_error < .03 and difference < .002)
    report = dict(gene=gene, finite_entries=int(valid.sum()), relative_l2=float(relative_error),
                  cpu_prediction=cpu_prediction, gpu_prediction=gpu_prediction,
                  prediction_difference=difference, passed=passed)
    status("cuda_cpu_parity" if passed else "cuda_cpu_parity_failed", **report)
    if not passed:
        raise RuntimeError(f"CUDA/CPU agreement check failed: {report}")
