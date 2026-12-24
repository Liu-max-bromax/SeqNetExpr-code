"""Load only checkpointed unified GCN2/QV runs for counterfactual inference."""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

from train_unified import ALL, add_empty_tf, gene_digest, graph_digest


class UnifiedModelAdapter:
    def __init__(self, species: str, seed: int, run_root: Path,
                 device: str = "cuda"):
        if species not in {"human", "crayfish", "zea"}:
            raise ValueError(f"Unsupported interpretation species: {species}")
        self.species, self.seed = species, seed
        self.tissue = "leaf" if species == "zea" else "expression"
        self.run_dir = Path(run_root) / species / self.tissue / "full_graph" / f"seed_{seed}"
        self.checkpoint_path = self.run_dir / "best.pt"
        self.prediction_path = self.run_dir / "test_predictions.csv"
        self.device_name = device

    def load(self):
        if not self.checkpoint_path.is_file() or not self.prediction_path.is_file():
            raise FileNotFoundError(f"Unified full-graph checkpoint/predictions missing: {self.run_dir}")
        import torch
        sys.path.insert(0, str(ALL / "encoder_baselines"))
        from train_backbone_comparison import build_task, load_windows, task_labels
        from run_plantcad2_graph_grid import PlantCAD2Variant

        if self.species == "zea":
            os.environ["PLANT_EXPRESSION_SOURCE"] = "external"
        self.device = torch.device(self.device_name)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("No visible CUDA device")
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        expected = (self.species, self.tissue, "full_graph", self.seed, "gcn2_qv")
        actual = tuple(checkpoint[key] for key in ("species", "tissue", "mode", "seed", "architecture"))
        if actual != expected:
            raise ValueError(f"Checkpoint identity mismatch: {actual} != {expected}")
        self.task = build_task(self.species, self.seed,
                               self.run_dir.parents[3] / "splits" / self.species / f"seed_{self.seed}")
        self.genes = list(self.task["genes"])
        if gene_digest(self.genes) != checkpoint["gene_sha256"]:
            raise ValueError("Graph node order differs from training checkpoint")
        cache = load_windows("reference", self.species, self.genes,
                             self.task["reference"], ALL / "encoder_baselines" / "features_masked_unk_v2")
        self.windows = {key: value.to(self.device) if isinstance(value, torch.Tensor) else value
                        for key, value in cache.items() if key != "source"}
        self.windows["n_genes"] = len(self.genes)
        self.feature_mean = checkpoint["feature_mean"].to(self.device)
        self.feature_std = checkpoint["feature_std"].to(self.device)
        self.windows["x"] = (self.windows["x"] - self.feature_mean) / self.feature_std
        graph_cpu = add_empty_tf(self.task["graph"])
        if graph_digest(graph_cpu) != checkpoint["graph_sha256"]:
            raise ValueError("Graph edges or weights differ from training checkpoint")
        self.graph = {name: (edge.to(self.device), weight.to(self.device))
                      for name, (edge, weight) in graph_cpu.items()}
        self.model = PlantCAD2Variant(checkpoint["input_dim"], "hgnt",
                                      checkpoint["dropout"], self.seed,
                                      "gcn2_qv").to(self.device).eval()
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.label_mean = float(checkpoint["label_mean"])
        self.label_std = float(checkpoint["label_std"])
        self.gene_index = {gene: i for i, gene in enumerate(self.genes)}
        labels, splits, _ = task_labels(self.species, self.tissue, self.seed, self.task)
        self.test_indices = set(splits["test"].tolist())
        self.labels = labels
        self._verify_predictions()
        return self

    def predict_all(self, graph=None, windows=None):
        import torch
        with torch.inference_mode(), torch.autocast(
                device_type=self.device.type, dtype=torch.float16,
                enabled=self.device.type == "cuda"):
            values = self.model(windows or self.windows, graph or self.graph).float()
            return (values * self.label_std + self.label_mean).cpu()

    def _verify_predictions(self, tolerance: float = 0.002):
        with self.prediction_path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.saved_test_rows = rows
        expected_ids = {self.genes[index] for index in self.test_indices}
        observed_ids = {row["gene_id"] for row in rows}
        if expected_ids != observed_ids or len(rows) != len(expected_ids):
            raise ValueError("Checkpoint test prediction IDs differ from task test split")
        predictions = self.predict_all()
        accepted, excluded = [], []
        max_difference = 0.0
        for row in rows:
            index = self.gene_index[row["gene_id"]]
            difference = abs(float(predictions[index]) - float(row["prediction"]))
            max_difference = max(max_difference, difference)
            if difference > tolerance:
                excluded.append({"gene_id": row["gene_id"],
                                 "saved_prediction": float(row["prediction"]),
                                 "reloaded_prediction": float(predictions[index]),
                                 "absolute_difference": difference})
            else:
                accepted.append(row)
        self.test_rows = accepted
        self.reproduction_exclusions = excluded
        self.baseline = predictions
        self.max_reproduction_abs_difference = max_difference
        if len(excluded) > max(1, int(len(rows) * 0.01)) or any(
                row["absolute_difference"] > 0.01 for row in excluded):
            raise ValueError(f"Prediction reproduction failed for {len(excluded)} genes; "
                             f"maximum difference={max(row['absolute_difference'] for row in excluded):.6f}")

    def neighbors(self, target_index: int, relation: str) -> list[int]:
        edge = self.graph[relation][0]
        return sorted(set(edge[0, edge[1] == target_index].cpu().tolist()) - {target_index})

    def in_degrees(self, relation: str):
        import torch
        edge = self.graph[relation][0]
        edge = edge[:, edge[0] != edge[1]]
        return torch.bincount(edge[1], minlength=len(self.genes)).cpu()

    def predict_without_edge(self, target_index: int, neighbor_index: int,
                             relation: str) -> float:
        if relation not in {"ppi", "tf"}:
            raise ValueError(relation)
        edge, weight = self.graph[relation]
        keep = ~((edge[0] == neighbor_index) & (edge[1] == target_index))
        if relation == "ppi":
            keep &= ~((edge[0] == target_index) & (edge[1] == neighbor_index))
        if bool(keep.all()):
            raise ValueError("The requested direct edge does not exist")
        edited = dict(self.graph)
        edited[relation] = (edge[:, keep], weight[keep])
        return float(self.predict_all(graph=edited)[target_index])

    def predict_with_embedding(self, target_index: int, embedding):
        """Counterfactual after an externally re-encoded raw NT/AgroNT vector."""
        import torch
        x = torch.as_tensor(embedding, device=self.device, dtype=self.windows["x"].dtype)
        if x.shape != self.feature_mean.shape or not torch.isfinite(x).all():
            raise ValueError("Invalid frozen encoder output dimension or values")
        windows = dict(self.windows)
        features = self.windows["x"].clone()
        features[target_index] = (x - self.feature_mean) / self.feature_std
        windows["x"] = features
        return float(self.predict_all(windows=windows)[target_index])
