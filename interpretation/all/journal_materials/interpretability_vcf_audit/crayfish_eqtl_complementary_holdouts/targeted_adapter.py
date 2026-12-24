"""Reload a supplementary checkpoint with its frozen chromosome split."""

from pathlib import Path
from unittest.mock import patch

import torch

import train_backbone_comparison
from model_adapter import UnifiedModelAdapter as OriginalAdapter
from targeted_split import apply_split


class UnifiedModelAdapter(OriginalAdapter):
    def load(self):
        if self.species != "crayfish":
            raise ValueError("Supplementary folds apply only to crayfish A")
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        run_root = self.run_dir.parents[3]
        split_hash = checkpoint["split_manifest_sha256"]
        expected_fold = f"fold_{int(checkpoint['interpretation_fold']):02d}"
        if run_root.name != expected_fold:
            raise ValueError("Supplementary checkpoint fold differs from its directory")

        original_build_task = train_backbone_comparison.build_task

        def build_with_frozen_split(species: str, seed: int, output_dir: Path):
            task = original_build_task(species, seed, output_dir)
            return apply_split(task, run_root, split_hash)

        with patch.object(train_backbone_comparison, "build_task", build_with_frozen_split):
            return super().load()
