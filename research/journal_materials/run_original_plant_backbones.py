"""Complete frozen-backbone comparisons on original DeepCRE plant labels."""

import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent / "encoder_baselines/train_backbone_comparison.py"
OUTPUT = HERE / "plant_original_backbone_results"


def main():
    for model in ("reference", "dnabert2", "gena", "hyenadna", "plantcad2"):
        command = [
            sys.executable, str(TRAIN), "--model", model,
            "--species", "zea", "sol", "ara", "sor",
            "--tissues", "leaf", "root",
            "--modes", "sequence_only", "hgnt",
            "--seeds", "42", "456", "1024",
            "--plant_expression_source", "original",
            "--output_dir", str(OUTPUT),
        ]
        print(f"Training original-label backbone: {model}", flush=True)
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
