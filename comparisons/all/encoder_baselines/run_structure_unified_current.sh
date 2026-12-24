#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
export OMP_NUM_THREADS=4

python3 -u train_backbone_comparison.py \
  --model reference \
  --species human mouse zea sol ara sor \
  --modes unified_graph \
  --seeds 42 456 1024 \
  --epochs 300 \
  --output_dir Results_Structure_Unified_Current
