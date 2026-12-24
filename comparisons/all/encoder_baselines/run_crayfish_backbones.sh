#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
export OMP_NUM_THREADS=4

if ! nvidia-smi -L | rg -q '^GPU '; then
  printf 'A CUDA GPU is required for frozen encoder extraction.\n' >&2
  exit 1
fi

for model in dnabert2 gena hyenadna plantcad2; do
  printf '\n=== Crayfish backbone: %s ===\n' "$model"
  encoder_python=python3
  extraction_batch=8
  if [[ "$model" == plantcad2 ]]; then
    encoder_python=.venv-plantcad/bin/python
    extraction_batch=32
  fi
  "$encoder_python" -u extract_window_embeddings.py \
    --model "$model" --species crayfish --device cuda \
    --batch_size "$extraction_batch" --chunk_size 64
  python3 audit_feature_caches.py --model "$model" --species crayfish
  python3 -u train_backbone_comparison.py \
    --model "$model" --species crayfish --device cuda \
    --modes sequence_only hgnt --seeds 42 456 1024 --epochs 300 \
    --output_dir Results_Backbone_Comparison_Crayfish_STRING_PPI
done
