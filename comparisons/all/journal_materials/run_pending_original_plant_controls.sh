#!/usr/bin/env bash
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
base="$(dirname "$here")/encoder_baselines"
output="$here/plant_original_backbone_results"
export OMP_NUM_THREADS=4

cd "$base"
for model in reference dnabert2 gena plantcad2; do
  python3 train_backbone_comparison.py \
    --model "$model" --species zea sol ara sor --tissues leaf root \
    --modes randomized_graph --seeds 42 456 1024 \
    --plant_expression_source original --output_dir "$output"
done

python3 train_backbone_comparison.py \
  --model reference --species zea sol ara sor --tissues leaf root \
  --modes graph_no_edges ppi_only tf_only --seeds 42 456 1024 \
  --plant_expression_source original --output_dir "$output"

printf 'Original-label plant graph controls completed.\n'
