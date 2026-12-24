#!/usr/bin/env bash
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
all="$(dirname "$here")"
base="$all/encoder_baselines"
rice="$all/new_rice"
export OMP_NUM_THREADS=4

cd "$base"
for model in reference dnabert2 gena plantcad2; do
  python3 train_backbone_comparison.py \
    --model "$model" --species zea sol ara sor --tissues leaf root \
    --modes randomized_graph --seeds 42 456 1024 \
    --plant_expression_source external \
    --output_dir "$base/Results_Backbone_Comparison_Zscore_FixedInit"
done

for assignment in 'sol gcn2_qv' 'ara gcn_qv' 'sor gatv22_qv'; do
  read -r species variant <<< "$assignment"
  python3 run_agront_plant_graph_grid.py \
    --species "$species" --variants "$variant" --tissues leaf root \
    --graph-modes graph_no_edges randomized_graph ppi_only tf_only \
    --seeds 42 456 1024
done

python3 run_plantcad2_extra_operators.py \
  --species zea sol --operators appnp5 --tissues leaf root \
  --graph-mode randomized_graph --seeds 42 456 1024

python3 run_plantcad2_relation_grid.py \
  --species sor --graph-mode randomized_graph --seeds 42 456 1024

python3 run_plantcad2_graph_grid.py \
  --species ara --variants gcn_qv --tissues leaf root \
  --graph-modes graph_no_edges randomized_graph --seeds 42 456 1024 \
  --output_dir "$base/Results_PlantCAD2_Graph_Grid_Full"

cd "$rice"
for model in reference dnabert2 gena; do
  python3 train_rice_plantcad2_graph.py \
    --backbone "$model" --variant gcn2_qv --graph-mode randomized \
    --tissues leaf root --seeds 42 456 1024 \
    --output-dir "$rice/Results_Rice_Universal_Graph"
done
python3 train_rice_plantcad2_graph.py \
  --backbone plantcad2 --variant gcn2_concat --graph-mode randomized \
  --tissues leaf root --seeds 42 456 1024 \
  --output-dir "$rice/Results_Rice_PlantCAD2_GCN2_QV"
for mode in ppi_only tf_only; do
  python3 train_rice_plantcad2_graph.py \
    --backbone reference --variant gcn2_qv --graph-mode "$mode" \
    --tissues leaf root --seeds 42 456 1024 \
    --output-dir "$rice/Results_Rice_Universal_Graph"
done

printf 'Main plant matched controls completed.\n'
