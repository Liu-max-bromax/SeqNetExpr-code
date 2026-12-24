#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

for tissue in leaf root; do
    printf '\n=== DeepCRE %s ===\n' "$tissue"
    python3 -u train_DeepCRE.py \
        --tissue "$tissue" --epochs 100 --batch_size 256 \
        --learning_rate 1e-4 --patience 15 --seeds 42 456 1024 \
        --no_augment --sequences_dir ./Results_CNN_SSR/precomputed_sequences \
        --output_dir ./Results_LabelMeanLog2/DeepCRE
done

for tissue in leaf root; do
    printf '\n=== PlantCRE/Basenji2 %s ===\n' "$tissue"
    python3 -u train_PlantCRE.py \
        --tissue "$tissue" --epochs 50 --batch_size 256 \
        --learning_rate 1e-3 --patience 3 --channels_num 720 \
        --seeds 42 456 1024 --no_augment \
        --sequences_dir ./Results_CNN_SSR/precomputed_sequences \
        --output_dir ./Results_LabelMeanLog2/PlantCRE
done

for tissue in leaf root; do
    printf '\n=== DeepCBA %s ===\n' "$tissue"
    python3 -u train_DeepCBA.py \
        --tissue "$tissue" --ppi_mode all --species all \
        --epochs 100 --batch_size 256 --learning_rate 1e-4 --patience 15 \
        --seeds 42 456 1024 --no_augment \
        --sequences_dir ./Results_DeepCBA/preprocessed \
        --output_dir ./Results_LabelMeanLog2/DeepCBA
done

printf '\n=== HGNT AgroNT two-graph GATv2 ===\n'
python3 -u train_HGNT_agro_gatv2_dropout10.py \
    --species zea sol ara sor --tissues leaf root \
    --seeds 42 456 1024 \
    --output_dir ./Results_LabelMeanLog2/HGNT_Agro_GATv2_Dropout10
