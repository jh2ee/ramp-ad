#!/usr/bin/env bash
set -euo pipefail

# Restrict this experiment to physical GPU 3. Inside the process it is cuda:0.
export CUDA_VISIBLE_DEVICES=3
export MPLCONFIGDIR=/tmp/3mt_lora_matplotlib

split_root="/path/to/data_split/crossval"
result_root="result/3mt_multi/mode_atLeast1_lora_hook"
python_bin="python"

for fold in 1 2 3 4 5; do
  fold_dir="${result_root}/fold${fold}"
  mkdir -p "${fold_dir}"

  "${python_bin}" train_multi.py \
    --csv "${split_root}/fold${fold}_train.csv" \
    --val-csv "${split_root}/fold${fold}_test.csv" \
    --test-csv "${split_root}/fold${fold}_test.csv" \
    --snp-pt-path /path/to/10gene.pt \
    --t1-ckpt /path/to/t1_pretrained.pth \
    --pet-ckpt /path/to/pet_pretrained.pth \
    --snp-dnabert-dir /path/to/dnabert/checkpoint-230000 \
    --snp-dnabert-config /path/to/bert-config-4/config.json \
    --snp-lstm-ckpt /path/to/lstm_checkpoint.pt \
    --encoder-lora \
    --lora-r 32 \
    --lora-alpha 64 \
    --lora-dropout 0.1 \
    --lora-target hook \
    --hook-layer 12 \
    --dim 512 \
    --nhead 8 \
    --dropout 0.1 \
    --p-mdrop 0.5 \
    --mdrop-mode at_least_one \
    --min-present 1 \
    --epochs 100 \
    --batch-size 2 \
    --lr 1e-5 \
    --weight-decay 1e-5 \
    --aux-weight 1.0 \
    --grad-clip 1.0 \
    --gpu 0 \
    --save-dir "${fold_dir}" \
    --num-workers 4 \
    --seed 42 \
    --ckpt-every 10 \
    2>&1 | tee "${fold_dir}/console.log"
done
