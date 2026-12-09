#!/bin/bash
# IMDL 5-fold cross-validation on ADNC dataset

DATA_DIR="/path/to/data_split/crossval"
GPU=3

for FOLD in 1 2 3 4 5; do
    TRAIN_CSV="${DATA_DIR}/fold${FOLD}_train.csv"
    TEST_CSV="${DATA_DIR}/fold${FOLD}_test.csv"
    OUT_DIR="result/adnc_imdl_5fold/fold${FOLD}"

    echo "===== Fold ${FOLD} ====="
    echo "TRAIN_CSV=${TRAIN_CSV}"
    echo "TEST_CSV=${TEST_CSV}"
    echo "OUT_DIR=${OUT_DIR}"

    CUDA_VISIBLE_DEVICES=${GPU} python train.py \
        --train-csv "${TRAIN_CSV}" \
        --val-csv "${TEST_CSV}" \
        --test-csv "${TEST_CSV}" \
        --epochs 80 \
        --lr 1e-4 \
        --n-complete 4 \
        --n-incomplete 2 \
        --lambda-kl 0.01 \
        --tau 0.07 \
        --alpha 1.0 \
        --beta 1.0 \
        --gamma 1.0 \
        --topk 7 \
        --patience 80 \
        --num-workers 4 \
        --seed 42 \
        --gpu 0 \
        --out-dir "${OUT_DIR}"
done
