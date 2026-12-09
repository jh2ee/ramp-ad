#!/usr/bin/env bash
# 3MT: MCI(pMCI vs sMCI) 5-fold 학습 → 조합별 posthoc. adnc 설정과 동일, split만 MCI.
set -eo pipefail
export CUDA_VISIBLE_DEVICES=5
export MPLCONFIGDIR=/tmp/3mt_mci_mpl
cd "$(dirname "$0")"
source /path/to/conda.sh && conda activate adclip
PY=python

SPLIT=/path/to/data_split/crossval
RES=result/3mt_multi/mode_atLeast1_lora_hook_mci
T1=/path/to/t1_pretrained.pth
PET=/path/to/pet_pretrained.pth
DNABERT=/path/to/dnabert/checkpoint-230000
DNACFG=/path/to/bert-config-4/config.json
LSTM=/path/to/lstm_checkpoint.pt

echo "######## 1) 3MT MCI 5-fold 학습 ########"
for fold in 1 2 3 4 5; do
  FD="${RES}/fold${fold}"; mkdir -p "$FD"
  echo "---- fold${fold} ----"
  $PY train_multi.py \
    --csv "${SPLIT}/fold${fold}_train.csv" --val-csv "${SPLIT}/fold${fold}_test.csv" --test-csv "${SPLIT}/fold${fold}_test.csv" \
    --snp-pt-path /path/to/10gene.pt \
    --t1-ckpt $T1 --pet-ckpt $PET --snp-dnabert-dir $DNABERT --snp-dnabert-config $DNACFG --snp-lstm-ckpt $LSTM \
    --encoder-lora --lora-r 32 --lora-alpha 64 --lora-dropout 0.1 --lora-target hook --hook-layer 12 \
    --dim 512 --nhead 8 --dropout 0.1 --p-mdrop 0.5 --mdrop-mode at_least_one --min-present 1 \
    --epochs 100 --batch-size 2 --lr 1e-5 --weight-decay 1e-5 --aux-weight 1.0 --grad-clip 1.0 \
    --gpu 0 --save-dir "$FD" --num-workers 4 --seed 42 --ckpt-every 10 \
    2>&1 | tee "${FD}/console.log"
done

echo "######## 2) 조합별 posthoc (auc-ckpt, bacc-max) ########"
run_ph () {  # $1=outname  $2.. = active modalities (없으면 full)
  local name=$1; shift
  local args=""
  [ $# -gt 0 ] && args="--active-modalities $*"
  $PY analyze_threshold.py --crossval-dir "$RES" --ckpt-metric auc \
    --out-dir "result/posthoc/mci_${name}" $args --gpu 0 2>&1 | tail -3
}
run_ph full
run_ph T1 T1
run_ph PET PET
run_ph SNP SNP
run_ph T1_PET T1 PET
run_ph T1_SNP T1 SNP
run_ph PET_SNP PET SNP
echo "######## 3MT MCI DONE ########"
