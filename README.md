# ADCLIP: Multimodal Alzheimer's Disease Classification

T1 MRI, PET, SNP(유전체) 3가지 모달리티를 결합하여 Alzheimer's Disease(AD) vs Cognitively Normal(CN) 이진분류를 수행하는 프레임워크.

**핵심 아이디어**: Multi-layer Contrastive Learning + Latent Masked Autoencoder(MAE)로 모달리티 간 표현을 정렬하고, missing modality에도 강건한 분류를 달성한다.

---

## Pipeline

```
Stage 2 (Pretraining)                    Stage 3 (Finetuning)
┌─────────────────────────┐              ┌──────────────────────┐
│ T1 ─┐                   │              │ Stage2 checkpoint    │
│ PET ─┼→ Contrastive     │   ckpt       │    ↓                 │
│ SNP ─┘  + MAE Recon     │ ──────────→  │ Classifier head      │
│      (+ Classification) │              │ (freeze/unfreeze)    │
└─────────────────────────┘              └──────────────────────┘
```

- **Stage 2 Unsupervised**: Contrastive + MAE reconstruction만
- **Stage 2 Supervised**: 위 + Classification branch (joint training)
- **Stage 3**: Stage2 backbone 위에 classifier만 (또는 일부) finetuning

---

## Setup

```bash
conda env create -f environment.yaml
conda activate adclip
pip install -e .
```

주요 의존성: `pytorch=2.3.1`, `monai>=1.3.0`, `transformers>=4.41.0`, `open-clip-torch>=2.24.0`

---

## Stage 2: Multimodal Pretraining

### Unsupervised (CL + MAE)

```bash
cd adclip_project

CUDA_VISIBLE_DEVICES=0 python scripts/train_stage2_multimodal.py \
  --csv /path/to/train.csv \
  --snp-pt-path /path/to/10gene.pt \
  --snp-lstm-ckpt /path/to/lstm_checkpoint.pt \
  --snp-dnabert-dir /path/to/dnabert/checkpoint-230000 \
  --snp-dnabert-config /path/to/bert-config-4/config.json \
  --t1-encoder biomedclip2d \
  --t1-ckpt /path/to/t1_pretrained.pth \
  --t1-img-size 128 128 128 \
  --t1-patch-size 16 16 16 \
  --pet-encoder biomedclip2d \
  --pet-ckpt /path/to/pet_pretrained.pth \
  --pet-img-size 128 128 128 \
  --freeze-encoder snp \
  --hook-layers 6 9 12 \
  --contrastive-weights 0.3 0.5 1.0 \
  --recon-branch patch \
  --recon-weight 5.0 \
  --mask-start 0.50 --mask-mid 0.75 --mask-end 0.90 \
  --warmup-epochs 100 \
  --synth-missing-prob 0.3 \
  --lora-r 32 --lora-alpha 64 \
  --epochs 1000 --lr 3e-5 --batch-size 4 \
  --amp --grad-ckp \
  --out-dir result/stage2/experiment_name
```

### Supervised (CL + MAE + Classification)

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_stage2_multimodal_supervised.py \
  --csv /path/to/train.csv \
  --val-csv /path/to/val.csv \
  --snp-pt-path /path/to/10gene.pt \
  --snp-lstm-ckpt /path/to/lstm_checkpoint.pt \
  --snp-dnabert-dir /path/to/dnabert/checkpoint-230000 \
  --snp-dnabert-config /path/to/bert-config-4/config.json \
  --t1-encoder biomedclip2d \
  --t1-ckpt /path/to/t1_pretrained.pth \
  --t1-img-size 128 128 128 \
  --t1-patch-size 16 16 16 \
  --pet-encoder biomedclip2d \
  --pet-ckpt /path/to/pet_pretrained.pth \
  --pet-img-size 128 128 128 \
  --freeze-encoder snp \
  --hook-layers 6 9 12 \
  --contrastive-weights 0.3 0.5 1.0 \
  --recon-branch patch \
  --recon-weight 5.0 \
  --classifier-position encoder_cls \
  --cls-weight 1.0 \
  --loss-weighting fixed \
  --mask-start 0.50 --mask-mid 0.75 --mask-end 0.90 \
  --warmup-epochs 100 \
  --synth-missing-prob 0.3 \
  --lora-r 32 --lora-alpha 64 \
  --epochs 1000 --lr 3e-5 --batch-size 4 \
  --amp --grad-ckp \
  --patience 10 \
  --out-dir result/stage2/experiment_name
```

### Stage 2 모드 옵션

#### Reconstruction 모드

| 옵션 | 설명 |
|------|------|
| `--recon-branch cls` | CLS 토큰 3개만 복원 (dimension-wise masking). 가볍고 빠름 |
| `--recon-branch patch` | 전체 patch + SNP 시퀀스 복원 (token-wise masking). 더 풍부한 표현 학습 |
| `--no-recon` | MAE 비활성화 → **contrastive-only** 모드 |

#### Contrastive 모드

| 옵션 | 설명 |
|------|------|
| (기본) | T1-PET 페어만 contrastive learning |
| `--snp-contrastive` | SNP도 contrastive에 포함 → T1-PET, T1-SNP, PET-SNP 3쌍 |

#### Classifier 위치 (supervised only)

| `--classifier-position` | 구조 | 특징 |
|--------------------------|------|------|
| `encoder_cls` | 12th layer CLS → VarLenTransformerClassifier | Contrastive와 gradient 분리 |
| `mae_encoder` | CLS → MAE encoder (unmasked) → MLP | Cross-modal fusion 활용. `--no-recon`과 비호환 |

#### Loss 결합 전략 (supervised only)

| `--loss-weighting` | 설명 |
|---------------------|------|
| `fixed` | `--recon-weight`, `--cls-weight`로 수동 가중치 |
| `kendall` | Homoscedastic uncertainty (Kendall et al. CVPR 2018). 가중치 자동 학습 |
| `softplus` | Softplus-parameterized 학습가능 가중치 + inverse regularizer |

#### Encoder 선택

| Modality | `--t1-encoder` / `--pet-encoder` | 설명 |
|----------|-----------------------------------|------|
| T1 | `biomedclip2d` | BioMedCLIP 2D ViT. 3D→2D slice 평균 |
| T1 | `distanceloss3d` | MONAI 기반 3D ViT |
| T1 | `vit3d` | 커스텀 3D ViT |
| PET | `biomedclip2d` | (T1과 동일) |
| PET | `vit3d` | 커스텀 3D ViT |

#### Encoder Freezing

```bash
--freeze-encoder snp          # SNP만 동결 (LoRA도 삽입 안함)
--freeze-encoder t1 snp       # T1과 SNP 동결
--freeze-encoder t1 pet snp   # 전체 동결
```

#### Masking Schedule

```bash
--mask-start 0.50    # warmup 시작 mask ratio
--mask-mid 0.75      # warmup 종료 시 ratio
--mask-end 0.90      # 최종 ratio
--warmup-epochs 100  # warmup 기간 (full-modal only)
--synth-missing-prob 0.3              # 전체 modality 랜덤 마스킹 확률
--synth-missing-warmup-epochs 150     # synth missing 시작 시점
```

#### Resume

```bash
--resume result/stage2/experiment/stage2_epoch299.pt
```

---

## Stage 3: Downstream Finetuning

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_stage3_finetune.py \
  --train-csv /path/to/fold0_train.csv \
  --val-csv /path/to/fold0_val.csv \
  --test-csv /path/to/test.csv \
  --stage2-ckpt result/stage2/experiment/best_stage2.pt \
  --snp-pt-path /path/to/10gene.pt \
  --snp-lstm-ckpt /path/to/lstm_checkpoint.pt \
  --snp-dnabert-dir /path/to/dnabert/checkpoint-230000 \
  --snp-dnabert-config /path/to/bert-config-4/config.json \
  --t1-encoder biomedclip2d \
  --pet-encoder biomedclip2d \
  --t1-img-size 128 128 128 \
  --pet-img-size 128 128 128 \
  --hook-layers 6 9 12 \
  --lora-r 32 --lora-alpha 64 \
  --freeze-encoder snp \
  --classifier-mode mae_encoder \
  --mlp-hidden-dim 256 \
  --unfreeze lora \
  --epochs 50 --lr 1e-3 \
  --amp \
  --patience 10 \
  --out-dir result/adnc/experiment/fold0
```

> **중요**: `--t1-encoder`, `--pet-encoder`, `--hook-layers`, `--lora-r`, `--lora-alpha`, `--freeze-encoder` 등은 Stage2 학습 시와 **동일하게** 설정해야 checkpoint 로딩이 성공한다.

### Stage 3 모드 옵션

#### Classifier 모드 (`--classifier-mode`)

| 모드 | 구조 | 설명 |
|------|------|------|
| `mae_encoder` | patch tokens → MAE encoder → mean pool → MLP | MAE의 cross-modal attention으로 fusion. **기본값** |
| `cls_mean` | modality CLS tokens → pooling → MLP | 단순 CLS 집약. 더 가벼움 |

#### CLS Pooling (`--cls-pool`, cls_mean 전용)

| 값 | 설명 |
|----|------|
| `mean` | 유효 modality의 단순 평균 |
| `learnable` | modality별 학습가능 softmax 가중치 |

#### MLP Head (`--mlp-hidden-dim`)

| 값 | 구조 | 용도 |
|----|------|------|
| `0` | Linear(768 → 1) | **Linear probing** — backbone 평가용 |
| `256` (기본) | Linear(768→256) → GELU → Dropout → Linear(256→1) | **MLP head** — 일반적 finetuning |

#### Unfreeze 전략 (`--unfreeze`)

backbone의 어느 부분을 학습할지 결정한다. 복수 조합 가능.

| 값 | 학습 대상 | 용도 |
|----|----------|------|
| (미지정) | classifier만 | **Linear probing** 또는 **MLP-only** (--mlp-hidden-dim에 따라) |
| `lora` | MAE encoder FFN에 LoRA 삽입 + mod/mask embedding | **추천**. Parameter-efficient finetuning |
| `mae` | MAE encoder 전체 + mod/mask embedding | 중간 비용 |
| `enc_lora` | modality encoder의 기존 LoRA A,B 행렬 | Stage2에서 학습된 LoRA 미세조정 |
| `full` | 전체 backbone | 과적합 위험 높음. 데이터 충분할 때만 |

**조합 예시**:
```bash
--unfreeze lora              # MAE LoRA만
--unfreeze lora enc_lora     # MAE LoRA + encoder LoRA
--unfreeze mae enc_lora      # MAE 전체 + encoder LoRA
```

#### 클래스 불균형 대응

```bash
--pos-weight 2.0    # BCEWithLogitsLoss의 양성 클래스 가중치 (AD가 소수일 때)
```

#### Test-only 모드

```bash
--test-only --test-csv /path/to/test.csv    # 학습 skip, best_stage3.pt로 평가만
```

---

## Data Format

### CSV

```csv
phase,ptid,visit,label,t1_path,pet_path,snp
ADNI2,002_S_5018,bl,AD,/path/to/t1.nii.gz,/path/to/pet.nii.gz,002_S_5018
ADNI2,003_S_4152,bl,CN,/path/to/t1.nii.gz,,003_S_4152
```

- `t1_path`, `pet_path`: NIfTI 절대경로. Missing이면 비워둠/NaN
- `snp`: subject ID → SNP .pt 파일에서 매칭
- `label`: AD, CN (또는 pMCI, sMCI)

### SNP .pt 파일

```python
{
    "gene_order": ["APOE", "BIN1", "CLU", ...],
    "data": {
        "002_S_5018": {"gene_names": ["APOE", "BIN1"], "sequences": ["AAGGCCTT", "TTGGCCAA"]},
        ...
    },
    "meta": {...}
}
```

### 5-Fold CV Split

```
data_split/adnc_5fold/
├── fold0_train.csv  (1326 samples, full 161 + missing 1165)
├── fold0_val.csv    (41 samples, full-modal only)
├── fold1_train.csv / fold1_val.csv
├── ...
└── fold4_train.csv / fold4_val.csv
```

---

## Checkpoint 구조

### Stage 2

```python
{
    "epoch": int,
    "model": state_dict,           # MultiModalStage2Model
    "classifier": state_dict,      # (supervised only)
    "optim": optimizer_state,
    "best_metric": float,
    "args": dict
}
```
크기: ~1.5GB

### Stage 3

```python
{
    "epoch": int,
    "model": state_dict,           # Stage3Model (Stage2 backbone + classifier)
    "classifier": state_dict,
    "val_auc": float,
    "val_acc": float,
    "args": dict
}
```
크기: ~928MB

---

## 주요 옵션 요약 (Quick Reference)

### Stage 2 공통

| 카테고리 | 옵션 | 기본값 | 설명 |
|----------|------|--------|------|
| 인코더 | `--t1-encoder` | `distanceloss3d` | T1 인코더 타입 |
| 인코더 | `--pet-encoder` | `biomedclip2d` | PET 인코더 타입 |
| 이미지 | `--t1-img-size` | 126 126 126 | T1 입력 크기 |
| 이미지 | `--pet-img-size` | 128 128 128 | PET 입력 크기 |
| Contrastive | `--hook-layers` | 6 9 12 | feature 추출 레이어 |
| Contrastive | `--contrastive-weights` | 0.01 0.05 0.1 | layer별 CL 가중치 |
| Contrastive | `--temperature` | 0.07 | InfoNCE temperature |
| Contrastive | `--snp-contrastive` | False | SNP CL 포함 여부 |
| MAE | `--recon-branch` | `cls`/`patch` | 복원 대상 |
| MAE | `--recon-weight` | 1.0 | 복원 loss 가중치 |
| MAE | `--no-recon` | False | MAE 비활성화 |
| Masking | `--mask-start/mid/end` | 0.5/0.75/0.9 | mask ratio 스케줄 |
| Masking | `--warmup-epochs` | 5 | warmup 기간 |
| Masking | `--synth-missing-prob` | 0.3 | synthetic missing 확률 |
| LoRA | `--lora-r` | 32 | LoRA rank |
| LoRA | `--lora-alpha` | 64 | LoRA alpha |
| Freeze | `--freeze-encoder` | [] | 동결할 인코더 |
| 학습 | `--lr` | 1e-4 | learning rate |
| 학습 | `--epochs` | 30 | epoch 수 |
| 학습 | `--batch-size` | 2 | batch size |
| 런타임 | `--amp` | False | Mixed precision |
| 런타임 | `--grad-ckp` | False | Gradient checkpointing |

### Stage 2 Supervised 추가

| 카테고리 | 옵션 | 기본값 | 설명 |
|----------|------|--------|------|
| 분류기 | `--classifier-position` | `encoder_cls` | 분류기 위치 |
| 분류기 | `--cls-weight` | 1.0 | 분류 loss 가중치 |
| 분류기 | `--cls-depth` | 2 | Transformer depth (encoder_cls) |
| 분류기 | `--cls-heads` | 4 | Attention heads (encoder_cls) |
| 분류기 | `--cls-hidden-dim` | 256 | MLP hidden dim (mae_encoder) |
| Loss | `--loss-weighting` | `fixed` | 가중치 전략 |
| Loss | `--pos-weight` | 1.0 | BCE 양성 가중치 |
| 데이터 | `--val-csv` | None | Validation CSV |
| 조기종료 | `--patience` | 10 | Early stopping patience |

### Stage 3

| 카테고리 | 옵션 | 기본값 | 설명 |
|----------|------|--------|------|
| 필수 | `--stage2-ckpt` | - | Stage2 체크포인트 경로 |
| 분류기 | `--classifier-mode` | `mae_encoder` | 분류기 모드 |
| 분류기 | `--cls-pool` | `mean` | Pooling (cls_mean 전용) |
| 분류기 | `--mlp-hidden-dim` | 256 | 0=linear probe, >0=MLP |
| 분류기 | `--mlp-drop` | 0.1 | MLP dropout |
| Unfreeze | `--unfreeze` | [] | 학습할 부분 (lora/mae/enc_lora/full) |
| 학습 | `--lr` | 1e-3 | learning rate |
| 학습 | `--epochs` | 50 | epoch 수 |
| 학습 | `--pos-weight` | 1.0 | BCE 양성 가중치 |
| 조기종료 | `--patience` | 10 | Early stopping patience |
| 평가 | `--test-only` | False | 평가만 수행 |
