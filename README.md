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
│      (+ SupCon / Cls)   │              │ (freeze/unfreeze)    │
└─────────────────────────┘              └──────────────────────┘
```

- **Stage 2 Unsupervised**: Contrastive + MAE reconstruction만
- **Stage 2 Supervised**: 위 + Classification branch (joint training)
- **Stage 2 SupCon**: 위 + 마지막 hook layer에 Supervised Contrastive Loss 추가
- **Stage 3**: Stage2 backbone 위에 classifier finetuning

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
CUDA_VISIBLE_DEVICES=0 python scripts/train_stage2_multimodal.py \
  --csv /path/to/train.csv \
  --snp-pt-path /path/to/10gene.pt \
  --snp-lstm-ckpt /path/to/lstm_checkpoint.pt \
  --snp-dnabert-dir /path/to/dnabert/checkpoint-230000 \
  --snp-dnabert-config /path/to/bert-config-4/config.json \
  --t1-encoder biomedclip2d \
  --t1-ckpt /path/to/t1_pretrained.pth \
  --t1-img-size 128 128 128 \
  --pet-encoder biomedclip2d \
  --pet-ckpt /path/to/pet_pretrained.pth \
  --pet-img-size 128 128 128 \
  --freeze-encoder snp \
  --hook-layers 6 9 12 \
  --contrastive-weights 1.0 2.0 4.0 \
  --recon-branch patch --recon-weight 1.0 \
  --lora-target all --lora-r 32 --lora-alpha 64 \
  --mask-start 0.50 --mask-mid 0.75 --mask-end 0.90 \
  --warmup-epochs 30 --synth-missing-warmup-epochs 50 \
  --epochs 1000 --lr 1e-4 --batch-size 12 \
  --grad-ckp \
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
  --pet-encoder biomedclip2d \
  --pet-ckpt /path/to/pet_pretrained.pth \
  --pet-img-size 128 128 128 \
  --freeze-encoder snp \
  --hook-layers 6 9 12 \
  --contrastive-weights 1.0 2.0 4.0 \
  --recon-branch patch --recon-weight 1.0 \
  --classifier-position mae_encoder \
  --loss-weighting kendall \
  --lora-target all --lora-r 32 --lora-alpha 64 \
  --mask-start 0.50 --mask-mid 0.75 --mask-end 0.90 \
  --warmup-epochs 30 --synth-missing-warmup-epochs 50 \
  --epochs 1000 --lr 1e-4 --batch-size 12 \
  --grad-ckp --patience 50 \
  --out-dir result/stage2/experiment_name
```

### SupCon (CL + SupCon + MAE)

마지막 hook layer에 disease label 기반 Supervised Contrastive Loss를 추가. 분류기 없이 representation 자체가 label-aware하게 학습된다. Validation은 linear probe(LogisticRegression)로 모니터링.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_stage2_multimodal_supcon.py \
  --csv /path/to/train.csv \
  --val-csv /path/to/val.csv \
  --snp-pt-path /path/to/10gene.pt \
  --snp-lstm-ckpt /path/to/lstm_checkpoint.pt \
  --snp-dnabert-dir /path/to/dnabert/checkpoint-230000 \
  --snp-dnabert-config /path/to/bert-config-4/config.json \
  --t1-encoder biomedclip2d \
  --t1-ckpt /path/to/t1_pretrained.pth \
  --t1-img-size 128 128 128 \
  --pet-encoder biomedclip2d \
  --pet-ckpt /path/to/pet_pretrained.pth \
  --pet-img-size 128 128 128 \
  --freeze-encoder snp \
  --hook-layers 6 9 12 \
  --contrastive-weights 1.0 2.0 4.0 \
  --supcon-mode add --supcon-weight 1.0 --supcon-temperature 0.15 \
  --recon-branch patch --recon-weight 1.0 \
  --loss-weighting kendall \
  --lora-target hook --lora-r 32 --lora-alpha 64 \
  --mask-start 0.50 --mask-mid 0.75 --mask-end 0.90 \
  --warmup-epochs 30 --synth-missing-warmup-epochs 50 \
  --epochs 1000 --lr 3e-4 --batch-size 12 \
  --grad-ckp --patience 100 \
  --out-dir result/stage2/experiment_name
```

### Stage 2 모드 옵션

#### Reconstruction 모드

| 옵션 | 설명 |
|------|------|
| `--recon-branch cls` | CLS 토큰 3개만 복원 (dimension-wise masking). 가볍고 빠름 |
| `--recon-branch patch` | 전체 patch + SNP 시퀀스 복원 (token-wise masking). 더 풍부한 표현 학습 |
| `--recon-branch slice` | per-slice patch token 복원. 2D encoder에서 slice별 토큰을 직접 사용 |
| `--recon-branch raw` | per-slice raw pixel patch 복원. 2D encoder 전용 |
| `--no-recon` | MAE 비활성화 → **contrastive-only** 모드 |

#### Contrastive 모드

| 옵션 | 설명 |
|------|------|
| (기본) | T1-PET 페어만 contrastive learning |
| `--snp-contrastive` | SNP도 contrastive에 포함 → T1-PET, T1-SNP, PET-SNP 3쌍 |

#### Modality Ablation

| 옵션 | 설명 |
|------|------|
| `--no-snp` | SNP를 완전히 제거하고 T1+PET 2-modality로 학습 |

#### MAE Variant

| 옵션 | 설명 |
|------|------|
| `--mae-type latent` | 기본 LatentMAE (shared encoder + shared decoder) |
| `--mae-type crossmodal` | `train_stage2_multimodal_supcon.py` / `train_stage3_finetune.py`에서 지원. Shared encoder + split decoder 구조의 `CrossModalPatchMAE` |
| `--shared-decoder` | crossmodal 모드에서 T1/PET decoder 공유 |
| `--mae-dec-heads`, `--mae-dec-mlp-ratio` | crossmodal decoder 구조 세부 조정 |

#### SupCon 모드 (`--supcon-mode`, supcon 스크립트 전용)

| 값 | L6 | L9 | L12 (마지막) |
|----|----|----|-------------|
| `add` (기본) | InfoNCE | InfoNCE | InfoNCE + SupCon |
| `replace` | InfoNCE | InfoNCE | SupCon만 |

#### Classifier 위치 (supervised 전용)

| `--classifier-position` | 구조 | 특징 |
|--------------------------|------|------|
| `encoder_cls` | 12th layer CLS → VarLenTransformerClassifier | Contrastive와 gradient 분리 |
| `mae_encoder` | CLS → MAE encoder (unmasked) → MLP | Cross-modal fusion 활용. `--no-recon`과 비호환 |

#### Loss 결합 전략

| `--loss-weighting` | 설명 |
|---------------------|------|
| `fixed` | `--recon-weight`, `--cls-weight`로 수동 가중치 |
| `kendall` | Homoscedastic uncertainty (Kendall et al. CVPR 2018). 가중치 자동 학습 |
| `softplus` | Softplus-parameterized 학습가능 가중치 + inverse regularizer |

#### Encoder 선택

| `--t1-encoder` / `--pet-encoder` | 설명 |
|-----------------------------------|------|
| `biomedclip2d` | BioMedCLIP 2D ViT. 3D→2D slice 평균 |
| `dinov2_2d` | DINOv2 (facebook/dinov2-base) 기반 2D. HuggingFace 로드 |
| `distanceloss3d` | MONAI 기반 3D ViT (T1 전용) |
| `vit3d` | 커스텀 3D ViT |

#### LoRA 설정

```bash
--lora-target hook     # hook-layers에만 LoRA 삽입
--lora-target all      # 전체 encoder 블록에 LoRA 삽입
--lora-r 32            # LoRA rank
--lora-alpha 64        # LoRA alpha (scaling = alpha/r)
```

#### MAE 설정

```bash
--mae-depth 4          # encoder/decoder 공통 depth (fallback)
--mae-enc-depth 4      # MAE encoder depth (개별 지정)
--mae-dec-depth 2      # MAE decoder depth (개별 지정, 비대칭 가능)
--mae-heads 8          # attention heads
--embed-dim 768        # encoder output dimension
```

#### Masking Schedule

```bash
--mask-start 0.50    # warmup 시작 mask ratio
--mask-mid 0.75      # warmup 종료 시 ratio
--mask-end 0.90      # 최종 ratio
--warmup-epochs 30   # warmup 기간 (full-modal only)
--synth-missing-prob 0.3              # 전체 modality 랜덤 마스킹 확률
--synth-missing-warmup-epochs 50      # synth missing 시작 시점
```

---

## Stage 3: Downstream Finetuning

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_stage3_finetune.py \
  --train-csv /path/to/train.csv \
  --val-csv /path/to/val.csv \
  --test-csv /path/to/test.csv \
  --stage2-ckpt result/stage2/experiment/best_auc_stage2_supcon.pt \
  --snp-pt-path /path/to/10gene.pt \
  --snp-dnabert-dir /path/to/dnabert/checkpoint-230000 \
  --snp-dnabert-config /path/to/bert-config-4/config.json \
  --t1-encoder biomedclip2d --pet-encoder biomedclip2d \
  --t1-img-size 128 128 128 --pet-img-size 128 128 128 \
  --hook-layers 6 9 12 \
  --lora-r 32 --lora-alpha 64 --freeze-encoder snp \
  --classifier-mode mae_encoder \
  --mlp-hidden-dim 256 \
  --unfreeze lora \
  --epochs 50 --lr 1e-3 \
  --patience 10 \
  --out-dir result/adnc/experiment/fold0
```

> **중요**: `--t1-encoder`, `--pet-encoder`, `--hook-layers`, `--lora-r`, `--lora-alpha`, `--freeze-encoder`, `--embed-dim`, `--mae-depth` 등은 Stage2 학습 시와 **동일하게** 설정해야 checkpoint 로딩이 성공한다.

추가로 crossmodal / ablation 실험을 불러올 때는 `--mae-type`, `--mae-dec-heads`, `--mae-dec-mlp-ratio`, `--shared-decoder`, `--no-snp`도 Stage2와 맞춰야 한다.

### Stage 3 모드 옵션

#### Classifier 모드 (`--classifier-mode`)

| 모드 | 구조 | 설명 |
|------|------|------|
| `mae_encoder` | patch tokens → MAE encoder → mean pool → MLP | MAE cross-modal attention으로 fusion. **기본값** |
| `cls_mean` | modality CLS tokens → pooling → MLP | 단순 CLS 집약. 더 가벼움 |
| `transformer` | modality CLS tokens → small Transformer → masked mean pool → Linear | missing modality를 key padding mask로 제외 |

#### MLP Head (`--mlp-hidden-dim`)

| 값 | 구조 | 용도 |
|----|------|------|
| `0` | Linear(768 → 1) | **Linear probing** |
| `256` (기본) | Linear(768→256) → LN → GELU → Dropout → Linear(256→1) | 1-hidden MLP |
| `512 256` | Linear(768→512) → LN → GELU → Dropout → Linear(512→256) → LN → GELU → Dropout → Linear(256→1) | multi-hidden MLP |

#### Unfreeze 전략 (`--unfreeze`)

복수 조합 가능.

| 값 | 학습 대상 | 용도 |
|----|----------|------|
| (미지정) | classifier만 | Linear probing / MLP-only |
| `lora` | MAE encoder에 LoRA 삽입 + mod/mask embedding | **추천** |
| `mae` | MAE encoder 전체 + mod/mask embedding | 중간 비용 |
| `enc_lora` | modality encoder의 기존 LoRA A,B 행렬 | Stage2 LoRA 미세조정 |
| `full` | 전체 backbone | 과적합 주의 |

```bash
--unfreeze lora              # MAE LoRA만 (추천)
--unfreeze lora enc_lora     # MAE LoRA + encoder LoRA
```

#### Transformer Classifier (`--classifier-mode transformer`)

```bash
--tf-cls-depth 2
--tf-cls-heads 4
--tf-cls-mlp-ratio 4.0
--tf-cls-drop 0.1
```

---

## Visualization

### t-SNE / UMAP 시각화

Stage2 checkpoint의 representation quality를 확인. 색상=disease class, 마커=modality.

```bash
python scripts/analysis/visualize.py \
  --ckpt result/stage2/experiment/best_auc_stage2_supcon.pt \
  --csv data_split/adnc_5fold/fold0_val.csv \
  --snp-pt-path /path/to/10gene.pt \
  --snp-dnabert-dir /path/to/dnabert/checkpoint-230000 \
  --snp-dnabert-config /path/to/bert-config-4/config.json \
  --gpu 0
```

### Representation Quality / Local Consistency 평가

```bash
python scripts/analysis/evaluate_representation.py \
  --ckpt result/stage2/experiment/best_auc_stage2_supcon.pt \
  --csv data_split/adnc_5fold/fold0_test.csv \
  --snp-pt-path /path/to/10gene.pt \
  --snp-dnabert-dir /path/to/dnabert/checkpoint-230000 \
  --snp-dnabert-config /path/to/bert-config-4/config.json \
  --gpu 0 --amp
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

---

## Checkpoints And Outputs

### 파일명 규칙

| 스크립트 | Best checkpoint | 추가 산출물 |
|---------|-----------------|-------------|
| `train_stage2_multimodal.py` | `best_stage2.pt` | `latest_stage2.pt`, `stage2_epochXXX.pt` |
| `train_stage2_multimodal_supervised.py` | `best_stage2_sup.pt` | `latest_stage2_sup.pt`, `last_stage2_sup.pt`, `test_result.json` |
| `train_stage2_multimodal_supcon.py` | `best_auc_stage2_supcon.pt`, `best_acc_stage2_supcon.pt` | `latest_stage2_supcon.pt`, `last_stage2_supcon.pt`, `test_result.json` |
| `train_stage3_finetune.py` | `best_auc_stage3.pt`, `best_acc_stage3.pt` | `last_stage3.pt`, `test_result.json` |

### 공통 checkpoint payload

```python
{
    "epoch": int,
    "model": state_dict,
    "optim": optimizer_state,
    "args": dict,
    ...
}
```

- supervised / stage3 계열은 `classifier` state_dict가 추가된다.
- supcon 계열은 `best_auc`, `best_acc`, `probe_auc`, `probe_acc` 같은 linear-probe 메타데이터가 추가된다.
- stage3 계열은 `val_auc`, `val_acc`를 함께 저장한다.

### Test 결과 JSON 형식

`train_stage2_multimodal_supervised.py`:

```json
{
  "test_loss": 0.0,
  "test_acc": 0.0,
  "test_auc": 0.0,
  "test_f1": 0.0
}
```

`train_stage2_multimodal_supcon.py`:

```json
{
  "best_auc": {
    "test_acc": 0.0,
    "test_auc": 0.0,
    "test_f1": 0.0
  },
  "best_acc": {
    "test_acc": 0.0,
    "test_auc": 0.0,
    "test_f1": 0.0
  }
}
```

`train_stage3_finetune.py`:

```json
{
  "best_auc": {
    "test_loss": 0.0,
    "test_acc": 0.0,
    "test_auc": 0.0,
    "test_bacc": 0.0,
    "test_sen": 0.0,
    "test_spe": 0.0,
    "test_f1": 0.0,
    "best_epoch": 0
  },
  "best_acc": {
    "test_loss": 0.0,
    "test_acc": 0.0,
    "test_auc": 0.0,
    "test_bacc": 0.0,
    "test_sen": 0.0,
    "test_spe": 0.0,
    "test_f1": 0.0,
    "best_epoch": 0
  }
}
```
