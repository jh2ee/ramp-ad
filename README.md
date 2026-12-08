# ADCLIP: Multimodal Alzheimer's Disease Classification

A framework for binary classification of Alzheimer's Disease (AD) vs. Cognitively Normal (CN) by combining three modalities: T1 MRI, PET, and SNP (genomics).

**Core idea**: Align cross-modal representations with Multi-layer Contrastive Learning + a Latent Masked Autoencoder (MAE), and achieve classification that stays robust under missing modalities.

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

- **Stage 2 Unsupervised**: Contrastive + MAE reconstruction only
- **Stage 2 Supervised**: the above + a classification branch (joint training)
- **Stage 2 SupCon**: the above + a Supervised Contrastive Loss on the last hook layer
- **Stage 3**: finetune a classifier on top of the Stage 2 backbone

---

## Setup

```bash
conda env create -f environment.yaml
conda activate adclip
pip install -e .
```

Key dependencies: `pytorch=2.3.1`, `monai>=1.3.0`, `transformers>=4.41.0`, `open-clip-torch>=2.24.0`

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

Adds a disease-label-based Supervised Contrastive Loss on the last hook layer. The representation itself is trained to be label-aware without a classifier. Validation is monitored with a linear probe (LogisticRegression).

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

### Stage 2 Mode Options

#### Reconstruction mode

| Option | Description |
|--------|-------------|
| `--recon-branch cls` | Reconstruct only the 3 CLS tokens (dimension-wise masking). Light and fast |
| `--recon-branch patch` | Reconstruct the full patch + SNP sequence (token-wise masking). Learns richer representations |
| `--recon-branch slice` | Reconstruct per-slice patch tokens. Uses the per-slice tokens from a 2D encoder directly |
| `--recon-branch raw` | Reconstruct per-slice raw pixel patches. 2D encoder only |
| `--no-recon` | Disable MAE → **contrastive-only** mode |

#### Contrastive mode

| Option | Description |
|--------|-------------|
| (default) | Contrastive learning on the T1–PET pair only |
| `--snp-contrastive` | Include SNP in contrastive learning → 3 pairs: T1–PET, T1–SNP, PET–SNP |

#### Modality ablation

| Option | Description |
|--------|-------------|
| `--no-snp` | Drop SNP entirely and train as a 2-modality (T1+PET) setup |

#### MAE Variant

| Option | Description |
|--------|-------------|
| `--mae-type latent` | Default LatentMAE (shared encoder + shared decoder) |
| `--mae-type crossmodal` | `CrossModalPatchMAE`: shared encoder + split decoder. Supported in `train_stage2_multimodal_supcon.py` / `train_stage3_finetune.py` |
| `--shared-decoder` | Share the T1/PET decoder in crossmodal mode (ablation) |
| `--mae-dec-heads`, `--mae-dec-mlp-ratio` | crossmodal decoder heads / FFN ratio |
| `--mae-dec-pos-embed` | Re-inject sin/cos positional embeddings before the decoder (vanilla MAE, He et al. 2022). Off by default |
| `--detach-recon-target` | Apply stop-gradient to the reconstruction target → prevents representation collapse. Only affects `latent`/`crossmodal` (RawPixel/PatchFeature already detach). This is the switch for the **Detach vs. Non-Detach** ablation |

#### Decoder Design Ablation (crossmodal only)

Options to compare MultiMAE / CAV-MAE-style decoder designs as variants A/B/C.

| Option | Values | Description |
|--------|--------|-------------|
| `--decoder-context` | `own` (default) / `full` | `own` = each decoder sees only its own modality subsequence (A). `full` = decoder attends to the whole encoded sequence (B/C) |
| `--decoder-arch` | `split` (default) / `joint` | `split` = separate T1/PET decoders (A/B). `joint` = single decoder + per-modality head (C) |
| `--dec-mod-embed` | flag | Re-inject modality embeddings at the decoder input (recommended for B/C) |

#### SupCon mode (`--supcon-mode`, supcon script only)

| Value | L6 | L9 | L12 (last) |
|-------|----|----|------------|
| `add` (default) | InfoNCE | InfoNCE | InfoNCE + SupCon |
| `replace` | InfoNCE | InfoNCE | SupCon only |

Use `--supcon-temperature` to set a dedicated SupCon temperature (falls back to `--temperature` if unset).

#### Inter-modal Consistency CL (supcon script only)

A consistency contrastive loss that treats the same modality as positives (SupCon with modality identity as the label). Applied per hook layer.

| Option | Description |
|--------|-------------|
| `--inter-modal-cl-weight` | Weight. `0` = disabled (default) |
| `--inter-modal-cl-temperature` | Temperature (default 0.07) |

#### Classifier position (supervised only)

| `--classifier-position` | Structure | Notes |
|--------------------------|-----------|-------|
| `encoder_cls` | 12th-layer CLS → VarLenTransformerClassifier | Gradient separated from contrastive |
| `mae_encoder` | CLS → MAE encoder (unmasked) → MLP | Leverages cross-modal fusion. Incompatible with `--no-recon` |

#### Loss combination strategy

| `--loss-weighting` | Description |
|---------------------|-------------|
| `fixed` | Manual weights via `--recon-weight`, `--cls-weight` |
| `kendall` | Homoscedastic uncertainty (Kendall et al., CVPR 2018). Weights learned automatically |
| `softplus` | Softplus-parameterized learnable weights + inverse regularizer |

#### Encoder choice

| `--t1-encoder` / `--pet-encoder` | Description |
|-----------------------------------|-------------|
| `biomedclip2d` | BioMedCLIP 2D ViT. Averages 3D→2D slices |
| `dinov2_2d` | DINOv2-based (facebook/dinov2-base) 2D. Loaded from HuggingFace |
| `distanceloss3d` | MONAI-based 3D ViT (T1 only) |
| `vit3d` | Custom 3D ViT |

#### LoRA settings

```bash
--lora-target hook     # insert LoRA only in hook-layers
--lora-target all      # insert LoRA in all encoder blocks
--lora-r 32            # LoRA rank
--lora-alpha 64        # LoRA alpha (scaling = alpha/r)
```

#### MAE settings

```bash
--mae-depth 4          # shared encoder/decoder depth (fallback)
--mae-enc-depth 4      # MAE encoder depth (explicit)
--mae-dec-depth 2      # MAE decoder depth (explicit; can be asymmetric)
--mae-heads 8          # attention heads
--embed-dim 768        # encoder output dimension
```

#### Masking schedule

```bash
--mask-start 0.50    # mask ratio at warmup start
--mask-mid 0.75      # mask ratio at warmup end
--mask-end 0.90      # final mask ratio
--warmup-epochs 30   # warmup length (full-modal only)
--synth-missing-prob 0.3              # probability of randomly masking a whole modality
--synth-missing-warmup-epochs 50      # epoch at which synthetic missing starts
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

> **Important**: `--t1-encoder`, `--pet-encoder`, `--hook-layers`, `--lora-r`, `--lora-alpha`, `--freeze-encoder`, `--embed-dim`, `--mae-depth`, etc. must be set **identically** to Stage 2 training for checkpoint loading to succeed.

When loading crossmodal / ablation experiments, `--mae-type`, `--mae-dec-heads`, `--mae-dec-mlp-ratio`, `--shared-decoder`, and `--no-snp` must also match Stage 2.

### Stage 3 Mode Options

#### Classifier mode (`--classifier-mode`)

| Mode | Structure | Description |
|------|-----------|-------------|
| `mae_encoder` | patch tokens → MAE encoder → mean pool → MLP | Fusion via MAE cross-modal attention. **Default** |
| `cls_mean` | modality CLS tokens → pooling → MLP | Simple CLS aggregation. Lighter |
| `transformer` | modality CLS tokens → small Transformer → masked mean pool → Linear | Excludes missing modalities via a key padding mask |

#### MLP head (`--mlp-hidden-dim`)

| Value | Structure | Use |
|-------|-----------|-----|
| `0` | Linear(768 → 1) | **Linear probing** |
| `256` (default) | Linear(768→256) → LN → GELU → Dropout → Linear(256→1) | 1-hidden MLP |
| `512 256` | Linear(768→512) → LN → GELU → Dropout → Linear(512→256) → LN → GELU → Dropout → Linear(256→1) | multi-hidden MLP |

#### Unfreeze strategy (`--unfreeze`)

Multiple values can be combined.

| Value | Trained parameters | Use |
|-------|--------------------|-----|
| (unset) | classifier only | Linear probing / MLP-only |
| `lora` | LoRA in the MAE encoder + mod/mask embeddings | **Recommended** |
| `mae` | the entire MAE encoder + mod/mask embeddings | Medium cost |
| `enc_lora` | the existing LoRA A,B matrices of the modality encoders | Fine-tune Stage 2 LoRA |
| `full` | the entire backbone | Watch for overfitting |

```bash
--unfreeze lora              # MAE LoRA only (recommended)
--unfreeze lora enc_lora     # MAE LoRA + encoder LoRA
```

#### Transformer classifier (`--classifier-mode transformer`)

```bash
--tf-cls-depth 2
--tf-cls-heads 4
--tf-cls-mlp-ratio 4.0
--tf-cls-drop 0.1
```

#### Transfer / Warm-start (`--init-ckpt`)

Warm-start the **entire** backbone+classifier from an existing Stage 3 checkpoint. It is applied **after** `--stage2-ckpt` loading (overwriting it) with `strict=False`, so the architecture must match. Example: initialize pMCI/sMCI finetuning from a Stage 3 checkpoint trained on AD/NC.

```bash
--init-ckpt result/adnc/experiment/fold0/best_auc_stage3.pt
```

> Also supported: `--grad-accum` (gradient accumulation), `--threshold-sweep` (validation-based threshold search), and `--test-only` (evaluate on test without training).

---

## Visualization

### t-SNE / UMAP

Inspect the representation quality of a Stage 2 checkpoint. Color = disease class, marker = modality.

```bash
python scripts/analysis/visualize.py \
  --ckpt result/stage2/experiment/best_auc_stage2_supcon.pt \
  --csv data_split/adnc_5fold/fold0_val.csv \
  --snp-pt-path /path/to/10gene.pt \
  --snp-dnabert-dir /path/to/dnabert/checkpoint-230000 \
  --snp-dnabert-config /path/to/bert-config-4/config.json \
  --gpu 0
```

### Representation Quality / Local Consistency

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

- `t1_path`, `pet_path`: absolute NIfTI paths. Leave blank / NaN if missing
- `snp`: subject ID → matched against the SNP `.pt` file
- `label`: AD, CN (or pMCI, sMCI)

### SNP `.pt` file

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

### Filename conventions

| Script | Best checkpoint | Additional outputs |
|--------|-----------------|--------------------|
| `train_stage2_multimodal.py` | `best_stage2.pt` | `latest_stage2.pt`, `stage2_epochXXX.pt` |
| `train_stage2_multimodal_supervised.py` | `best_stage2_sup.pt` | `latest_stage2_sup.pt`, `last_stage2_sup.pt`, `test_result.json` |
| `train_stage2_multimodal_supcon.py` | `best_auc_stage2_supcon.pt`, `best_acc_stage2_supcon.pt` | `latest_stage2_supcon.pt`, `last_stage2_supcon.pt`, `test_result.json` |
| `train_stage3_finetune.py` | `best_auc_stage3.pt`, `best_acc_stage3.pt` | `last_stage3.pt`, `test_result.json` |

### Common checkpoint payload

```python
{
    "epoch": int,
    "model": state_dict,
    "optim": optimizer_state,
    "args": dict,
    ...
}
```

- supervised / stage3 variants add a `classifier` state_dict.
- supcon variants add linear-probe metadata such as `best_auc`, `best_acc`, `probe_auc`, `probe_acc`.
- stage3 variants also store `val_auc`, `val_acc`.

### Test result JSON format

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
