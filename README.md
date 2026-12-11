# RAMP: Robust Alignment and Masked Latent Prediction for Multimodal Alzheimer's Diagnosis under Incomplete Modality Availability

A framework that integrates **T1 MRI, amyloid PET, and SNP (genomics)** for Alzheimer's disease analysis and stays robust when modalities are missing at inference time.

**Core idea**: label-free multimodal self-supervised pretraining that combines **MRI–PET contrastive alignment** with **masked latent prediction** (predicting masked *latent* features rather than raw intensities), using available SNP as genetic context. The learned modality-specific representations are then adapted to downstream tasks through **availability-aware fusion**.

Two downstream tasks:
- **AD / CN** — Alzheimer's dementia vs. cognitively normal
- **pMCI / sMCI** — progressive vs. stable mild cognitive impairment (MCI-to-AD conversion within 36 months)

> This repository accompanies the M.S. thesis *"Robust Multimodal Self-Supervised Learning for Alzheimer's Disease Diagnosis under Incomplete Modality Availability"* (Hanyang University). It contains the RAMP framework plus the comparison baselines used in the study.

---

## Pipeline

```
Stage 1 (Pretraining, label-free)          Stage 2 (Downstream adaptation)
┌──────────────────────────────┐           ┌──────────────────────────────┐
│ T1 ─┐                        │           │ pretrained checkpoint        │
│ PET ─┼→ MRI–PET contrastive  │   ckpt    │    ↓                         │
│ SNP ─┘  + masked latent pred │ ────────→ │ availability-aware fusion    │
│   (patch + modality masking) │           │ → classifier (AD/CN, MCI)    │
└──────────────────────────────┘           └──────────────────────────────┘
```

- **Stage 1 — Pretraining** ([`scripts/pretrain.py`](scripts/pretrain.py)): MRI–PET contrastive + masked latent prediction. Runs label-free (SSL) or with an optional label-aware Supervised Contrastive (SupCon) term.
- **Stage 2 — Finetuning** ([`scripts/finetune.py`](scripts/finetune.py)): load the pretrained backbone and train an availability-aware fusion classifier. For pMCI/sMCI, initialize from the corresponding AD/CN model (`--init-ckpt`).

---

## Data

All multimodal pretraining and downstream experiments use **baseline observations from ADNI**. Modality-specific encoders are initialized separately on larger neuroimaging collections.

| Purpose | Data |
|---------|------|
| MRI encoder init | 6,811 unlabeled T1 volumes (OASIS-1/2, IXI, two private cohorts) |
| PET encoder init | 4,094 amyloid PET volumes from 1,837 ADNI participants |
| Multimodal pretraining | all eligible ADNI baseline observations (complete + naturally incomplete), excluding held-out test subjects |
| Downstream — AD/CN | 1,296 ADNI participants |
| Downstream — pMCI/sMCI | 662 ADNI participants (36-month conversion window via VISCODE2) |

**Modality availability (downstream cohorts):**

| Cohort | Complete (MRI+PET+SNP) | Incomplete (1–2 modalities) |
|--------|------------------------|------------------------------|
| AD/CN | 182 (14.0%) | 1,114 (86.0%) |
| pMCI/sMCI | 114 (17.2%) | 548 (82.8%) |

Evaluation uses **5-fold cross-validation** on a development cohort with a **strictly held-out test set** per task.

### Preprocessing

- **MRI**: CIVET pipeline — N3 bias-field correction, linear registration to MNI152 (1 mm isotropic), skull-stripping (BET) → 181×217×181.
- **PET**: ¹⁸F-florbetapir (AV45) / ¹⁸F-florbetaben (FBB) / ¹¹C-PiB co-registered to the preprocessed T1, resampled to MNI152 (2 mm), voxel-wise SUVR (whole-cerebellum reference) with tracer-specific Centiloid conversion.
- Both MRI and PET are resampled to **128×128×128** (cubic-spline, anti-aliased) and normalized to [0, 1].
- **Genetic**: SNPs from ten AD-associated genes (ABCA7, APOE, BIN1, CLU, CR1, PICALM, MS4A6A, CD33, MS4A4E, CD2AP) encoded as diploid symbolic sequences and tokenized with overlapping 4-mers.

See [Data Format](#data-format) for the CSV / SNP `.pt` layout expected by the code.

---

## Setup

```bash
conda env create -f environment.yaml
conda activate ramp
pip install -e .
```

Key dependencies: `pytorch=2.3.1`, `monai>=1.3.0`, `transformers>=4.41.0`, `open-clip-torch>=2.24.0`

---

## Stage 1: Multimodal Pretraining

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/pretrain.py \
  --csv /path/to/train.csv \
  --val-csv /path/to/val.csv \
  --snp-pt-path /path/to/10gene.pt \
  --snp-lstm-ckpt /path/to/lstm_checkpoint.pt \
  --snp-dnabert-dir /path/to/dnabert/checkpoint-230000 \
  --snp-dnabert-config /path/to/bert-config-4/config.json \
  --t1-encoder biomedclip2d --t1-ckpt /path/to/t1_pretrained.pth --t1-img-size 128 128 128 \
  --pet-encoder biomedclip2d --pet-ckpt /path/to/pet_pretrained.pth --pet-img-size 128 128 128 \
  --freeze-encoder snp \
  --hook-layers 6 9 12 \
  --lora-target hook --lora-r 32 --lora-alpha 64 \
  --warmup-epochs 30 --synth-missing-warmup-epochs 50 \
  --epochs 300 --lr 3e-4 --batch-size 20 \
  --grad-ckp --patience 100 \
  --out-dir result/stage2/experiment_name
```

The **method defaults are the paper "ours" config**: `--mae-type crossmodal`, `--recon-branch patch` (latent prediction), `--detach-recon-target` ON, `--mae-dec-pos-embed` ON, `--contrastive-weights 1.0 2.0 4.0`, `--temperature 0.15`, `--loss-weighting kendall`. Pass the corresponding ablation flags to change them. Validation is monitored with a linear probe (LogisticRegression).

### Pretraining options

#### Reconstruction / prediction target (`--recon-branch`)

| Option | Description |
|--------|-------------|
| `patch` | **(default, ours)** Predict the full patch latent sequence (token-wise masking) — latent-space prediction |
| `raw` | Per-slice **raw pixel** patches (image-space prediction; 2D encoders only). *Latent-vs-image ablation* |
| `cls` | Reconstruct only the 3 CLS tokens (dimension-wise masking) |
| `slice` | Per-slice patch tokens (2D encoders) |
| `--no-recon` | Disable prediction → contrastive-only (*learning-objective ablation*) |

#### MAE variant & decoder design

| Option | Description |
|--------|-------------|
| `--mae-type crossmodal` | **(default, ours)** `CrossModalPatchMAE`: shared encoder + split decoder |
| `--mae-type latent` | LatentMAE (shared encoder + shared decoder). *Ablation* |
| `--detach-recon-target` / `--no-detach-recon-target` | Stop-gradient on the prediction target. **ON by default (ours)**; disable for the *Detach vs. Non-Detach* ablation |
| `--mae-dec-pos-embed` / `--no-mae-dec-pos-embed` | sin/cos positional embeddings before the decoder (vanilla MAE, He et al. 2022). **ON by default (ours)** |
| `--shared-decoder` | Share the T1/PET decoder (ablation) |
| `--mae-dec-heads`, `--mae-dec-mlp-ratio` | Crossmodal decoder heads / FFN ratio |

Decoder-design ablation (crossmodal, MultiMAE / CAV-MAE style): `--decoder-context {own,full}`, `--decoder-arch {split,joint}`, `--dec-mod-embed`.

#### Contrastive & loss weighting

Contrastive alignment is **MRI–PET only** (the paper config; SNP is used as genetic context for prediction, not as a contrastive pair).

| Option | Description |
|--------|-------------|
| `--contrastive-weights` | Per-hook-layer InfoNCE weights (default `1.0 2.0 4.0`) |
| `--temperature` | InfoNCE temperature (default `0.15`) |
| `--loss-weighting {kendall,fixed,softplus}` | How contrastive and prediction losses are combined (default `kendall`) |

#### Modality & masking

```bash
--no-snp                              # 2-modality (T1+PET) ablation
--mask-start 0.50 --mask-mid 0.75 --mask-end 0.90   # patch-mask schedule
--warmup-epochs 30                    # warmup (complete-modal only)
--synth-missing-prob 0.3              # modality-level random masking probability
--synth-missing-warmup-epochs 50      # when synthetic modality masking starts
```

#### Encoders (flexible — pretrained *or* from scratch)

Any encoder can be used for T1/PET, with or without a pretrained checkpoint. **Omit `--t1-ckpt` / `--pet-ckpt` to initialize from scratch** (or from the backbone's default HuggingFace weights for `dinov2_2d` / `biomedclip2d`).

| `--t1-encoder` / `--pet-encoder` | Description |
|-----------------------------------|-------------|
| `biomedclip2d` | BioMedCLIP 2D ViT (3D→2D slice averaging) |
| `dinov2_2d` | DINOv2 (facebook/dinov2-base), loaded from HuggingFace |
| `vit3d` | Custom 3D ViT |
| `distanceloss3d` | MONAI-based 3D ViT |

SNP is always encoded by DNABERT + BiLSTM; `--snp-dnabert-dir` / `--snp-lstm-ckpt` are optional (omit for random init).

#### LoRA / MAE size

```bash
--lora-target {hook,all} --lora-r 32 --lora-alpha 64   # parameter-efficient adaptation
--mae-enc-depth 4 --mae-dec-depth 2 --mae-heads 8 --embed-dim 768
```

---

## Stage 2: Downstream Finetuning

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/finetune.py \
  --train-csv /path/to/train.csv --val-csv /path/to/val.csv --test-csv /path/to/test.csv \
  --stage2-ckpt result/stage2/experiment/best_auc_stage2_supcon.pt \
  --snp-pt-path /path/to/10gene.pt \
  --snp-dnabert-dir /path/to/dnabert/checkpoint-230000 \
  --snp-dnabert-config /path/to/bert-config-4/config.json \
  --t1-encoder biomedclip2d --pet-encoder biomedclip2d \
  --t1-img-size 128 128 128 --pet-img-size 128 128 128 \
  --hook-layers 6 9 12 --lora-r 32 --lora-alpha 64 --freeze-encoder snp \
  --mlp-hidden-dim 256 \
  --epochs 100 --lr 1e-3 --patience 20 \
  --out-dir result/adnc/experiment/fold0
```

Fusion/adaptation defaults are the paper "ours" config: `--classifier-mode cls_mean`, `--cls-pool learnable`, `--unfreeze enc_lora`, `--mae-type crossmodal`, `--mae-dec-pos-embed` ON. These must stay consistent with the pretraining checkpoint.

> **Reproduce the Stage 1 architecture exactly**: `--t1-encoder`, `--pet-encoder`, `--hook-layers`, `--lora-r/alpha`, `--freeze-encoder`, `--embed-dim`, `--mae-type`, `--mae-enc-depth/--mae-dec-depth`, `--shared-decoder`, `--no-snp`, etc. must match the pretraining run for the checkpoint to load.

### Options

| Group | Option | Notes |
|-------|--------|-------|
| Classifier | `--classifier-mode {cls_mean,mae_encoder,transformer}` | `cls_mean` (default, ours) pools modality CLS (use `--cls-pool learnable`); `mae_encoder` fuses patch tokens via the MAE encoder; `transformer` masks out missing modalities |
| Head | `--mlp-hidden-dim 0 / 256 / "512 256"` | `0` = linear probe; otherwise an MLP |
| Unfreeze | `--unfreeze {lora,mae,enc_lora,full}` (combinable) | default `enc_lora` (ours); unset = classifier only |
| Transfer | `--init-ckpt <stage3_ckpt>` | Warm-start the whole backbone+classifier from a Stage 2 checkpoint. **Used to initialize pMCI/sMCI from the AD/CN model** |
| Misc | `--grad-accum`, `--threshold-sweep`, `--test-only` | gradient accumulation / val-based threshold search / eval-only |

**pMCI/sMCI workflow**: train AD/CN first, then finetune pMCI/sMCI with `--init-ckpt <best AD/CN stage3 ckpt>` (same procedure is applied to all compared methods).

---

## Visualization & Evaluation

```bash
# t-SNE / UMAP of a pretrained checkpoint (color = class, marker = modality)
python scripts/visualize.py --ckpt result/stage2/experiment/best_auc_stage2_supcon.pt \
  --csv data_split/adnc_5fold/fold0_val.csv \
  --snp-pt-path /path/to/10gene.pt --snp-dnabert-dir /path/to/dnabert/checkpoint-230000 \
  --snp-dnabert-config /path/to/bert-config-4/config.json --gpu 0

# representation quality / local consistency
python scripts/evaluate.py --ckpt result/stage2/experiment/best_auc_stage2_supcon.pt \
  --csv data_split/adnc_5fold/fold0_test.csv \
  --snp-pt-path /path/to/10gene.pt --snp-dnabert-dir /path/to/dnabert/checkpoint-230000 \
  --snp-dnabert-config /path/to/bert-config-4/config.json --gpu 0 --amp
```

---

## Comparison Baselines

Missing-modality / multimodal-fusion methods re-implemented or adapted for comparison under the same ADNI protocol. **These are external methods, included here only for benchmarking** — please cite the original papers.

### In-project fusion baselines

mmFormer, ShaSpec, and Flex-MoE are built on the **same pretrained encoders** as RAMP via [`scripts/train_fusion_baselines.py`](scripts/train_fusion_baselines.py):

```bash
python scripts/train_fusion_baselines.py --method {mmformer,shaspec,flexmoe} \
  --csv /path/to/train.csv --val-csv /path/to/val.csv --test-csv /path/to/test.csv \
  --t1-encoder biomedclip2d --pet-encoder biomedclip2d \
  --snp-pt-path /path/to/10gene.pt --snp-dnabert-dir /path/to/dnabert/checkpoint-230000 \
  --snp-dnabert-config /path/to/bert-config-4/config.json \
  --out-dir result/fusion/method_name
# post-hoc 6-metric evaluation across folds:
python scripts/posthoc_fusion_baselines.py --help
```

### Standalone baselines ([`baselines/`](baselines/))

Each method keeps its original code under `baselines/<method>/` (data/results/checkpoints excluded; run scripts use `/path/to/...` placeholders). Typical entry points:

```bash
python baselines/3mt/train_multi.py --csv ...        # or: bash baselines/3mt/run_5fold_lora_gpu3.sh
python baselines/dcfmnet/code/train.py --help
python baselines/dftd/code2/train.py --help
python baselines/imdl/train.py --help                # or: bash baselines/imdl/run_5fold.sh
python baselines/maddi/train_multi.py --csv ...
```

### References

| Method | Paper | Venue |
|--------|-------|-------|
| MADDi (`baselines/maddi`) | Multimodal attention-based deep learning for Alzheimer's disease diagnosis | JAMIA 2022 |
| mmFormer (in-project) | mmFormer: Multimodal Medical Transformer for Incomplete Multimodal Learning of Brain Tumor Segmentation | MICCAI 2022 |
| 3MT (`baselines/3mt`) | Cascaded Multi-Modal Mixing Transformers for Alzheimer's Disease Classification with Incomplete Data | NeuroImage 2023 |
| DFTD (`baselines/dftd`) | Disentangle First Then Distill: A Unified Framework for Missing Modality Imputation and Alzheimer's Disease Diagnosis | IEEE TMI 2023 |
| ShaSpec (in-project) | Multi-modal Learning with Missing Modality via Shared-Specific Feature Modelling | CVPR 2023 |
| Flex-MoE (in-project) | Flex-MoE: Modeling Arbitrary Modality Combination via the Flexible Mixture-of-Experts | NeurIPS 2024 |
| IMDL (`baselines/imdl`) | Incomplete Multi-modal Disentanglement Learning with Application to Alzheimer's Disease Diagnosis | IEEE TMI 2025 |
| DCFMnet (`baselines/dcfmnet`) | Disentanglement and codebook learning-induced feature match network to diagnose neurodegenerative diseases on incomplete multimodal data | Pattern Recognition 2025 |

---

## Results

5-fold cross-validation with a held-out test set per task (see the thesis for full tables).

**Complete-modality (MRI+PET+SNP) performance (test AUC):**

| Task | AUC |
|------|-----|
| AD / CN | 0.9718 |
| pMCI / sMCI | 0.9096 |

**Missing-modality robustness** — mean test AUC across five incomplete input combinations simulated at inference:

| Task | Supervised baseline | RAMP |
|------|---------------------|--------|
| AD / CN | 0.8263 | **0.9038** |
| pMCI / sMCI | 0.7491 | **0.7995** |

**Training configuration (thesis Table 3):**

| | Pretraining | Downstream |
|--|-------------|------------|
| Optimizer / scheduler | AdamW / cosine annealing | AdamW / cosine annealing |
| Max epochs | 300 | 100 |
| Batch size | 20 | 16 |
| Learning rate | 3e-4 | 1e-3 |
| Weight decay | 0.05 | 0.01 |
| Patch-level masking | 75% | — |
| Modality-level masking | 30% (complete only) | — |
| Prediction loss weight (λ) | 3 | — |
| LR / masking warmup (epochs) | 30 / 50 | — |
| LoRA rank / alpha / target | 32 / 64 / blocks 6,9,12 | 32 / 64 / blocks 6,9,12 |
| Early-stop patience | — | 20 |
| Seed | 42 | 42 |

---

## Data Format

### CSV

```csv
phase,ptid,visit,label,t1_path,pet_path,snp
ADNI2,002_S_5018,bl,AD,/path/to/t1.nii.gz,/path/to/pet.nii.gz,002_S_5018
ADNI2,003_S_4152,bl,CN,/path/to/t1.nii.gz,,003_S_4152
```

- `t1_path`, `pet_path`: absolute NIfTI paths. Leave blank / NaN if missing.
- `snp`: subject ID → matched against the SNP `.pt` file.
- `label`: AD, CN (or pMCI, sMCI).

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

| Script | Best checkpoint | Additional outputs |
|--------|-----------------|--------------------|
| `scripts/pretrain.py` | `best_auc_stage2_supcon.pt`, `best_acc_stage2_supcon.pt` | `latest_stage2_supcon.pt`, `last_stage2_supcon.pt`, `test_result.json` |
| `scripts/finetune.py` | `best_auc_stage3.pt`, `best_acc_stage3.pt` | `last_stage3.pt`, `test_result.json` |

Common payload: `{"epoch", "model", "optim", "args", ...}`. Finetuning checkpoints add a `classifier` state_dict and `val_auc`/`val_acc`; pretraining checkpoints add linear-probe metadata (`best_auc`, `best_acc`, `probe_auc`, `probe_acc`).

`test_result.json` (finetuning) reports per-selection metrics:

```json
{
  "best_auc": {"test_loss": 0.0, "test_acc": 0.0, "test_auc": 0.0,
               "test_bacc": 0.0, "test_sen": 0.0, "test_spe": 0.0, "test_f1": 0.0, "best_epoch": 0},
  "best_acc": {"...": 0.0}
}
```
