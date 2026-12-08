# scripts/train_stage2_multimodal_supervised.py
# -*- coding: utf-8 -*-
"""
Stage 2 Supervised Multimodal Training
=======================================

SSL(contrastive + reconstruction) + Classification을 동시에 학습.
기존 train_stage2_multimodal.py(SSL 전용)에 classification branch를 추가한 버전.

Classifier position:
  - encoder_cls:  encoder 12층 CLS token (B,3,D) → VarLenTransformerClassifier → logits
                  (projection 이전의 풍부한 768-dim 표현을 사용, classification과 contrastive가
                   서로 다른 space에서 최적화되므로 gradient 충돌 최소화)
  - mae_encoder:  CLS token → MAE encoder(unmasked) → valid-modality mean pool → MLP → logits
                  (MAE encoder의 cross-modal attention을 거친 융합 표현 사용,
                   masking이 자연스러운 regularizer 역할)

총 Loss = contrastive_loss + recon_weight * recon_loss + cls_weight * cls_loss

Loss weighting 전략 (--loss-weighting):
  fixed   : (기본) --recon-weight, --cls-weight 값을 고정 사용.
  kendall : Kendall et al. (CVPR 2018) homoscedastic uncertainty.
            L = Σ [ exp(-s_i) * L_i + s_i ],  s_i = log(σ²_i) learnable.
            regularizer(s_i)가 내장되어 특정 loss 무시 방지.
  softplus: weight_i = softplus(λ_i), L = Σ weight_i * L_i + μ * Σ(1/weight_i).
            양수 제약 + inverse regularizer로 collapse 방지.

Usage:
  python train_stage2_multimodal_supervised.py \\
    --csv train.csv --val-csv val.csv \\
    --classifier-position encoder_cls --cls-weight 1.0 \\
    --snp-pt-path snp.pt --snp-lstm-ckpt lstm.pt \\
    --snp-dnabert-dir dnabert/ --snp-dnabert-config dnabert_config/ \\
    ...
"""

import gc
import json
import os
import argparse

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, SubsetRandomSampler
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score

from transformers import AutoTokenizer

from adclip.utils.seed import seed_everything
from adclip.utils.logger import setup_logger
from adclip.data.csv_dataset import MultiModalCSVDataset
from adclip.data.transforms import build_monai_transforms
from adclip.data.collate import build_collate_fn

from adclip.models.encoders import (
    ImageEncoderViT3D,
    ImageEncoderDistanceLoss3D,
    ImageEncoderBioMedCLIP2D,
    ImageEncoderDINOv2_2D,
    TextEncoderDNABERTLSTM,
)
from adclip.models.latent_mae import LatentMAE
from adclip.models.multimodal import MultiModalStage2Model
from adclip.models.heads import VarLenTransformerClassifier
from adclip.models.checkpoints import load_pretrained
from adclip.utils.lora import (
    replace_linear_with_lora,
    apply_lora_to_bert_layers,
    freeze_all_params,
)
from adclip.train.stage2_trainer import Stage2Trainer, dimwise_recon_loss
from adclip.utils.losses import asymmetric_info_nce_loss


# ═══════════════════════════════════════════════════════════════════
# Learnable Loss Weighting
# ═══════════════════════════════════════════════════════════════════

class KendallLossWeighter(nn.Module):
    """
    Kendall et al. (CVPR 2018) homoscedastic uncertainty weighting.
    각 task에 log-variance s_i를 학습:  L = Σ [ exp(-s_i) * L_i + s_i ]
    s_i → +∞ 이면 weight ↓ 이지만 regularizer s_i가 ↑ 하므로 완전 무시 불가.
    """

    def __init__(self, n_tasks: int = 3):
        super().__init__()
        # s = log(σ²), 초기값 0 → weight = exp(0) = 1, reg = 0
        self.log_var = nn.Parameter(torch.zeros(n_tasks))

    def forward(self, *losses: torch.Tensor) -> tuple:
        """
        반환: (total_loss, weights_tuple)
          weights_tuple: 각 task의 실효 weight (exp(-s_i)) — 로깅용
        """
        total = torch.tensor(0.0, device=self.log_var.device)
        weights = []
        for i, loss_i in enumerate(losses):
            precision = torch.exp(-self.log_var[i])
            total = total + precision * loss_i + self.log_var[i]
            weights.append(precision.item())
        return total, tuple(weights)


class SoftplusLossWeighter(nn.Module):
    """
    Softplus learnable weight: weight_i = softplus(λ_i).
    Inverse regularizer μ * Σ(1/weight_i) 로 weight collapse 방지.
    """

    def __init__(self, n_tasks: int = 3, reg_coeff: float = 0.01):
        super().__init__()
        # 초기 softplus(0) ≈ 0.693 → weight ≈ 0.7
        self.raw = nn.Parameter(torch.zeros(n_tasks))
        self.reg_coeff = reg_coeff

    def forward(self, *losses: torch.Tensor) -> tuple:
        total = torch.tensor(0.0, device=self.raw.device)
        reg = torch.tensor(0.0, device=self.raw.device)
        weights = []
        for i, loss_i in enumerate(losses):
            w = nn.functional.softplus(self.raw[i])
            total = total + w * loss_i
            reg = reg + 1.0 / (w + 1e-8)
            weights.append(w.item())
        total = total + self.reg_coeff * reg
        return total, tuple(weights)


# ═══════════════════════════════════════════════════════════════════
# Classifier Head (Option B 전용 MLP)
# ═══════════════════════════════════════════════════════════════════

class MLPClassifier(nn.Module):
    """mae_encoder position용 2-layer MLP classifier."""

    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int, drop: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ═══════════════════════════════════════════════════════════════════
# Decomposed Forward
# ═══════════════════════════════════════════════════════════════════

def supervised_forward(model, batch, input_mask=None, recon_branch="cls", patch_mask=None):
    """
    MultiModalStage2Model의 forward를 분해하여 cls_tokens를 항상 반환.

    반환:
      feats       : contrastive projection features dict
      cls_tokens  : (B, 3, D)  — 항상 반환 (분류에 사용)
      recon_tokens: (B, M, D)  — reconstruction target (cls: M=3, patch/slice: M=T)
      mae_pred    : (B, M, D) | None — MAE 복원 출력
    """
    return_slices = (recon_branch == "slice")
    t1_out = model.t1_encoder(batch["t1"], return_layers=model.hook_layers,
                               return_slices=return_slices)
    pet_out = model.pet_encoder(batch["pet"], return_layers=model.hook_layers,
                                 return_slices=return_slices)
    snp_out = (
        model.snp_encoder(batch["snp_input_ids"], batch["snp_attention_mask"],
                          return_layers=model.hook_layers)
        if model.use_snp else None
    )

    # ── contrastive projection features ──
    feats = {}
    for i, L in enumerate(model.hook_layers):
        feats[f"t1_L{L}"] = model.proj["t1"](t1_out.cls_feats[i])
        feats[f"pet_L{L}"] = model.proj["pet"](pet_out.cls_feats[i])
        if model.snp_contrastive:
            feats[f"snp_L{L}"] = model.proj["snp"](snp_out.cls_feats[i])

    # ── CLS tokens (항상 생성) ──
    idx_last = len(model.hook_layers) - 1
    cls_list = [t1_out.cls_feats[idx_last], pet_out.cls_feats[idx_last]]
    if model.use_snp:
        cls_list.append(snp_out.cls_feats[idx_last])
    cls_tokens = torch.stack(cls_list, dim=1)  # (B, 2or3, D)

    # ── MAE reconstruction ──
    # mask가 모두 None이면 MAE 건너뜀 (evaluate 시 clean feature만 필요)
    if model.latent_mae is None or (input_mask is None and patch_mask is None):
        return feats, cls_tokens, cls_tokens, None

    if recon_branch in ("patch", "slice"):
        if patch_mask is None:
            raise ValueError(f"patch_mask required for recon_branch='{recon_branch}'")

        B = t1_out.last_hidden.size(0)
        device = t1_out.last_hidden.device

        if recon_branch == "slice" and t1_out.last_hidden_slices is not None:
            D_t1  = t1_out.num_slices
            D_pet = pet_out.num_slices
            t1_patch  = t1_out.last_hidden_slices.reshape(B, D_t1 * t1_out.last_hidden_slices.size(1), -1)
            pet_patch = pet_out.last_hidden_slices.reshape(B, D_pet * pet_out.last_hidden_slices.size(1), -1)
        else:
            t1_patch  = t1_out.last_hidden[:, 1:, :]
            pet_patch = pet_out.last_hidden[:, 1:, :]

        tok_list = [t1_patch, pet_patch]
        id_list = [
            torch.zeros((B, t1_patch.size(1)), dtype=torch.long, device=device),
            torch.ones((B, pet_patch.size(1)), dtype=torch.long, device=device),
        ]
        if model.use_snp:
            snp_seq = snp_out.last_hidden
            tok_list.append(snp_seq)
            id_list.append(torch.full((B, snp_seq.size(1)), 2, dtype=torch.long, device=device))
        recon_tokens = torch.cat(tok_list, dim=1)
        mod_ids = torch.cat(id_list, dim=1)

        mae_pred = model.latent_mae(tokens=recon_tokens, mask=patch_mask, mod_ids=mod_ids)
        return feats, cls_tokens, recon_tokens, mae_pred

    # cls branch
    mae_pred = model.latent_mae(tokens=cls_tokens, mask=input_mask)
    return feats, cls_tokens, cls_tokens, mae_pred


# ═══════════════════════════════════════════════════════════════════
# Classification Helpers
# ═══════════════════════════════════════════════════════════════════

def classify_encoder_cls(classifier, cls_tokens, batch, use_snp=True):
    """Option A: encoder CLS (B, M, D) → VarLenTransformerClassifier → logits."""
    missing_list = [batch["missing_t1"], batch["missing_pet"]]
    if use_snp:
        missing_list.append(batch["missing_snp"])
    valid_mask = ~torch.stack(missing_list, dim=1)
    return classifier(cls_tokens, valid_mask)


def classify_mae_encoder(classifier, cls_tokens, mae, batch, use_snp=True):
    """Option B: CLS → MAE encoder (unmasked) → valid-modality mean pool → MLP → logits."""
    B, M, D = cls_tokens.shape
    device = cls_tokens.device

    mod_ids = torch.arange(M, device=device).unsqueeze(0).expand(B, M)
    x = cls_tokens + mae.mod_embed(mod_ids)

    missing_list = [batch["missing_t1"], batch["missing_pet"]]
    if use_snp:
        missing_list.append(batch["missing_snp"])
    real_missing = torch.stack(missing_list, dim=1).unsqueeze(-1).expand(B, M, D)
    x = torch.where(real_missing, mae.mask_embed.expand(B, M, D), x)

    enc_hidden = mae.encoder(x)

    valid_float = (~torch.stack(
        [batch["missing_t1"], batch["missing_pet"]] + ([batch["missing_snp"]] if use_snp else []),
        dim=1,
    )).float().unsqueeze(-1)
    denom = valid_float.sum(dim=1).clamp(min=1e-6)
    feat = (enc_hidden * valid_float).sum(dim=1) / denom

    return classifier(feat)


# ═══════════════════════════════════════════════════════════════════
# Evaluation
# ═══════════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate(model, classifier, cls_position, loader, criterion, device, amp):
    """분류 성능 평가. masking 없이 clean feature로 classification."""
    model.eval()
    classifier.eval()
    total_loss = 0.0
    all_probs, all_labels = [], []

    for batch in loader:
        for k, v in batch.items():
            if torch.is_tensor(v):
                batch[k] = v.to(device)

        with autocast(enabled=amp):
            # masking 없이 forward (clean features for classification)
            feats, cls_tokens, _, _ = supervised_forward(model, batch)

            if cls_position == "encoder_cls":
                logits = classify_encoder_cls(classifier, cls_tokens, batch, use_snp=model.use_snp)
            else:
                logits = classify_mae_encoder(classifier, cls_tokens, model.latent_mae, batch, use_snp=model.use_snp)

            y = batch["label"].float().unsqueeze(1)
            loss = criterion(logits, y)

        total_loss += loss.item()
        probs = torch.sigmoid(logits).cpu().numpy().ravel()
        labels = batch["label"].cpu().numpy().ravel()
        all_probs.append(probs)
        all_labels.append(labels)

    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    preds = (all_probs >= 0.5).astype(int)

    avg_loss = total_loss / max(1, len(loader))
    acc = accuracy_score(all_labels, preds)
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        auc = 0.0
    f1 = f1_score(all_labels, preds, zero_division=0)

    return avg_loss, acc, auc, f1


# ═══════════════════════════════════════════════════════════════════
# Args
# ═══════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        "Stage2 Supervised Multimodal Training",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ================================================================
    # [1] 데이터
    # ================================================================
    g = p.add_argument_group("Data")
    g.add_argument("--csv", type=str, required=True, help="학습 CSV")
    g.add_argument("--val-csv", type=str, default=None, help="검증 CSV. 미지정 시 검증 생략")
    g.add_argument("--test-csv", type=str, default=None, help="테스트 CSV. 학습 완료 후 best model 평가")
    g.add_argument("--t1-col", type=str, default="t1_path")
    g.add_argument("--pet-col", type=str, default="pet_path")
    g.add_argument("--snp-col", type=str, default="snp")
    g.add_argument("--label-col", type=str, default="label")
    g.add_argument("--snp-pt-path", type=str, default=None)
    g.add_argument("--snp-gene-list", type=str, default="",
                   help="임베딩할 gene 이름 목록(콤마 구분). 비우면 pt의 gene_order 전체 사용")

    g.add_argument("--img-size", type=int, nargs=3, default=None,
                   help="[deprecated] T1/PET 공통 img size. fallback용")
    g.add_argument("--t1-img-size", type=int, nargs=3, default=None)
    g.add_argument("--pet-img-size", type=int, nargs=3, default=None)
    g.add_argument("--batch-size", type=int, default=2)
    g.add_argument("--num-workers", type=int, default=8)

    # ================================================================
    # [2] 런타임
    # ================================================================
    g = p.add_argument_group("Runtime")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--device", type=str, default="cuda")
    g.add_argument("--gpu", type=int, default=0)
    g.add_argument("--amp", action="store_true")
    g.add_argument("--out-dir", type=str, default="./outputs_stage2_sup")
    g.add_argument("--log-dir", type=str, default="./runs_stage2_sup")

    # ================================================================
    # [3] 학습
    # ================================================================
    g = p.add_argument_group("Training")
    g.add_argument("--lr", type=float, default=1e-4)
    g.add_argument("--weight-decay", type=float, default=0.05)
    g.add_argument("--epochs", type=int, default=30)
    g.add_argument("--grad-clip", type=float, default=1.0)

    # ================================================================
    # [4] 모델/SSL (stage2 동일)
    # ================================================================
    g = p.add_argument_group("Model / SSL")
    g.add_argument("--hook-layers", type=int, nargs="+", default=[6, 9, 12])
    g.add_argument("--temperature", type=float, default=0.07)
    g.add_argument("--proj-dim", type=int, default=256)
    g.add_argument("--embed-dim", type=int, default=768,
                   help="Encoder output embedding dimension (ViT hidden size)")
    g.add_argument("--mae-depth", type=int, default=4,
                   help="[deprecated → --mae-enc-depth/--mae-dec-depth] 미지정 시 fallback")
    g.add_argument("--mae-enc-depth", type=int, default=None,
                   help="LatentMAE encoder depth. 미지정 시 --mae-depth 사용")
    g.add_argument("--mae-dec-depth", type=int, default=None,
                   help="LatentMAE decoder depth. 미지정 시 --mae-depth 사용")
    g.add_argument("--mae-heads", type=int, default=8, help="LatentMAE attention heads")

    # latent-MAE / masking
    g.add_argument("--latent-mask-ratio", type=float, default=0.3)
    g.add_argument("--synth-missing-prob", type=float, default=0.3)
    g.add_argument("--synth-missing-warmup-epochs", type=int, default=None)

    # LoRA
    g.add_argument("--lora-r", type=int, default=32)
    g.add_argument("--lora-alpha", type=int, default=64)
    g.add_argument("--lora-dropout", type=float, default=0.1)
    g.add_argument("--lora-target", type=str, default="hook", choices=["hook", "all"],
                   help="LoRA 삽입 범위: 'hook'=hook-layers만 (기본), 'all'=전체 12개 블록")
    g.add_argument("--freeze-encoder", type=str, nargs="+", default=[],
                   choices=["t1", "pet", "snp"])
    g.add_argument("--snp-contrastive", action="store_true")

    g.add_argument("--contrastive-weights", type=float, nargs="+", default=[0.01, 0.05, 0.1])
    g.add_argument("--recon-weight", type=float, default=1.0)
    g.add_argument("--no-recon", action="store_true",
                   help="LatentMAE를 생성하지 않고 contrastive + classification만 사용")
    g.add_argument("--detach-recon-target", action="store_true",
                   help="LatentMAE / CrossModalPatchMAE에서 reconstruction target에 stop-gradient 적용. "
                        "encoder gradient는 decoder input 경로로 유지되며, representation collapse 방지. "
                        "RawPixelMAE / PatchFeatureMAE는 이미 detach되어 있어 영향 없음. 기본 False(기존 동작).")
    g.add_argument("--no-snp", action="store_true",
                   help="SNP modality 완전 제거. 2-modality(T1+PET) 모델로 학습. SNP 관련 인자 불필요.")

    # mask schedule
    g.add_argument("--mask-start", type=float, default=0.50)
    g.add_argument("--mask-mid", type=float, default=0.75)
    g.add_argument("--mask-end", type=float, default=0.90)
    g.add_argument("--warmup-epochs", type=int, default=5)

    g.add_argument("--recon-branch", type=str, default="cls", choices=["cls", "patch", "slice", "raw"],
                   help="cls: CLS dimension-wise 복원. patch: averaged patch token-wise. "
                        "slice: per-slice(B*D) token-wise. raw: per-slice raw pixel 복원.")

    # ================================================================
    # [5] Encoder / Checkpoint
    # ================================================================
    g = p.add_argument_group("Encoder / Checkpoint")
    g.add_argument("--t1-ckpt", type=str, default=None)
    g.add_argument("--pet-ckpt", type=str, default=None)
    g.add_argument("--t1-encoder", type=str, default="distanceloss3d",
                   choices=["vit3d", "distanceloss3d", "biomedclip2d", "dinov2_2d"])
    g.add_argument("--t1-patch-size", "--t1-encoder-patch-size", dest="t1_patch_size",
                   type=int, nargs=3, default=[14, 14, 14])
    g.add_argument("--t1-apply-transform", action="store_true")
    g.add_argument("--t1-ckpt-which", type=str, default="auto", choices=["auto", "model_T", "model_S"])
    g.add_argument("--pet-encoder", type=str, default="biomedclip2d", choices=["vit3d", "biomedclip2d", "dinov2_2d"])
    g.add_argument("--pet-patch-size", type=int, nargs=3, default=[16, 16, 16])
    g.add_argument("--pet-apply-transform", action="store_true")
    g.add_argument("--biomedclip-model-name", type=str,
                   default="hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
    g.add_argument("--dinov2-model-name", type=str, default="facebook/dinov2-base",
                   help="DINOv2 HuggingFace model name (dinov2_2d encoder 사용 시)")

    # SNP
    g.add_argument("--snp-max-gene-len", type=int, default=128)
    g.add_argument("--snp-gene-chunk", type=int, default=32)
    g.add_argument("--snp-lstm-hidden-dim", type=int, default=120)
    g.add_argument("--snp-lstm-num-layers", type=int, default=1)
    g.add_argument("--snp-lstm-dropout", type=float, default=0.5)
    g.add_argument("--snp-lstm-ckpt", type=str, default=None)
    g.add_argument("--snp-dnabert-dir", type=str, default=None)
    g.add_argument("--snp-dnabert-config", type=str, default=None)
    g.add_argument("--snp-from-tf", action="store_true")
    g.add_argument("--snp-freeze-bert", action="store_true")

    # ================================================================
    # [6] Supervised Classification
    # ================================================================
    g = p.add_argument_group("Classification")
    g.add_argument(
        "--classifier-position", type=str, default="encoder_cls",
        choices=["encoder_cls", "mae_encoder"],
        help=(
            "encoder_cls: encoder 12층 CLS (B,3,D) → VarLenTransformerClassifier "
            "(projection 이전 풍부한 표현, gradient 충돌 최소화). "
            "mae_encoder: CLS → MAE encoder → mean pool → MLP "
            "(cross-modal fusion 후 표현, masking이 regularizer 역할). "
            "--no-recon과 mae_encoder는 호환되지 않음."
        ),
    )
    g.add_argument("--cls-weight", type=float, default=1.0,
                   help="classification loss 가중치")
    g.add_argument("--num-classes", type=int, default=1, help="binary=1")
    g.add_argument("--pos-weight", type=float, default=1.0,
                   help="BCEWithLogitsLoss pos_weight (클래스 불균형 대응)")
    g.add_argument("--cls-hidden-dim", type=int, default=256,
                   help="MLP classifier hidden dim (mae_encoder 전용)")
    g.add_argument("--cls-drop", type=float, default=0.1, help="classifier dropout")
    g.add_argument("--cls-depth", type=int, default=2,
                   help="VarLenTransformerClassifier depth (encoder_cls 전용)")
    g.add_argument("--cls-heads", type=int, default=4,
                   help="VarLenTransformerClassifier heads (encoder_cls 전용)")
    g.add_argument("--patience", type=int, default=10,
                   help="Early stopping patience (val-csv 미지정 시 비활성)")
    g.add_argument(
        "--loss-weighting", type=str, default="fixed",
        choices=["fixed", "kendall", "softplus"],
        help=(
            "loss weight 전략. "
            "fixed: --recon-weight, --cls-weight 고정 사용. "
            "kendall: Kendall (CVPR 2018) log-variance 기반 자동 학습, 고정 weight 무시. "
            "softplus: softplus(λ) 기반 자동 학습 + inverse regularizer, 고정 weight 무시."
        ),
    )
    g.add_argument("--softplus-reg", type=float, default=0.01,
                   help="softplus weighter의 inverse regularizer 계수 (softplus 전용)")

    # ================================================================
    # [7] Checkpoint / Visualization
    # ================================================================
    g = p.add_argument_group("Checkpoint / Vis")
    g.add_argument("--checkpoint-interval", type=int, default=50)
    g.add_argument("--resume", type=str, default=None,
                   help="이어 학습할 체크포인트 경로")
    g.add_argument("--vis-interval", type=int, default=10,
                   help="SSL visualization 주기 (0이면 비활성화)")
    g.add_argument("--grad-ckp", action="store_true",
                   help="encoder gradient checkpointing (메모리 절약)")

    args = p.parse_args()

    # ── defaults / validation ──
    args.t1_img_size = tuple(args.t1_img_size) if args.t1_img_size else (126, 126, 126)
    args.pet_img_size = tuple(args.pet_img_size) if args.pet_img_size else (128, 128, 128)
    args.t1_patch_size = tuple(args.t1_patch_size)
    args.pet_patch_size = tuple(args.pet_patch_size)

    if len(args.contrastive_weights) != len(args.hook_layers):
        raise ValueError(
            f"--contrastive-weights 길이({len(args.contrastive_weights)})가 "
            f"--hook-layers 길이({len(args.hook_layers)})와 다릅니다."
        )

    if args.no_recon and args.classifier_position == "mae_encoder":
        raise ValueError(
            "--no-recon과 --classifier-position mae_encoder는 호환되지 않습니다. "
            "mae_encoder 위치는 LatentMAE encoder가 필요합니다."
        )

    if not args.no_snp:
        for arg_name in ("snp_pt_path", "snp_lstm_ckpt", "snp_dnabert_dir", "snp_dnabert_config"):
            if getattr(args, arg_name) is None:
                raise ValueError(f"--{arg_name.replace('_', '-')} is required (or use --no-snp)")

    return args


# ═══════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════

def _parse_gene_list(arg: str):
    if arg is None:
        return []
    return [g.strip() for g in str(arg).split(",") if g.strip()]


def _resolve_gene_list(snp_gene_list_arg: str, snp_pt_path: str):
    gene_list = _parse_gene_list(snp_gene_list_arg)
    if gene_list:
        return gene_list
    if not snp_pt_path or not os.path.isfile(snp_pt_path):
        raise ValueError("--snp-gene-list가 비어 있고 --snp-pt-path도 없습니다.")
    obj = torch.load(snp_pt_path, map_location="cpu")
    gene_order = obj.get("gene_order", [])
    if not gene_order:
        raise ValueError("--snp-gene-list가 비어 있고 pt 파일에 gene_order도 없습니다.")
    return [str(g) for g in gene_order]


def _log_config(logger, args):
    cfg = vars(args).copy()
    for k, v in cfg.items():
        if isinstance(v, tuple):
            cfg[k] = list(v)
    lines = ["=" * 60, "  Stage2 Supervised Training Configuration", "=" * 60]
    for k, v in sorted(cfg.items()):
        lines.append(f"  {k:<35s} = {v}")
    lines.append("=" * 60)
    logger.info("\n" + "\n".join(lines))


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    logger = setup_logger(args.log_dir, name="stage2_sup")

    seed_everything(args.seed)
    _log_config(logger, args)

    if args.device == "cuda":
        torch.cuda.set_device(args.gpu)
        device = torch.device("cuda", args.gpu)
    else:
        device = torch.device("cpu")

    logger.info(
        f"T1 config | img_size={args.t1_img_size}, patch_size={args.t1_patch_size}, "
        f"encoder={args.t1_encoder}"
    )
    logger.info(
        f"PET config | img_size={args.pet_img_size}, patch_size={args.pet_patch_size}, "
        f"encoder={args.pet_encoder}"
    )
    logger.info(
        f"Classifier | position={args.classifier_position}, cls_weight={args.cls_weight}, "
        f"pos_weight={args.pos_weight}"
    )

    # ─────────────────────────────────────────
    # 데이터 로더
    # ─────────────────────────────────────────
    xform = build_monai_transforms(
        t1_img_size=args.t1_img_size,
        pet_img_size=args.pet_img_size,
        apply_t1_transform=args.t1_apply_transform,
        apply_pet_transform=args.pet_apply_transform,
    )

    snp_gene_list = [] if args.no_snp else _resolve_gene_list(args.snp_gene_list, args.snp_pt_path)
    num_genes = len(snp_gene_list)

    tokenizer = AutoTokenizer.from_pretrained(args.snp_dnabert_dir) if not args.no_snp else None
    collate_fn = build_collate_fn(
        tokenizer,
        max_gene_len=args.snp_max_gene_len,
        t1_img_size=args.t1_img_size,
        pet_img_size=args.pet_img_size,
        num_genes=num_genes,
    )

    def _make_dataset(csv_path):
        return MultiModalCSVDataset(
            csv_path=csv_path,
            t1_col=args.t1_col, pet_col=args.pet_col,
            snp_col=None if args.no_snp else args.snp_col,
            label_col=args.label_col,
            snp_pt_path=None if args.no_snp else args.snp_pt_path,
            snp_gene_list=snp_gene_list,
            transform=xform,
        )

    train_ds = _make_dataset(args.csv)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn,
    )

    # warmup 전용 loader: full-modal 샘플만
    full_modal_indices = train_ds.get_imaging_full_indices() if args.no_snp else train_ds.get_full_modal_indices()
    logger.info(
        f"Full-modal samples: {len(full_modal_indices)}/{len(train_ds)} "
        f"({100 * len(full_modal_indices) / len(train_ds):.1f}%)"
    )
    warmup_loader = DataLoader(
        train_ds, batch_size=args.batch_size,
        sampler=SubsetRandomSampler(full_modal_indices),
        num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn,
    )

    val_loader = None
    if args.val_csv:
        val_ds = _make_dataset(args.val_csv)
        val_loader = DataLoader(
            val_ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn,
        )

    test_loader = None
    if args.test_csv:
        test_ds = _make_dataset(args.test_csv)
        test_loader = DataLoader(
            test_ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn,
        )

    # ─────────────────────────────────────────
    # 모델 구성 (stage2와 동일)
    # ─────────────────────────────────────────
    if args.t1_encoder == "distanceloss3d":
        t1_enc = ImageEncoderDistanceLoss3D(
            img_size=args.t1_img_size, patch_size=args.t1_patch_size,
            ckpt_path=args.t1_ckpt, ckpt_which=args.t1_ckpt_which,
        )
    elif args.t1_encoder == "biomedclip2d":
        t1_enc = ImageEncoderBioMedCLIP2D(
            img_size=args.t1_img_size, model_name=args.biomedclip_model_name,
            ckpt_path=args.t1_ckpt, in_chans=1,
        )
    elif args.t1_encoder == "dinov2_2d":
        t1_enc = ImageEncoderDINOv2_2D(
            img_size=args.t1_img_size, model_name=args.dinov2_model_name,
            ckpt_path=args.t1_ckpt, in_chans=1,
        )
    else:
        t1_enc = ImageEncoderViT3D(img_size=args.t1_img_size, patch_size=args.t1_patch_size)

    if args.pet_encoder == "biomedclip2d":
        pet_enc = ImageEncoderBioMedCLIP2D(
            img_size=args.pet_img_size, model_name=args.biomedclip_model_name,
            ckpt_path=args.pet_ckpt, in_chans=1,
        )
    elif args.pet_encoder == "dinov2_2d":
        pet_enc = ImageEncoderDINOv2_2D(
            img_size=args.pet_img_size, model_name=args.dinov2_model_name,
            ckpt_path=args.pet_ckpt, in_chans=1,
        )
    else:
        pet_enc = ImageEncoderViT3D(
            img_size=args.pet_img_size, patch_size=args.pet_patch_size, in_chans=1,
        )

    snp_enc = None
    if not args.no_snp:
        snp_enc = TextEncoderDNABERTLSTM(
            bert_ckpt_dir=args.snp_dnabert_dir,
            bert_config_path=args.snp_dnabert_config,
            bert_from_tf=args.snp_from_tf,
            hidden_dim=args.snp_lstm_hidden_dim,
            n_layers=args.snp_lstm_num_layers,
            drop_prob=args.snp_lstm_dropout,
            out_dim=args.embed_dim,
            lstm_ckpt_path=args.snp_lstm_ckpt,
            freeze_bert=args.snp_freeze_bert,
            gene_chunk_size=args.snp_gene_chunk,
            num_genes=num_genes,
        )

    # pretrained 로드 (biomedclip2d/dinov2_2d는 ctor에서 ckpt를 로드하므로 건너뜀)
    if args.t1_encoder not in ("distanceloss3d", "biomedclip2d", "dinov2_2d"):
        load_pretrained(t1_enc, args.t1_ckpt, strict=False, key=None)
    if args.pet_encoder not in ("biomedclip2d", "dinov2_2d"):
        load_pretrained(pet_enc, args.pet_ckpt, strict=False, key=None)

    if args.grad_ckp:
        t1_enc.enable_grad_checkpointing()
        pet_enc.enable_grad_checkpointing()
        logger.info("Gradient checkpointing 활성화 (T1, PET encoder blocks)")

    # ── LoRA ──
    frozen_encs = set(args.freeze_encoder)
    logger.info(f"완전 freeze encoder: {sorted(frozen_encs) if frozen_encs else '없음'}")

    freeze_all_params(t1_enc)
    freeze_all_params(pet_enc)

    # LoRA 삽입 대상 결정: hook-layers만 or 전체 블록
    if args.lora_target == "all":
        n_blocks = len(t1_enc.vit.blocks)
        lora_layers_1based = list(range(1, n_blocks + 1))
    else:
        lora_layers_1based = list(args.hook_layers)
    lora_indices = [L - 1 for L in lora_layers_1based]  # 0-based
    logger.info(f"LoRA target={args.lora_target} → 삽입 레이어(1-based): {lora_layers_1based}")

    for idx in lora_indices:
        if "t1" not in frozen_encs:
            replace_linear_with_lora(
                t1_enc.vit.blocks[idx],
                r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout,
            )
        if "pet" not in frozen_encs:
            replace_linear_with_lora(
                pet_enc.vit.blocks[idx],
                r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout,
            )

    if snp_enc is not None:
        freeze_all_params(snp_enc)
        if "snp" not in frozen_encs:
            apply_lora_to_bert_layers(
                snp_enc.model, layers_1based=lora_layers_1based,
                r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout,
            )

    latent_mae = None
    raw_pixel_mae = None
    if not args.no_recon:
        if args.recon_branch == "raw":
            from adclip.models.raw_pixel_mae import RawPixelMAE
            def _get_2d_ps(enc):
                if hasattr(enc, 'vit') and hasattr(enc.vit, 'patch_embed'):
                    ps = enc.vit.patch_embed.patch_size
                    return ps[0] if isinstance(ps, (tuple, list)) else int(ps)
                if hasattr(enc, 'patch_size_2d'):
                    return int(enc.patch_size_2d)
                raise ValueError(f"Cannot determine 2D patch size from {type(enc).__name__}")
            raw_pixel_mae = RawPixelMAE(
                dim=args.embed_dim, t1_patch_size=_get_2d_ps(t1_enc),
                pet_patch_size=_get_2d_ps(pet_enc), in_chans=1,
            )
            logger.info("RawPixelMAE 생성 (raw pixel reconstruction)")
        else:
            latent_mae = LatentMAE(
                dim=args.embed_dim,
                enc_depth=args.mae_enc_depth or args.mae_depth,
                dec_depth=args.mae_dec_depth or args.mae_depth,
                heads=args.mae_heads,
            )
    else:
        logger.info("--no-recon 모드: LatentMAE 없이 contrastive + classification만 사용")

    model = MultiModalStage2Model(
        t1_encoder=t1_enc, pet_encoder=pet_enc, snp_encoder=snp_enc,
        hook_layers=args.hook_layers, proj_dim=args.proj_dim,
        temperature=args.temperature, latent_mae=latent_mae,
        raw_pixel_mae=raw_pixel_mae,
        snp_contrastive=args.snp_contrastive,
        detach_recon_target=args.detach_recon_target,
    ).to(device)

    # ─────────────────────────────────────────
    # Classifier 생성
    # ─────────────────────────────────────────
    if args.classifier_position == "encoder_cls":
        classifier = VarLenTransformerClassifier(
            embed_dim=args.embed_dim, num_modalities=3, num_classes=args.num_classes,
            depth=args.cls_depth, num_heads=args.cls_heads, drop=args.cls_drop,
        ).to(device)
    else:  # mae_encoder
        classifier = MLPClassifier(
            in_dim=args.embed_dim, hidden_dim=args.cls_hidden_dim,
            num_classes=args.num_classes, drop=args.cls_drop,
        ).to(device)

    # ─────────────────────────────────────────
    # Loss Weighter
    # ─────────────────────────────────────────
    n_loss_tasks = 2 if args.no_recon else 3  # contrastive, [recon], classification
    if args.loss_weighting == "kendall":
        loss_weighter = KendallLossWeighter(n_tasks=n_loss_tasks).to(device)
        logger.info(f"Loss weighting: Kendall (log-variance, {n_loss_tasks} tasks) — 고정 weight 무시")
    elif args.loss_weighting == "softplus":
        loss_weighter = SoftplusLossWeighter(n_tasks=n_loss_tasks, reg_coeff=args.softplus_reg).to(device)
        logger.info(
            f"Loss weighting: Softplus (reg={args.softplus_reg}, {n_loss_tasks} tasks) — 고정 weight 무시"
        )
    else:
        loss_weighter = None
        logger.info(
            f"Loss weighting: fixed (recon_weight={args.recon_weight}, cls_weight={args.cls_weight})"
        )

    # ─────────────────────────────────────────
    # Optimizer: LoRA + projection + MAE + classifier + weighter
    # ─────────────────────────────────────────
    params = [p for p in model.parameters() if p.requires_grad]
    params += list(classifier.parameters())
    if loss_weighter is not None:
        params += list(loss_weighter.parameters())
    n_model_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_cls_params = sum(p.numel() for p in classifier.parameters())
    n_weighter_params = sum(p.numel() for p in loss_weighter.parameters()) if loss_weighter else 0
    logger.info(
        f"학습 파라미터 | model: {n_model_params:,}  classifier: {n_cls_params:,}  "
        f"weighter: {n_weighter_params:,}  total: {n_model_params + n_cls_params + n_weighter_params:,}"
    )

    optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs, eta_min=1e-6)

    # ─────────────────────────────────────────
    # Loss / Logging
    # ─────────────────────────────────────────
    pos_weight = torch.tensor([args.pos_weight], device=device)
    cls_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    scaler = GradScaler(enabled=args.amp)

    tb_dir = os.path.join(args.log_dir, "tb")
    writer = SummaryWriter(log_dir=tb_dir)
    logger.info(f"TensorBoard → {tb_dir}")

    # Stage2Trainer (mask 생성 유틸로만 사용)
    mask_helper = Stage2Trainer(
        logger=logger, device=device, amp=args.amp, grad_clip_norm=args.grad_clip,
        hook_layers=args.hook_layers, temperature=args.temperature,
        mask_start=args.mask_start, mask_mid=args.mask_mid, mask_end=args.mask_end,
        warmup_epochs=args.warmup_epochs, max_epochs=args.epochs,
        synth_missing_prob=args.synth_missing_prob,
        synth_missing_warmup_epochs=args.synth_missing_warmup_epochs,
        recon_branch=args.recon_branch,
        snp_contrastive=args.snp_contrastive,
        contrastive_weights=args.contrastive_weights,
        recon_weight=args.recon_weight,
        use_recon=not args.no_recon,
        vis_interval=args.vis_interval,
        writer=writer,
    )
    mask_helper.use_snp = not args.no_snp

    # ─────────────────────────────────────────
    # Resume
    # ─────────────────────────────────────────
    start_epoch = 0
    best_metric = -1.0  # val AUC 기준
    best_loss = float("inf")
    if args.resume:
        if not os.path.isfile(args.resume):
            raise FileNotFoundError(f"--resume 파일 없음: {args.resume}")
        ckpt = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        if "classifier" in ckpt:
            classifier.load_state_dict(ckpt["classifier"])
        if "loss_weighter" in ckpt and loss_weighter is not None:
            loss_weighter.load_state_dict(ckpt["loss_weighter"])
        optim.load_state_dict(ckpt["optim"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        best_metric = ckpt.get("best_metric", -1.0)
        best_loss = ckpt.get("best_loss", float("inf"))
        patience_counter = ckpt.get("patience_counter", 0)
        logger.info(
            f"[resume] epoch {ckpt['epoch']} 로드 → start_epoch={start_epoch}, "
            f"best_metric={best_metric:.4f}, best_loss={best_loss:.4f}"
        )
        del ckpt
        gc.collect()
        torch.cuda.empty_cache()

    def _build_ckpt(epoch, extra=None):
        """checkpoint dict를 구성하는 헬퍼."""
        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "classifier": classifier.state_dict(),
            "optim": optim.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_loss": best_loss,
            "best_metric": best_metric,
            "patience_counter": patience_counter,
            "global_step": global_step,
            "args": vars(args),
        }
        if loss_weighter is not None:
            ckpt["loss_weighter"] = loss_weighter.state_dict()
        if extra:
            ckpt.update(extra)
        return ckpt

    best_ckpt_path = os.path.join(args.out_dir, "best_stage2_sup.pt")
    latest_ckpt_path = os.path.join(args.out_dir, "latest_stage2_sup.pt")
    if not args.resume:
        patience_counter = 0
    global_step = start_epoch * len(train_loader)

    use_recon = not args.no_recon
    recon_branch = args.recon_branch
    D = args.embed_dim

    # ─────────────────────────────────────────
    # 학습 루프
    # ─────────────────────────────────────────
    for epoch in range(start_epoch, args.epochs):
        model.train()
        classifier.train()

        current_loader = warmup_loader if epoch < args.warmup_epochs else train_loader
        n_steps = len(current_loader)
        phase = "warmup" if epoch < args.warmup_epochs else "train "

        # patch mode용 토큰 수 (첫 배치에서 확정)
        _n_t1 = _n_pet = None

        total_loss = 0.0
        total_c_loss = 0.0
        total_r_loss = 0.0
        total_cls_loss = 0.0
        processed_steps = 0

        for step, batch in enumerate(current_loader):
            for k, v in batch.items():
                if torch.is_tensor(v):
                    batch[k] = v.to(device)

            B = batch["t1"].size(0)

            # --no-snp: dummy SNP fields 주입
            if args.no_snp:
                batch.setdefault("missing_snp", torch.zeros(B, dtype=torch.bool, device=device))
                batch.setdefault("snp_input_ids", torch.zeros(B, 0, dtype=torch.long, device=device))
                batch.setdefault("snp_attention_mask", torch.zeros(B, 0, dtype=torch.long, device=device))

            # ── mask 생성 ──
            if use_recon:
                if recon_branch == "raw":
                    t1_in, pet_in, t1_loss, pet_loss, synth_full, ratio = \
                        mask_helper._build_raw_token_masks(model, batch, epoch)
                elif recon_branch == "patch":
                    patch_input_mask, patch_loss_mask, synth_full, ratio = \
                        mask_helper._build_patch_masks(model, batch, epoch, D)
                    input_mask = patch_input_mask
                    loss_mask = patch_loss_mask
                    if _n_t1 is None:
                        _n_t1 = int(model.t1_encoder.vit.pos_embed.size(1) - 1)
                        _n_pet = int(model.pet_encoder.vit.pos_embed.size(1) - 1)
                elif recon_branch == "slice":
                    patch_input_mask, patch_loss_mask, synth_full, ratio, _n_t1, _n_pet = \
                        mask_helper._build_slice_masks(model, batch, epoch, D)
                    input_mask = patch_input_mask
                    loss_mask = patch_loss_mask
                else:
                    cls_input_mask, cls_loss_mask, synth_full, ratio = \
                        mask_helper._build_cls_masks(batch, epoch, D)
                    input_mask = cls_input_mask
                    loss_mask = cls_loss_mask
            else:
                ratio = 0.0

            with autocast(enabled=args.amp):
                # ── Forward ──
                if use_recon:
                    if recon_branch == "raw":
                        feats, cls_tokens, mae_output = model(
                            batch, recon_branch="raw",
                            t1_token_mask=t1_in, pet_token_mask=pet_in,
                        )
                        recon_tokens = cls_tokens  # placeholder for cls classification
                        mae_pred = None
                    elif recon_branch in ("patch", "slice"):
                        feats, cls_tokens, recon_tokens, mae_pred = supervised_forward(
                            model, batch, patch_mask=input_mask, recon_branch=recon_branch,
                        )
                    else:
                        feats, cls_tokens, recon_tokens, mae_pred = supervised_forward(
                            model, batch, input_mask=input_mask, recon_branch="cls",
                        )
                else:
                    feats, cls_tokens, _, _ = supervised_forward(model, batch)

                # ── Contrastive loss ──
                c_loss = torch.tensor(0.0, device=device)
                valid_t1 = ~batch["missing_t1"]
                valid_pet = ~batch["missing_pet"]
                n_pairs = 3 if args.snp_contrastive else 1

                for layer_idx, L in enumerate(args.hook_layers):
                    w = args.contrastive_weights[layer_idx]
                    z_t1 = feats[f"t1_L{L}"]
                    z_pet = feats[f"pet_L{L}"]
                    layer_c = asymmetric_info_nce_loss(
                        z_t1, z_pet, valid_t1, valid_pet, temperature=args.temperature,
                    )
                    if args.snp_contrastive:
                        valid_snp = ~batch["missing_snp"]
                        z_snp = feats[f"snp_L{L}"]
                        layer_c = layer_c + asymmetric_info_nce_loss(
                            z_t1, z_snp, valid_t1, valid_snp, temperature=args.temperature,
                        )
                        layer_c = layer_c + asymmetric_info_nce_loss(
                            z_pet, z_snp, valid_pet, valid_snp, temperature=args.temperature,
                        )
                    c_loss = c_loss + w * (layer_c / n_pairs)

                # ── Reconstruction loss ──
                if use_recon:
                    if recon_branch == "raw":
                        from adclip.train.stage2_trainer import patch_feature_recon_loss
                        r_t1 = patch_feature_recon_loss(mae_output["t1_pred"], mae_output["t1_target"], t1_loss)
                        r_pet = patch_feature_recon_loss(mae_output["pet_pred"], mae_output["pet_target"], pet_loss)
                        r_loss = 0.5 * (r_t1 + r_pet)
                    else:
                        r_loss = dimwise_recon_loss(mae_pred, recon_tokens, loss_mask)
                else:
                    r_loss = torch.tensor(0.0, device=device)

                # ── Classification loss ──
                if args.classifier_position == "encoder_cls":
                    logits = classify_encoder_cls(classifier, cls_tokens, batch, use_snp=model.use_snp)
                else:
                    logits = classify_mae_encoder(
                        classifier, cls_tokens, model.latent_mae, batch,
                        use_snp=model.use_snp,
                    )

                y = batch["label"].float().unsqueeze(1).to(device)
                cls_loss = cls_criterion(logits, y)

                # ── Total loss ──
                if loss_weighter is not None:
                    if use_recon:
                        loss, lw_vals = loss_weighter(c_loss, r_loss, cls_loss)
                    else:
                        loss, lw_vals = loss_weighter(c_loss, cls_loss)
                else:
                    loss = c_loss + args.recon_weight * r_loss + args.cls_weight * cls_loss
                    lw_vals = None

            # ── Backward ──
            optim.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            all_params = list(model.parameters()) + list(classifier.parameters())
            if loss_weighter is not None:
                all_params += list(loss_weighter.parameters())
            torch.nn.utils.clip_grad_norm_(all_params, args.grad_clip)
            scaler.step(optim)
            scaler.update()

            c_val = c_loss.item()
            r_val = r_loss.item()
            cls_val = cls_loss.item()
            l_val = loss.item()

            if not torch.isfinite(loss):
                logger.warning(
                    f"  NaN/Inf loss at E{epoch} step {step} "
                    f"(c={c_val:.4f} r={r_val:.4f} cls={cls_val:.4f}) — skipped"
                )
                optim.zero_grad(set_to_none=True)
                continue

            total_loss += l_val
            total_c_loss += c_val
            total_r_loss += r_val
            total_cls_loss += cls_val
            processed_steps += 1

            # ── TensorBoard (step) ──
            if writer is not None:
                writer.add_scalar("step/loss", l_val, global_step)
                writer.add_scalar("step/loss_c", c_val, global_step)
                writer.add_scalar("step/loss_r", r_val, global_step)
                writer.add_scalar("step/loss_cls", cls_val, global_step)
                writer.add_scalar("step/mask_ratio", ratio, global_step)
                if lw_vals is not None:
                    writer.add_scalar("step/lw_contrastive", lw_vals[0], global_step)
                    if use_recon:
                        writer.add_scalar("step/lw_recon", lw_vals[1], global_step)
                        writer.add_scalar("step/lw_cls", lw_vals[2], global_step)
                    else:
                        writer.add_scalar("step/lw_cls", lw_vals[1], global_step)
            global_step += 1

            if step % 20 == 0:
                lw_str = ""
                if lw_vals is not None:
                    if use_recon:
                        lw_str = f" | w=[{lw_vals[0]:.3f},{lw_vals[1]:.3f},{lw_vals[2]:.3f}]"
                    else:
                        lw_str = f" | w=[{lw_vals[0]:.3f},{lw_vals[1]:.3f}]"
                logger.info(
                    f"[{phase}] E{epoch:>3d} | {step:>4d}/{n_steps} | "
                    f"loss {l_val:.4f}  c {c_val:.4f}  r {r_val:.4f}  cls {cls_val:.4f} | "
                    f"mask {ratio:.3f}{lw_str}"
                )

        scheduler.step()

        # ── Epoch 집계 ──
        avg_loss = total_loss / max(1, processed_steps)
        avg_c = total_c_loss / max(1, processed_steps)
        avg_r = total_r_loss / max(1, processed_steps)
        avg_cls = total_cls_loss / max(1, processed_steps)

        if writer is not None:
            writer.add_scalar("epoch/loss", avg_loss, epoch)
            writer.add_scalar("epoch/loss_c", avg_c, epoch)
            writer.add_scalar("epoch/loss_r", avg_r, epoch)
            writer.add_scalar("epoch/loss_cls", avg_cls, epoch)
            writer.add_scalar("epoch/lr", optim.param_groups[0]["lr"], epoch)

        logger.info(
            f"{'─' * 60}\n"
            f"  Epoch {epoch:>3d}/{args.epochs}  "
            f"avg_loss={avg_loss:.4f}  c={avg_c:.4f}  r={avg_r:.4f}  cls={avg_cls:.4f}\n"
            f"{'─' * 60}"
        )

        # ── Validation ──
        if val_loader is not None:
            val_loss, val_acc, val_auc, val_f1 = evaluate(
                model, classifier, args.classifier_position,
                val_loader, cls_criterion, device, args.amp,
            )
            if writer is not None:
                writer.add_scalar("val/loss", val_loss, epoch)
                writer.add_scalar("val/acc", val_acc, epoch)
                writer.add_scalar("val/auc", val_auc, epoch)
                writer.add_scalar("val/f1", val_f1, epoch)

            logger.info(
                f"  [val] loss={val_loss:.4f}  acc={val_acc:.4f}  "
                f"auc={val_auc:.4f}  f1={val_f1:.4f}"
            )

            # best 기준: val AUC
            if val_auc > best_metric:
                best_metric = val_auc
                patience_counter = 0
                torch.save(
                    _build_ckpt(epoch, {"val_auc": val_auc, "val_acc": val_acc}),
                    best_ckpt_path,
                )
                logger.info(f"  [best] val_auc={val_auc:.4f} → {best_ckpt_path}")
                if writer is not None:
                    writer.add_scalar("epoch/best_val_auc", best_metric, epoch)
            else:
                patience_counter += 1
                if patience_counter >= args.patience:
                    logger.info(
                        f"  Early stopping at epoch {epoch} "
                        f"(patience={args.patience}, best_auc={best_metric:.4f})"
                    )
                    break
        else:
            # val 없으면 train loss 기준
            if avg_loss < best_loss:
                best_loss = avg_loss
                torch.save(_build_ckpt(epoch), best_ckpt_path)
                logger.info(f"  [best] loss={best_loss:.4f} → {best_ckpt_path}")

        # ── Interval checkpoint ──
        is_last = (epoch == args.epochs - 1)
        if args.checkpoint_interval > 0 and ((epoch + 1) % args.checkpoint_interval == 0 or is_last):
            ckpt_path = os.path.join(args.out_dir, f"stage2_sup_epoch{epoch:03d}.pt")
            torch.save(_build_ckpt(epoch), ckpt_path)
            logger.info(f"  ckpt → {ckpt_path}")

        # ── Latest checkpoint (매 epoch 덮어쓰기) ──
        torch.save(_build_ckpt(epoch), latest_ckpt_path)

        # ── SSL Visualization (Stage2Trainer 재사용) ──
        if args.vis_interval > 0 and (epoch % args.vis_interval == 0 or is_last):
            mask_helper.visualize_epoch(model, current_loader, epoch, out_dir=args.out_dir)

        gc.collect()
        torch.cuda.empty_cache()
        writer.flush()

    # ─────────────────────────────────────────
    # 마지막 checkpoint
    # ─────────────────────────────────────────
    last_path = os.path.join(args.out_dir, "last_stage2_sup.pt")
    torch.save(_build_ckpt(epoch), last_path)
    logger.info(f"Last checkpoint → {last_path}")

    if val_loader is not None:
        logger.info(f"Best val_auc={best_metric:.4f}")

    # ─────────────────────────────────────────
    # Test set 평가
    # ─────────────────────────────────────────
    if test_loader is not None:
        if os.path.isfile(best_ckpt_path):
            best_state = torch.load(best_ckpt_path, map_location=device)
            model.load_state_dict(best_state["model"])
            classifier.load_state_dict(best_state["classifier"])
            logger.info(f"Test: best model (epoch={best_state.get('epoch', '?')}) 로드")
        else:
            logger.info("Test: best checkpoint 없음, 현재 모델 사용")

        test_loss, test_acc, test_auc, test_f1 = evaluate(
            model, classifier, args.classifier_position,
            test_loader, cls_criterion, device, args.amp,
        )
        logger.info(
            f"[TEST] loss={test_loss:.4f}  acc={test_acc:.4f}  "
            f"auc={test_auc:.4f}  f1={test_f1:.4f}"
        )

        result_path = os.path.join(args.out_dir, "test_result.json")
        with open(result_path, "w") as f:
            json.dump(
                {
                    "test_loss": test_loss,
                    "test_acc": test_acc,
                    "test_auc": test_auc,
                    "test_f1": test_f1,
                },
                f, indent=2,
            )
        logger.info(f"Test 결과 → {result_path}")

    writer.close()


if __name__ == "__main__":
    main()
