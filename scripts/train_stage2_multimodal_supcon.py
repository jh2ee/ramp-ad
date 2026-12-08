# scripts/train_stage2_multimodal_supcon.py
# -*- coding: utf-8 -*-
"""
Stage 2 Supervised Contrastive Multimodal Training
====================================================

SSL(contrastive + reconstruction) + Supervised Contrastive Learning.
마지막 hook layer에서 disease label 기반 supervised contrastive loss를 사용하여
동일 질환 클래스의 cross-modal representation을 가깝게 학습한다.

모든 hook layer: asymmetric InfoNCE (subject-level alignment)
마지막 hook layer: + SupCon (label-level clustering) 추가

Total Loss = contrastive_total + supcon_weight * supcon_loss + recon_weight * recon_loss
  contrastive_total = Σ contrastive_weights[i] * InfoNCE[i]   (전체 hook layers)
  supcon_loss = SupCon(last_hook_layer)                        (마지막 layer만)

Loss weighting 전략 (--loss-weighting):
  fixed   : contrastive_total + recon_weight * r_loss
  kendall : Kendall uncertainty weighting (2 tasks: contrastive_total, recon)
  softplus: Softplus weighting (2 tasks)

Validation: Linear probe (LogisticRegression)로 representation 품질 모니터링.
  → Early stopping 기준으로 사용.

Usage:
  python train_stage2_multimodal_supcon.py \\
    --csv train.csv --val-csv val.csv \\
    --snp-pt-path snp.pt --snp-lstm-ckpt lstm.pt \\
    --snp-dnabert-dir dnabert/ --snp-dnabert-config dnabert_config/ \\
    --hook-layers 6 9 12 --contrastive-weights 0.3 0.5 1.0 \\
    ...
"""

import gc
import json
import os
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, SubsetRandomSampler
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
from sklearn.linear_model import LogisticRegression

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
from adclip.models.checkpoints import load_pretrained
from adclip.utils.lora import (
    replace_linear_with_lora,
    apply_lora_to_bert_layers,
    freeze_all_params,
)
from adclip.train.stage2_trainer import Stage2Trainer, dimwise_recon_loss
from adclip.utils.losses import asymmetric_info_nce_loss, modality_identity_supcon_loss


# ═══════════════════════════════════════════════════════════════════
# Supervised Contrastive Loss (Khosla et al. 2020)
# ═══════════════════════════════════════════════════════════════════

def supervised_contrastive_loss(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    valid_a: torch.Tensor,
    valid_b: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.07,
    z_c: torch.Tensor = None,
    valid_c: torch.Tensor = None,
) -> torch.Tensor:
    """
    Cross-modal Supervised Contrastive Loss.

    모든 valid modality feature를 모아 하나의 SupCon batch로 구성.
    Positive: 동일 disease label을 가진 다른 샘플 (cross-modal 포함)
    Negative: 다른 disease label을 가진 샘플

    Args:
        z_a, z_b: (B, D) projected features for modality A, B
        valid_a, valid_b: (B,) bool — True if modality present
        labels: (B,) integer labels
        temperature: scaling factor
        z_c, valid_c: optional third modality (SNP)

    Returns:
        scalar loss (gradient-friendly 0.0 if insufficient samples)
    """
    feats_list = []
    labels_list = []

    if valid_a.any():
        feats_list.append(z_a[valid_a])
        labels_list.append(labels[valid_a])
    if valid_b.any():
        feats_list.append(z_b[valid_b])
        labels_list.append(labels[valid_b])
    if z_c is not None and valid_c is not None and valid_c.any():
        feats_list.append(z_c[valid_c])
        labels_list.append(labels[valid_c])

    if not feats_list:
        return (z_a.sum() + z_b.sum()) * 0.0

    features = torch.cat(feats_list, dim=0)   # (N, D)
    all_labels = torch.cat(labels_list, dim=0)  # (N,)
    N = features.size(0)

    if N < 2:
        return features.sum() * 0.0

    # L2 normalize
    features = F.normalize(features, dim=-1)

    # Cosine similarity matrix
    sim = (features @ features.t()) / temperature  # (N, N)

    # Positive mask: same label, excluding self
    label_eq = (all_labels.unsqueeze(0) == all_labels.unsqueeze(1)).float()  # (N, N)
    self_mask = torch.eye(N, device=features.device)
    positives = label_eq * (1.0 - self_mask)

    # Numerical stability
    logits_max, _ = sim.max(dim=1, keepdim=True)
    logits = sim - logits_max.detach()

    # Denominator: all except self
    exp_logits = torch.exp(logits) * (1.0 - self_mask)
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-8)

    # Mean of log-likelihood over positive pairs
    n_pos = positives.sum(dim=1)  # (N,)
    has_pos = (n_pos > 0)

    if not has_pos.any():
        return features.sum() * 0.0

    mean_log_prob = (positives * log_prob).sum(dim=1) / n_pos.clamp(min=1)
    loss = -mean_log_prob[has_pos].mean()

    return loss


# ═══════════════════════════════════════════════════════════════════
# Learnable Loss Weighting
# ═══════════════════════════════════════════════════════════════════

class KendallLossWeighter(nn.Module):
    """Kendall et al. (CVPR 2018) homoscedastic uncertainty weighting."""

    def __init__(self, n_tasks: int = 2):
        super().__init__()
        self.log_var = nn.Parameter(torch.zeros(n_tasks))

    def forward(self, *losses: torch.Tensor) -> tuple:
        total = torch.tensor(0.0, device=self.log_var.device)
        weights = []
        for i, loss_i in enumerate(losses):
            precision = torch.exp(-self.log_var[i])
            total = total + precision * loss_i + self.log_var[i]
            weights.append(precision.item())
        return total, tuple(weights)


class SoftplusLossWeighter(nn.Module):
    """Softplus learnable weight with inverse regularizer."""

    def __init__(self, n_tasks: int = 2, reg_coeff: float = 0.01):
        super().__init__()
        self.raw = nn.Parameter(torch.zeros(n_tasks))
        self.reg_coeff = reg_coeff

    def forward(self, *losses: torch.Tensor) -> tuple:
        total = torch.tensor(0.0, device=self.raw.device)
        reg = torch.tensor(0.0, device=self.raw.device)
        weights = []
        for i, loss_i in enumerate(losses):
            w = F.softplus(self.raw[i])
            total = total + w * loss_i
            reg = reg + 1.0 / (w + 1e-8)
            weights.append(w.item())
        total = total + self.reg_coeff * reg
        return total, tuple(weights)


# ═══════════════════════════════════════════════════════════════════
# Decomposed Forward
# ═══════════════════════════════════════════════════════════════════

def supcon_forward(model, batch, input_mask=None, recon_branch="cls", patch_mask=None):
    """
    MultiModalStage2Model의 forward를 분해하여 cls_tokens를 항상 반환.

    반환:
      feats       : contrastive projection features dict
      cls_tokens  : (B, 3, D) — 항상 반환
      recon_tokens: (B, M, D) — reconstruction target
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
    cls_tokens = torch.stack(cls_list, dim=1)

    # ── MAE reconstruction ──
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
# Linear Probe Evaluation
# ═══════════════════════════════════════════════════════════════════

@torch.no_grad()
def extract_features(model, loader, device, amp, hook_layers):
    """Extract pooled CLS features (768-dim) and labels from a loader."""
    model.eval()
    all_feats = []
    all_labels = []

    for batch in loader:
        for k, v in batch.items():
            if torch.is_tensor(v):
                batch[k] = v.to(device)

        with autocast(enabled=amp):
            _, cls_tokens, _, _ = supcon_forward(model, batch)

        # Pool valid modalities from last hook layer CLS tokens
        missing_list = [batch["missing_t1"], batch["missing_pet"]]
        if model.use_snp:
            missing_list.append(batch["missing_snp"])
        valid = ~torch.stack(missing_list, dim=1)
        valid_f = valid.float().unsqueeze(-1)
        pooled = (cls_tokens * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1e-6)  # (B, 768)

        all_feats.append(pooled.cpu().float().numpy())
        all_labels.append(batch["label"].cpu().numpy())

    return np.concatenate(all_feats), np.concatenate(all_labels)


def evaluate_linear_probe(model, train_loader, val_loader, device, amp, hook_layers):
    """
    Train linear probe on train features, evaluate on val features.
    Returns: (val_acc, val_auc, val_f1)
    """
    train_X, train_y = extract_features(model, train_loader, device, amp, hook_layers)
    val_X, val_y = extract_features(model, val_loader, device, amp, hook_layers)

    # Logistic Regression
    clf = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs")
    try:
        clf.fit(train_X, train_y)
    except Exception:
        return 0.0, 0.0, 0.0

    val_pred = clf.predict(val_X)
    try:
        val_prob = clf.predict_proba(val_X)[:, 1]
    except Exception:
        val_prob = val_pred.astype(float)

    acc = accuracy_score(val_y, val_pred)
    try:
        auc = roc_auc_score(val_y, val_prob)
    except ValueError:
        auc = 0.0
    f1 = f1_score(val_y, val_pred, zero_division=0)

    return acc, auc, f1


# ═══════════════════════════════════════════════════════════════════
# Args
# ═══════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        "Stage2 SupCon Multimodal Training",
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
    g.add_argument("--out-dir", type=str, default="./outputs_stage2_supcon")
    g.add_argument("--log-dir", type=str, default="./runs_stage2_supcon")

    # ================================================================
    # [3] 학습
    # ================================================================
    g = p.add_argument_group("Training")
    g.add_argument("--lr", type=float, default=1e-4)
    g.add_argument("--weight-decay", type=float, default=0.05)
    g.add_argument("--epochs", type=int, default=30)
    g.add_argument("--grad-clip", type=float, default=1.0)

    # ================================================================
    # [4] 모델/SSL
    # ================================================================
    g = p.add_argument_group("Model / SSL")
    g.add_argument("--hook-layers", type=int, nargs="+", default=[6, 9, 12])
    g.add_argument("--temperature", type=float, default=0.07)
    g.add_argument("--supcon-temperature", type=float, default=None,
                   help="SupCon 전용 temperature. 미지정 시 --temperature 사용")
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
    g.add_argument("--mae-type", type=str, default="latent", choices=["latent", "crossmodal"],
                   help="latent: LatentMAE (shared enc+dec). "
                        "crossmodal: CrossModalPatchMAE (shared enc + split dec + warmup masking).")
    g.add_argument("--mae-dec-heads", type=int, default=None,
                   help="CrossModalPatchMAE decoder heads (미지정 시 mae-heads)")
    g.add_argument("--mae-dec-mlp-ratio", type=float, default=None,
                   help="CrossModalPatchMAE decoder FFN ratio")
    g.add_argument("--shared-decoder", action="store_true",
                   help="CrossModalPatchMAE: T1/PET 동일 decoder (ablation)")
    g.add_argument("--mae-dec-pos-embed", action="store_true",
                   help="CrossModalPatchMAE: decoder 입력 전 sin/cos positional embedding 재주입. "
                        "기본 False(기존 0504 동작 유지). True로 켜면 vanilla MAE(He et al. 2022) 방식으로 "
                        "masked 위치에 명시적 위치 신호 제공.")
    # ── Decoder design ablation (A/B/C) ──
    g.add_argument("--decoder-context", type=str, default="own", choices=["own", "full"],
                   help="own=각 decoder가 자기 modality subsequence만 (A). "
                        "full=decoder가 전체 encoded 시퀀스를 봄 (B/C, MultiMAE/CAV-MAE style).")
    g.add_argument("--decoder-arch", type=str, default="split", choices=["split", "joint"],
                   help="split=T1/PET 별도 decoder (A/B). joint=단일 decoder + per-modality head (C).")
    g.add_argument("--dec-mod-embed", action="store_true",
                   help="decoder 입력에 modality embedding 재주입 (B/C 권장).")

    # latent-MAE / masking
    g.add_argument("--latent-mask-ratio", type=float, default=0.3)
    g.add_argument("--synth-missing-prob", type=float, default=0.3)
    g.add_argument("--synth-missing-warmup-epochs", type=int, default=None)

    # LoRA
    g.add_argument("--lora-r", type=int, default=32)
    g.add_argument("--lora-alpha", type=int, default=64)
    g.add_argument("--lora-dropout", type=float, default=0.1)
    g.add_argument("--lora-target", type=str, default="hook", choices=["hook", "all"],
                   help="LoRA 삽입 범위: 'hook'=hook-layers만, 'all'=전체 블록")
    g.add_argument("--freeze-encoder", type=str, nargs="+", default=[],
                   choices=["t1", "pet", "snp"])
    g.add_argument("--snp-contrastive", action="store_true")

    g.add_argument("--contrastive-weights", type=float, nargs="+", default=[0.01, 0.05, 0.1])
    g.add_argument("--inter-modal-cl-weight", type=float, default=0.0,
                   help="Inter-modal consistency CL (same modality → positive). "
                        "SupCon with modality identity as label. Applied per hook layer. "
                        "0 = disabled (default).")
    g.add_argument("--inter-modal-cl-temperature", type=float, default=0.07,
                   help="Temperature for inter-modal consistency CL (default: 0.07).")
    g.add_argument("--supcon-weight", type=float, default=1.0,
                   help="SupCon loss 가중치. 마지막 hook layer에서 적용")
    g.add_argument("--supcon-mode", type=str, default="add", choices=["add", "replace"],
                   help="add: 마지막 layer InfoNCE + SupCon 동시 적용. "
                        "replace: 마지막 layer SupCon만 (InfoNCE 제거)")
    g.add_argument("--recon-weight", type=float, default=1.0)
    g.add_argument("--no-recon", action="store_true",
                   help="LatentMAE를 생성하지 않고 contrastive + SupCon만 사용")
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
    # [6] Loss Weighting
    # ================================================================
    g = p.add_argument_group("Loss Weighting")
    g.add_argument("--patience", type=int, default=10,
                   help="Early stopping patience (val-csv 미지정 시 비활성)")
    g.add_argument(
        "--loss-weighting", type=str, default="fixed",
        choices=["fixed", "kendall", "softplus"],
        help=(
            "loss weight 전략. "
            "fixed: contrastive_total + recon_weight * r_loss. "
            "kendall: Kendall (CVPR 2018) 자동 학습 (2 tasks: contrastive, recon). "
            "softplus: softplus 기반 자동 학습 (2 tasks)."
        ),
    )
    g.add_argument("--softplus-reg", type=float, default=0.01,
                   help="softplus weighter의 inverse regularizer 계수")
    g.add_argument("--pos-weight", type=float, default=1.0,
                   help="SupCon label imbalance 보정 (현재 미사용, 향후 확장용)")

    # ================================================================
    # [7] Checkpoint / Visualization
    # ================================================================
    g = p.add_argument_group("Checkpoint / Vis")
    g.add_argument("--checkpoint-interval", type=int, default=50)
    g.add_argument("--resume", type=str, default=None,
                   help="이어 학습할 체크포인트 경로")
    g.add_argument("--vis-interval", type=int, default=10,
                   help="SSL visualization + linear probe 주기 (0이면 비활성화)")
    g.add_argument("--grad-ckp", action="store_true",
                   help="encoder gradient checkpointing (메모리 절약)")

    args = p.parse_args()

    # ── defaults / validation ──
    args.t1_img_size = tuple(args.t1_img_size) if args.t1_img_size else (126, 126, 126)
    args.pet_img_size = tuple(args.pet_img_size) if args.pet_img_size else (128, 128, 128)
    args.t1_patch_size = tuple(args.t1_patch_size)
    args.pet_patch_size = tuple(args.pet_patch_size)

    if args.supcon_temperature is None:
        args.supcon_temperature = args.temperature

    if len(args.contrastive_weights) != len(args.hook_layers):
        raise ValueError(
            f"--contrastive-weights 길이({len(args.contrastive_weights)})가 "
            f"--hook-layers 길이({len(args.hook_layers)})와 다릅니다."
        )

    if len(args.hook_layers) < 1:
        raise ValueError("--hook-layers에 최소 1개 layer가 필요합니다.")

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
    lines = ["=" * 60, "  Stage2 SupCon Training Configuration", "=" * 60]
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
    logger = setup_logger(args.log_dir, name="stage2_supcon")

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
        f"SupCon | last hook layer={args.hook_layers[-1]}, "
        f"temperature={args.supcon_temperature}, "
        f"supcon_weight={args.supcon_weight}"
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
        train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
        num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn,
    )

    # warmup 전용 loader: CrossModalMAE/no-snp → T1+PET만, 그 외 → 전체 모달리티
    if args.no_snp or args.mae_type == "crossmodal":
        full_modal_indices = train_ds.get_imaging_full_indices()
        logger.info(
            f"Imaging-full samples (T1+PET): {len(full_modal_indices)}/{len(train_ds)} "
            f"({100 * len(full_modal_indices) / len(train_ds):.1f}%)"
        )
    else:
        full_modal_indices = train_ds.get_full_modal_indices()
        logger.info(
            f"Full-modal samples (T1+PET+SNP): {len(full_modal_indices)}/{len(train_ds)} "
            f"({100 * len(full_modal_indices) / len(train_ds):.1f}%)"
        )
    warmup_loader = DataLoader(
        train_ds, batch_size=args.batch_size,
        sampler=SubsetRandomSampler(full_modal_indices), drop_last=True,
        num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn,
    )

    # linear probe용 loader (full-modal only, 순서 고정)
    probe_train_loader = DataLoader(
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
    # 모델 구성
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

    # pretrained 로드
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

    # LoRA 삽입 대상 결정
    if args.lora_target == "all":
        n_blocks = len(t1_enc.vit.blocks)
        lora_layers_1based = list(range(1, n_blocks + 1))
    else:
        lora_layers_1based = list(args.hook_layers)
    lora_indices = [L - 1 for L in lora_layers_1based]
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
    cross_modal_mae = None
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
        elif args.mae_type == "crossmodal":
            from adclip.models.cross_modal_mae import CrossModalPatchMAE
            num_mod = 2 if args.no_snp else 3
            cross_modal_mae = CrossModalPatchMAE(
                dim=args.embed_dim,
                enc_depth=args.mae_enc_depth or args.mae_depth,
                dec_depth=args.mae_dec_depth or args.mae_depth,
                heads=args.mae_heads,
                num_modalities=num_mod,
                dec_heads=args.mae_dec_heads,
                dec_mlp_ratio=args.mae_dec_mlp_ratio,
                shared_decoder=args.shared_decoder,
                use_dec_pos_embed=args.mae_dec_pos_embed,
                decoder_context=args.decoder_context,
                decoder_arch=args.decoder_arch,
                dec_mod_embed=args.dec_mod_embed,
            )
            logger.info(
                f"CrossModalPatchMAE 생성 | enc={args.mae_enc_depth or args.mae_depth}  "
                f"dec={args.mae_dec_depth or args.mae_depth}  mod={num_mod}  "
                f"dec_pos_embed={args.mae_dec_pos_embed}  "
                f"context={args.decoder_context}  arch={args.decoder_arch}  "
                f"dec_mod_embed={args.dec_mod_embed}"
            )
        else:
            latent_mae = LatentMAE(
                dim=args.embed_dim,
                enc_depth=args.mae_enc_depth or args.mae_depth,
                dec_depth=args.mae_dec_depth or args.mae_depth,
                heads=args.mae_heads,
            )
    else:
        logger.info("--no-recon 모드: contrastive + SupCon만 사용")

    model = MultiModalStage2Model(
        t1_encoder=t1_enc, pet_encoder=pet_enc, snp_encoder=snp_enc,
        hook_layers=args.hook_layers, proj_dim=args.proj_dim,
        temperature=args.temperature, latent_mae=latent_mae,
        raw_pixel_mae=raw_pixel_mae,
        cross_modal_mae=cross_modal_mae,
        snp_contrastive=args.snp_contrastive,
        detach_recon_target=args.detach_recon_target,
    ).to(device)

    # ─────────────────────────────────────────
    # Loss Weighter
    # ─────────────────────────────────────────
    use_recon = not args.no_recon
    if use_recon:
        n_loss_tasks = 2  # contrastive_total, recon
    else:
        n_loss_tasks = 0  # single loss → no weighter needed

    if use_recon and args.loss_weighting == "kendall":
        loss_weighter = KendallLossWeighter(n_tasks=n_loss_tasks).to(device)
        logger.info(f"Loss weighting: Kendall ({n_loss_tasks} tasks)")
    elif use_recon and args.loss_weighting == "softplus":
        loss_weighter = SoftplusLossWeighter(n_tasks=n_loss_tasks, reg_coeff=args.softplus_reg).to(device)
        logger.info(f"Loss weighting: Softplus (reg={args.softplus_reg}, {n_loss_tasks} tasks)")
    else:
        loss_weighter = None
        if use_recon:
            logger.info(f"Loss weighting: fixed (recon_weight={args.recon_weight})")
        else:
            logger.info("Loss weighting: not applicable (no-recon mode)")

    # ─────────────────────────────────────────
    # Optimizer
    # ─────────────────────────────────────────
    params = [p for p in model.parameters() if p.requires_grad]
    if loss_weighter is not None:
        params += list(loss_weighter.parameters())
    n_model_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_weighter_params = sum(p.numel() for p in loss_weighter.parameters()) if loss_weighter else 0
    logger.info(
        f"학습 파라미터 | model: {n_model_params:,}  "
        f"weighter: {n_weighter_params:,}  total: {n_model_params + n_weighter_params:,}"
    )

    optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs, eta_min=1e-6)

    # ─────────────────────────────────────────
    # Logging
    # ─────────────────────────────────────────
    scaler = GradScaler(enabled=args.amp)

    tb_dir = os.path.join(args.log_dir, "tb")
    writer = SummaryWriter(log_dir=tb_dir)
    logger.info(f"TensorBoard → {tb_dir}")

    # Stage2Trainer (mask 생성 + visualization 유틸)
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
        use_recon=use_recon,
        vis_interval=args.vis_interval,
        writer=writer,
    )
    mask_helper.use_snp = not args.no_snp

    # ─────────────────────────────────────────
    # Resume
    # ─────────────────────────────────────────
    start_epoch = 0
    best_loss = float("inf")
    if args.resume:
        if not os.path.isfile(args.resume):
            raise FileNotFoundError(f"--resume 파일 없음: {args.resume}")
        ckpt = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        if "loss_weighter" in ckpt and loss_weighter is not None:
            loss_weighter.load_state_dict(ckpt["loss_weighter"])
        optim.load_state_dict(ckpt["optim"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        best_auc = ckpt.get("best_auc", -1.0)
        best_acc = ckpt.get("best_acc", -1.0)
        best_loss = ckpt.get("best_loss", float("inf"))
        patience_counter = ckpt.get("patience_counter", 0)
        logger.info(
            f"[resume] epoch {ckpt['epoch']} 로드 → start_epoch={start_epoch}, "
            f"best_auc={best_auc:.4f}, best_acc={best_acc:.4f}, best_loss={best_loss:.4f}"
        )
        del ckpt
        gc.collect()
        torch.cuda.empty_cache()

    def _build_ckpt(epoch, extra=None):
        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optim": optim.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_loss": best_loss,
            "best_auc": best_auc,
            "best_acc": best_acc,
            "patience_counter": patience_counter,
            "global_step": global_step,
            "args": vars(args),
        }
        if loss_weighter is not None:
            ckpt["loss_weighter"] = loss_weighter.state_dict()
        if extra:
            ckpt.update(extra)
        return ckpt

    best_auc_ckpt_path = os.path.join(args.out_dir, "best_auc_stage2_supcon.pt")
    best_acc_ckpt_path = os.path.join(args.out_dir, "best_acc_stage2_supcon.pt")
    best_ckpt_path = os.path.join(args.out_dir, "best_loss_stage2_supcon.pt")
    latest_ckpt_path = os.path.join(args.out_dir, "latest_stage2_supcon.pt")
    if not args.resume:
        best_auc = -1.0
        best_acc = -1.0
        patience_counter = 0
    global_step = start_epoch * len(train_loader)

    recon_branch = args.recon_branch
    D = args.embed_dim

    # Hook layer 구분
    last_hook = args.hook_layers[-1]
    logger.info(
        f"SupCon mode={args.supcon_mode}  |  "
        f"InfoNCE layers: {args.hook_layers if args.supcon_mode == 'add' else args.hook_layers[:-1]}  |  "
        f"SupCon layer: {last_hook} (weight={args.supcon_weight})"
    )

    use_crossmodal_mae = (cross_modal_mae is not None)

    # ─────────────────────────────────────────
    # 학습 루프
    # ─────────────────────────────────────────
    for epoch in range(start_epoch, args.epochs):
        model.train()

        # CrossModalPatchMAE: warmup 동안 cross-modal attention 차단
        if use_crossmodal_mae:
            _cm = (epoch >= args.warmup_epochs)
            if hasattr(model, 'cross_modal_mae') and model.cross_modal_mae is not None:
                model.cross_modal_mae._cross_modal_flag = _cm
            mask_helper.cross_modal = _cm
            if epoch == args.warmup_epochs:
                logger.info("★ Cross-modal attention 활성화 (warmup 종료)")

        current_loader = warmup_loader if epoch < args.warmup_epochs else train_loader
        n_steps = len(current_loader)
        phase = "warmup" if epoch < args.warmup_epochs else "train "

        _n_t1 = _n_pet = None

        total_loss = 0.0
        total_c_loss = 0.0
        total_supcon_loss = 0.0
        total_r_loss = 0.0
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
                        recon_tokens = cls_tokens
                        mae_pred = None
                    elif use_crossmodal_mae:
                        # CrossModalPatchMAE: model.forward() 경유 (4-value return)
                        _cm = getattr(mask_helper, "cross_modal", True)
                        if recon_branch in ("patch", "slice"):
                            feats, recon_tokens, mae_pred, loss_mask = model(
                                batch, recon_branch=recon_branch,
                                patch_mask=input_mask, cross_modal=_cm,
                            )
                        else:
                            feats, recon_tokens, mae_pred, loss_mask = model(
                                batch, input_mask=input_mask,
                                recon_branch="cls", cross_modal=_cm,
                            )
                    elif recon_branch in ("patch", "slice"):
                        feats, cls_tokens, recon_tokens, mae_pred = supcon_forward(
                            model, batch, patch_mask=input_mask, recon_branch=recon_branch,
                        )
                    else:
                        feats, cls_tokens, recon_tokens, mae_pred = supcon_forward(
                            model, batch, input_mask=input_mask, recon_branch="cls",
                        )
                else:
                    feats, cls_tokens, _, _ = supcon_forward(model, batch)

                # ── Contrastive loss ──
                c_loss = torch.tensor(0.0, device=device)
                supcon_loss_val = torch.tensor(0.0, device=device)
                inter_modal_loss_val = torch.tensor(0.0, device=device)
                valid_t1 = ~batch["missing_t1"]
                valid_pet = ~batch["missing_pet"]
                if args.snp_contrastive:
                    _valid_snp_batch = ~batch["missing_snp"]
                labels = batch["label"]
                n_pairs = 3 if args.snp_contrastive else 1
                use_inter_modal = (args.inter_modal_cl_weight > 0)

                for layer_idx, L in enumerate(args.hook_layers):
                    w = args.contrastive_weights[layer_idx]
                    z_t1 = feats[f"t1_L{L}"]
                    z_pet = feats[f"pet_L{L}"]

                    # ── InfoNCE (subject-level alignment) ──
                    # replace 모드에서는 마지막 layer에 InfoNCE 생략
                    skip_infonce = (L == last_hook and args.supcon_mode == "replace")
                    if not skip_infonce:
                        layer_c = asymmetric_info_nce_loss(
                            z_t1, z_pet, valid_t1, valid_pet,
                            temperature=args.temperature,
                        )
                        if args.snp_contrastive:
                            valid_snp = ~batch["missing_snp"]
                            z_snp = feats[f"snp_L{L}"]
                            layer_c = layer_c + asymmetric_info_nce_loss(
                                z_t1, z_snp, valid_t1, valid_snp,
                                temperature=args.temperature,
                            )
                            layer_c = layer_c + asymmetric_info_nce_loss(
                                z_pet, z_snp, valid_pet, valid_snp,
                                temperature=args.temperature,
                            )
                        c_loss = c_loss + w * (layer_c / n_pairs)

                    # ── Inter-modal consistency CL (same modality → positive) ──
                    if use_inter_modal:
                        mod_feats = {"t1": (z_t1, valid_t1), "pet": (z_pet, valid_pet)}
                        if args.snp_contrastive:
                            mod_feats["snp"] = (feats[f"snp_L{L}"], _valid_snp_batch)
                        layer_inter = modality_identity_supcon_loss(
                            mod_feats,
                            temperature=args.inter_modal_cl_temperature,
                        )
                        inter_modal_loss_val = inter_modal_loss_val + args.inter_modal_cl_weight * layer_inter
                        c_loss = c_loss + args.inter_modal_cl_weight * layer_inter

                    # ── SupCon: 마지막 hook layer (label-level clustering) ──
                    if L == last_hook:
                        if args.snp_contrastive:
                            valid_snp = ~batch["missing_snp"]
                            z_snp = feats[f"snp_L{L}"]
                            layer_supcon = supervised_contrastive_loss(
                                z_t1, z_pet, valid_t1, valid_pet, labels,
                                temperature=args.supcon_temperature,
                                z_c=z_snp, valid_c=valid_snp,
                            )
                        else:
                            layer_supcon = supervised_contrastive_loss(
                                z_t1, z_pet, valid_t1, valid_pet, labels,
                                temperature=args.supcon_temperature,
                            )
                        supcon_loss_val = args.supcon_weight * layer_supcon
                        c_loss = c_loss + supcon_loss_val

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

                # ── Total loss ──
                if loss_weighter is not None:
                    loss, lw_vals = loss_weighter(c_loss, r_loss)
                else:
                    loss = c_loss + args.recon_weight * r_loss
                    lw_vals = None

            # ── Backward ──
            optim.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            all_params = list(model.parameters())
            if loss_weighter is not None:
                all_params += list(loss_weighter.parameters())
            torch.nn.utils.clip_grad_norm_(all_params, args.grad_clip)
            scaler.step(optim)
            scaler.update()

            c_val = c_loss.item()
            sc_val = supcon_loss_val.item()
            r_val = r_loss.item()
            l_val = loss.item()

            if not torch.isfinite(loss):
                logger.warning(
                    f"  NaN/Inf loss at E{epoch} step {step} "
                    f"(c={c_val:.4f} sc={sc_val:.4f} r={r_val:.4f}) — skipped"
                )
                optim.zero_grad(set_to_none=True)
                continue

            total_loss += l_val
            total_c_loss += c_val
            total_supcon_loss += sc_val
            total_r_loss += r_val
            processed_steps += 1

            # ── TensorBoard (step) ──
            if writer is not None:
                writer.add_scalar("step/loss", l_val, global_step)
                writer.add_scalar("step/loss_c", c_val, global_step)
                writer.add_scalar("step/loss_supcon", sc_val, global_step)
                writer.add_scalar("step/loss_r", r_val, global_step)
                writer.add_scalar("step/mask_ratio", ratio, global_step)
                if lw_vals is not None:
                    writer.add_scalar("step/lw_contrastive", lw_vals[0], global_step)
                    writer.add_scalar("step/lw_recon", lw_vals[1], global_step)
            global_step += 1

            if step % 20 == 0:
                lw_str = ""
                if lw_vals is not None:
                    lw_str = f" | w=[{lw_vals[0]:.3f},{lw_vals[1]:.3f}]"
                logger.info(
                    f"[{phase}] E{epoch:>3d} | {step:>4d}/{n_steps} | "
                    f"loss {l_val:.4f}  c {c_val:.4f}  sc {sc_val:.4f}  r {r_val:.4f} | "
                    f"mask {ratio:.3f}{lw_str}"
                )

        scheduler.step()

        # ── Epoch 집계 ──
        avg_loss = total_loss / max(1, processed_steps)
        avg_c = total_c_loss / max(1, processed_steps)
        avg_sc = total_supcon_loss / max(1, processed_steps)
        avg_r = total_r_loss / max(1, processed_steps)

        if writer is not None:
            writer.add_scalar("epoch/loss", avg_loss, epoch)
            writer.add_scalar("epoch/loss_c", avg_c, epoch)
            writer.add_scalar("epoch/loss_supcon", avg_sc, epoch)
            writer.add_scalar("epoch/loss_r", avg_r, epoch)
            writer.add_scalar("epoch/lr", optim.param_groups[0]["lr"], epoch)

        logger.info(
            f"{'─' * 60}\n"
            f"  Epoch {epoch:>3d}/{args.epochs}  "
            f"avg_loss={avg_loss:.4f}  c={avg_c:.4f}  sc={avg_sc:.4f}  r={avg_r:.4f}\n"
            f"{'─' * 60}"
        )

        # ── Linear Probe Evaluation ──
        do_eval = (
            val_loader is not None
            and args.vis_interval > 0
            and (epoch % args.vis_interval == 0 or epoch == args.epochs - 1)
        )
        if do_eval:
            probe_acc, probe_auc, probe_f1 = evaluate_linear_probe(
                model, probe_train_loader, val_loader, device, args.amp, args.hook_layers,
            )
            model.train()  # restore training mode

            if writer is not None:
                writer.add_scalar("val/probe_acc", probe_acc, epoch)
                writer.add_scalar("val/probe_auc", probe_auc, epoch)
                writer.add_scalar("val/probe_f1", probe_f1, epoch)

            logger.info(
                f"  [probe] acc={probe_acc:.4f}  auc={probe_auc:.4f}  f1={probe_f1:.4f}"
            )

            improved = False

            # best AUC checkpoint
            if probe_auc > best_auc:
                best_auc = probe_auc
                improved = True
                torch.save(
                    _build_ckpt(epoch, {"probe_auc": probe_auc, "probe_acc": probe_acc}),
                    best_auc_ckpt_path,
                )
                logger.info(f"  [best-auc] probe_auc={probe_auc:.4f} → {best_auc_ckpt_path}")
                if writer is not None:
                    writer.add_scalar("epoch/best_probe_auc", best_auc, epoch)

            # best ACC checkpoint
            if probe_acc > best_acc:
                best_acc = probe_acc
                improved = True
                torch.save(
                    _build_ckpt(epoch, {"probe_auc": probe_auc, "probe_acc": probe_acc}),
                    best_acc_ckpt_path,
                )
                logger.info(f"  [best-acc] probe_acc={probe_acc:.4f} → {best_acc_ckpt_path}")
                if writer is not None:
                    writer.add_scalar("epoch/best_probe_acc", best_acc, epoch)

            # early stopping: AUC 기준
            if improved:
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= args.patience:
                    logger.info(
                        f"  Early stopping at epoch {epoch} "
                        f"(patience={args.patience}, best_auc={best_auc:.4f}, best_acc={best_acc:.4f})"
                    )
                    break
        elif val_loader is None:
            # val 없으면 train loss 기준
            if avg_loss < best_loss:
                best_loss = avg_loss
                torch.save(_build_ckpt(epoch), best_ckpt_path)
                logger.info(f"  [best] loss={best_loss:.4f} → {best_ckpt_path}")

        # ── Interval checkpoint ──
        is_last = (epoch == args.epochs - 1)
        if args.checkpoint_interval > 0 and ((epoch + 1) % args.checkpoint_interval == 0 or is_last):
            ckpt_path = os.path.join(args.out_dir, f"stage2_supcon_epoch{epoch:03d}.pt")
            torch.save(_build_ckpt(epoch), ckpt_path)
            logger.info(f"  ckpt → {ckpt_path}")

        # ── Latest checkpoint (매 epoch 덮어쓰기) ──
        torch.save(_build_ckpt(epoch), latest_ckpt_path)

        # ── SSL Visualization ──
        if args.vis_interval > 0 and (epoch % args.vis_interval == 0 or is_last):
            mask_helper.visualize_epoch(model, current_loader, epoch, out_dir=args.out_dir)

        gc.collect()
        torch.cuda.empty_cache()
        writer.flush()

    # ─────────────────────────────────────────
    # 마지막 checkpoint
    # ─────────────────────────────────────────
    last_path = os.path.join(args.out_dir, "last_stage2_supcon.pt")
    torch.save(_build_ckpt(epoch), last_path)
    logger.info(f"Last checkpoint → {last_path}")

    if val_loader is not None:
        logger.info(f"Best probe_auc={best_auc:.4f}  Best probe_acc={best_acc:.4f}")

    # ─────────────────────────────────────────
    # Test set 평가 (linear probe)
    # ─────────────────────────────────────────
    if test_loader is not None:
        results = {}

        for ckpt_name, ckpt_path in [("best_auc", best_auc_ckpt_path), ("best_acc", best_acc_ckpt_path)]:
            if not os.path.isfile(ckpt_path):
                logger.info(f"Test: {ckpt_name} checkpoint 없음 — 건너뜀")
                continue

            best_state = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(best_state["model"])
            logger.info(f"Test [{ckpt_name}]: epoch={best_state.get('epoch', '?')} 로드")

            test_acc, test_auc, test_f1 = evaluate_linear_probe(
                model, probe_train_loader, test_loader, device, args.amp, args.hook_layers,
            )
            logger.info(
                f"[TEST-{ckpt_name}] acc={test_acc:.4f}  auc={test_auc:.4f}  f1={test_f1:.4f}"
            )
            results[ckpt_name] = {
                "test_acc": test_acc,
                "test_auc": test_auc,
                "test_f1": test_f1,
            }

        if results:
            result_path = os.path.join(args.out_dir, "test_result.json")
            with open(result_path, "w") as f:
                json.dump(results, f, indent=2)
            logger.info(f"Test 결과 → {result_path}")

    writer.close()


if __name__ == "__main__":
    main()
