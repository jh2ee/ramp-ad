# scripts/train_stage2_multimodal_patchmae.py
# -*- coding: utf-8 -*-
"""
Stage 2 PatchFeatureMAE Multimodal Training
============================================

Latent MAE 대신 모달리티별 독립 decoder로 encoder 중간 layer의
patch feature를 복원하는 Stage2 학습 스크립트.

기존 latent MAE 대비 차이:
  - 복원 target: final-layer CLS/patch → intermediate-layer patch features (target_layer)
  - decoder:     단일 shared LatentMAE → T1/PET 모달리티별 ModalityDecoder
  - masking:     dimension-wise mask → token-level mask (patch 단위)
  - SNP:         reconstruction target에서 제외, FiLM conditioning으로만 사용

Loss 구성:
  Total = contrastive_total
        + [supcon_weight × supcon_loss]   (--supcon-weight > 0 시)
        + recon_weight × (r_t1 + r_pet) / 2

기존 CLI 옵션 최대 유지 (supcon 스크립트와 동일 인터페이스).
새 옵션: --target-layer, --decoder-depth, --decoder-heads,
         --decoder-mlp-ratio, --snp-conditioning, --shared-decoder,
         --recon-branch {patch|slice}

Usage:
  python train_stage2_multimodal_patchmae.py \\
    --csv train.csv --val-csv val.csv \\
    --snp-pt-path snp.pt --snp-lstm-ckpt lstm.pt \\
    --snp-dnabert-dir dnabert/ --snp-dnabert-config config.json \\
    --hook-layers 6 9 12 --contrastive-weights 0.01 0.05 0.1 \\
    --target-layer 6 --decoder-depth 2 \\
    --recon-weight 1.0 --epochs 410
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
from adclip.models.patch_feature_mae import PatchFeatureMAE
from adclip.models.multimodal import MultiModalStage2Model
from adclip.models.checkpoints import load_pretrained
from adclip.utils.lora import (
    replace_linear_with_lora,
    apply_lora_to_bert_layers,
    freeze_all_params,
)
from adclip.train.stage2_patchmae_trainer import Stage2PatchMAETrainer, patch_feature_recon_loss
from adclip.utils.losses import asymmetric_info_nce_loss


# ═══════════════════════════════════════════════════════════════════
# Supervised Contrastive Loss (Khosla et al. 2020)
# supcon 스크립트와 동일 — SNP contrastive 옵션 포함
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
    feats_list, labels_list = [], []
    if valid_a.any():
        feats_list.append(z_a[valid_a]); labels_list.append(labels[valid_a])
    if valid_b.any():
        feats_list.append(z_b[valid_b]); labels_list.append(labels[valid_b])
    if z_c is not None and valid_c is not None and valid_c.any():
        feats_list.append(z_c[valid_c]); labels_list.append(labels[valid_c])

    if not feats_list:
        return (z_a.sum() + z_b.sum()) * 0.0

    features   = torch.cat(feats_list,  dim=0)
    all_labels = torch.cat(labels_list, dim=0)
    N = features.size(0)
    if N < 2:
        return features.sum() * 0.0

    features = F.normalize(features, dim=-1)
    sim = (features @ features.t()) / temperature  # (N, N)

    label_eq  = (all_labels.unsqueeze(0) == all_labels.unsqueeze(1)).float()
    self_mask = torch.eye(N, device=features.device)
    positives = label_eq * (1.0 - self_mask)

    logits_max, _ = sim.max(dim=1, keepdim=True)
    logits     = sim - logits_max.detach()
    exp_logits = torch.exp(logits) * (1.0 - self_mask)
    log_prob   = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-8)

    n_pos   = positives.sum(dim=1)
    has_pos = n_pos > 0
    if not has_pos.any():
        return features.sum() * 0.0

    mean_log_prob = (positives * log_prob).sum(dim=1) / n_pos.clamp(min=1)
    return -mean_log_prob[has_pos].mean()


# ═══════════════════════════════════════════════════════════════════
# Learnable Loss Weighting (supcon 스크립트와 동일)
# ═══════════════════════════════════════════════════════════════════

class KendallLossWeighter(nn.Module):
    def __init__(self, n_tasks: int = 2):
        super().__init__()
        self.log_var = nn.Parameter(torch.zeros(n_tasks))

    def forward(self, *losses):
        total = torch.tensor(0.0, device=self.log_var.device)
        weights = []
        for i, loss_i in enumerate(losses):
            precision = torch.exp(-self.log_var[i])
            total = total + precision * loss_i + self.log_var[i]
            weights.append(precision.item())
        return total, tuple(weights)


class SoftplusLossWeighter(nn.Module):
    def __init__(self, n_tasks: int = 2, reg_coeff: float = 0.01):
        super().__init__()
        self.raw = nn.Parameter(torch.zeros(n_tasks))
        self.reg_coeff = reg_coeff

    def forward(self, *losses):
        total = torch.tensor(0.0, device=self.raw.device)
        reg   = torch.tensor(0.0, device=self.raw.device)
        weights = []
        for i, loss_i in enumerate(losses):
            w    = F.softplus(self.raw[i])
            total = total + w * loss_i
            reg   = reg   + 1.0 / (w + 1e-8)
            weights.append(w.item())
        total = total + self.reg_coeff * reg
        return total, tuple(weights)


# ═══════════════════════════════════════════════════════════════════
# Linear Probe Evaluation
# ═══════════════════════════════════════════════════════════════════

@torch.no_grad()
def extract_features(model, loader, device, amp, hook_layers):
    """마스크 없이 model(batch) 호출 → CLS token pooling features."""
    model.eval()
    all_feats, all_labels = [], []

    for batch in loader:
        for k, v in batch.items():
            if torch.is_tensor(v):
                batch[k] = v.to(device)

        with autocast(enabled=amp):
            _, cls_tokens, _ = model(batch)  # (feats, cls_tokens, None)

        valid   = ~torch.stack(
            [batch["missing_t1"], batch["missing_pet"], batch["missing_snp"]], dim=1,
        )  # (B, 3)
        valid_f = valid.float().unsqueeze(-1)
        pooled  = (cls_tokens * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1e-6)

        all_feats.append(pooled.cpu().float().numpy())
        all_labels.append(batch["label"].cpu().numpy())

    return np.concatenate(all_feats), np.concatenate(all_labels)


def evaluate_linear_probe(model, train_loader, val_loader, device, amp, hook_layers):
    train_X, train_y = extract_features(model, train_loader, device, amp, hook_layers)
    val_X,   val_y   = extract_features(model, val_loader,   device, amp, hook_layers)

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
        "Stage2 PatchFeatureMAE Multimodal Training",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # [1] 데이터 ─────────────────────────────────────────────────────
    g = p.add_argument_group("Data")
    g.add_argument("--csv",      type=str, required=True)
    g.add_argument("--val-csv",  type=str, default=None)
    g.add_argument("--test-csv", type=str, default=None)
    g.add_argument("--t1-col",   type=str, default="t1_path")
    g.add_argument("--pet-col",  type=str, default="pet_path")
    g.add_argument("--snp-col",  type=str, default="snp")
    g.add_argument("--label-col",type=str, default="label")
    g.add_argument("--snp-pt-path",  type=str, default=None)
    g.add_argument("--snp-gene-list",type=str, default="",
                   help="임베딩할 gene 목록(콤마 구분). 비우면 pt의 gene_order 전체 사용")
    g.add_argument("--img-size",    type=int, nargs=3, default=None)
    g.add_argument("--t1-img-size", type=int, nargs=3, default=None)
    g.add_argument("--pet-img-size",type=int, nargs=3, default=None)
    g.add_argument("--batch-size",  type=int, default=2)
    g.add_argument("--num-workers", type=int, default=8)

    # [2] 런타임 ─────────────────────────────────────────────────────
    g = p.add_argument_group("Runtime")
    g.add_argument("--seed",    type=int, default=42)
    g.add_argument("--device",  type=str, default="cuda")
    g.add_argument("--gpu",     type=int, default=0)
    g.add_argument("--amp",     action="store_true")
    g.add_argument("--out-dir", type=str, default="./outputs_stage2_patchmae")
    g.add_argument("--log-dir", type=str, default="./runs_stage2_patchmae")

    # [3] 학습 ───────────────────────────────────────────────────────
    g = p.add_argument_group("Training")
    g.add_argument("--lr",           type=float, default=1e-4)
    g.add_argument("--weight-decay", type=float, default=0.05)
    g.add_argument("--epochs",       type=int,   default=410)
    g.add_argument("--grad-clip",    type=float, default=1.0)

    # [4] 모델/SSL ───────────────────────────────────────────────────
    g = p.add_argument_group("Model / SSL")
    g.add_argument("--hook-layers",  type=int,   nargs="+", default=[6, 9, 12])
    g.add_argument("--temperature",  type=float, default=0.07)
    g.add_argument("--proj-dim",     type=int,   default=256)
    g.add_argument("--embed-dim",    type=int,   default=768)

    # ── PatchFeatureMAE (신규) ──────────────────────────────────────
    g.add_argument("--target-layer",      type=int,   default=6,
                   help="복원 target으로 사용할 encoder layer (1-based, 기본 6)")
    g.add_argument("--decoder-depth",     type=int,   default=2,
                   help="ModalityDecoder transformer depth (기본 2 — 의도적으로 얕게)")
    g.add_argument("--decoder-heads",     type=int,   default=4,
                   help="ModalityDecoder attention heads")
    g.add_argument("--decoder-mlp-ratio", type=float, default=2.0,
                   help="ModalityDecoder FFN 비율")
    g.add_argument("--snp-conditioning",  action="store_true",
                   help="SNP CLS → FiLM conditioning on T1/PET decoder")
    g.add_argument("--shared-decoder",    action="store_true",
                   help="T1/PET 동일 decoder 사용 (ablation용, 기본은 modality-specific)")
    g.add_argument("--recon-branch",      type=str, default="patch",
                   choices=["patch", "slice", "raw"],
                   help="patch: slice 평균 후 averaged PatchFeatureMAE 복원 (기본). "
                        "slice: per-slice(B*D) 독립 복원 (2D encoder 전용, 메모리 D배 증가). "
                        "raw: per-slice raw pixel patch 복원 (2D encoder 전용).")
    g.add_argument("--per-patch-norm",   action="store_true", default=True,
                   help="raw 모드: per-patch normalization (MAE 논문 방식, 기본 True)")
    g.add_argument("--no-per-patch-norm", dest="per_patch_norm", action="store_false",
                   help="raw 모드: per-patch normalization 비활성화")

    # ── SupCon (optional, supcon 스크립트와 동일) ────────────────────
    g.add_argument("--supcon-weight",      type=float, default=0.0,
                   help="SupCon loss 가중치. 0이면 SupCon 비활성 (기본 0)")
    g.add_argument("--supcon-mode",        type=str,   default="add",
                   choices=["add", "replace"],
                   help="add: 마지막 layer InfoNCE+SupCon. replace: SupCon만")
    g.add_argument("--supcon-temperature", type=float, default=None)

    # ── Contrastive/Reconstruction ──────────────────────────────────
    g.add_argument("--contrastive-weights", type=float, nargs="+", default=[0.01, 0.05, 0.1])
    g.add_argument("--recon-weight",        type=float, default=1.0)
    g.add_argument("--no-recon",            action="store_true",
                   help="PatchFeatureMAE 비활성 — contrastive (+SupCon)만 학습")
    g.add_argument("--no-snp", action="store_true",
                   help="SNP modality 완전 제거. 2-modality(T1+PET) 모델로 학습. SNP 관련 인자 불필요.")
    g.add_argument("--snp-contrastive",     action="store_true")

    # ── Mask schedule ────────────────────────────────────────────────
    g.add_argument("--mask-start",              type=float, default=0.50)
    g.add_argument("--mask-mid",                type=float, default=0.75)
    g.add_argument("--mask-end",                type=float, default=0.90)
    g.add_argument("--warmup-epochs",           type=int,   default=5)
    g.add_argument("--synth-missing-prob",      type=float, default=0.3)
    g.add_argument("--synth-missing-warmup-epochs", type=int, default=None)

    # ── LoRA ─────────────────────────────────────────────────────────
    g.add_argument("--lora-r",       type=int,   default=32)
    g.add_argument("--lora-alpha",   type=int,   default=64)
    g.add_argument("--lora-dropout", type=float, default=0.1)
    g.add_argument("--lora-target",  type=str,   default="hook", choices=["hook", "all"])
    g.add_argument("--freeze-encoder", type=str, nargs="+", default=[],
                   choices=["t1", "pet", "snp"])
    g.add_argument("--latent-mask-ratio",        type=float, default=0.3)  # 하위 호환용

    # [5] Encoder / Checkpoint ───────────────────────────────────────
    g = p.add_argument_group("Encoder / Checkpoint")
    g.add_argument("--t1-encoder", type=str, default="distanceloss3d",
                   choices=["vit3d", "distanceloss3d", "biomedclip2d", "dinov2_2d"])
    g.add_argument("--t1-patch-size", "--t1-encoder-patch-size", dest="t1_patch_size",
                   type=int, nargs=3, default=[14, 14, 14])
    g.add_argument("--t1-ckpt",       type=str, default=None)
    g.add_argument("--t1-ckpt-which", type=str, default="auto",
                   choices=["auto", "model_T", "model_S"])
    g.add_argument("--t1-apply-transform", action="store_true")

    g.add_argument("--pet-encoder",   type=str, default="biomedclip2d",
                   choices=["vit3d", "biomedclip2d", "dinov2_2d"])
    g.add_argument("--pet-patch-size",type=int, nargs=3, default=[16, 16, 16])
    g.add_argument("--pet-ckpt",      type=str, default=None)
    g.add_argument("--pet-apply-transform", action="store_true")

    g.add_argument("--biomedclip-model-name", type=str,
                   default="hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
    g.add_argument("--dinov2-model-name", type=str, default="facebook/dinov2-base")

    g.add_argument("--snp-max-gene-len",    type=int,   default=128)
    g.add_argument("--snp-gene-chunk",      type=int,   default=32)
    g.add_argument("--snp-lstm-hidden-dim", type=int,   default=120)
    g.add_argument("--snp-lstm-num-layers", type=int,   default=1)
    g.add_argument("--snp-lstm-dropout",    type=float, default=0.5)
    g.add_argument("--snp-lstm-ckpt",       type=str,   default=None)
    g.add_argument("--snp-dnabert-dir",     type=str,   default=None)
    g.add_argument("--snp-dnabert-config",  type=str,   default=None)
    g.add_argument("--snp-from-tf",         action="store_true")
    g.add_argument("--snp-freeze-bert",     action="store_true")

    # [6] Loss Weighting ─────────────────────────────────────────────
    g = p.add_argument_group("Loss Weighting")
    g.add_argument("--loss-weighting", type=str, default="fixed",
                   choices=["fixed", "kendall", "softplus"])
    g.add_argument("--softplus-reg",   type=float, default=0.01)
    g.add_argument("--patience",       type=int,   default=10)

    # [7] Checkpoint / Vis ───────────────────────────────────────────
    g = p.add_argument_group("Checkpoint / Vis")
    g.add_argument("--checkpoint-interval", type=int, default=50)
    g.add_argument("--resume",              type=str, default=None)
    g.add_argument("--vis-interval",        type=int, default=10)
    g.add_argument("--grad-ckp",            action="store_true")

    args = p.parse_args()

    # ── validation / defaults ────────────────────────────────────────
    args.t1_img_size  = tuple(args.t1_img_size)  if args.t1_img_size  else (126, 126, 126)
    args.pet_img_size = tuple(args.pet_img_size) if args.pet_img_size else (128, 128, 128)
    args.t1_patch_size  = tuple(args.t1_patch_size)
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
    if args.target_layer < 1:
        raise ValueError("--target-layer는 1 이상이어야 합니다.")

    if not args.no_snp:
        for arg_name in ("snp_pt_path", "snp_lstm_ckpt", "snp_dnabert_dir", "snp_dnabert_config"):
            if getattr(args, arg_name) is None:
                raise ValueError(f"--{arg_name.replace('_', '-')} is required (or use --no-snp)")

    return args


# ═══════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════

def _parse_gene_list(arg: str):
    if not arg:
        return []
    return [g.strip() for g in str(arg).split(",") if g.strip()]


def _resolve_gene_list(snp_gene_list_arg: str, snp_pt_path: str):
    gene_list = _parse_gene_list(snp_gene_list_arg)
    if gene_list:
        return gene_list
    if not snp_pt_path or not os.path.isfile(snp_pt_path):
        raise ValueError("--snp-gene-list가 비어있고 --snp-pt-path도 없습니다.")
    obj = torch.load(snp_pt_path, map_location="cpu")
    gene_order = obj.get("gene_order", [])
    if not gene_order:
        raise ValueError("--snp-gene-list가 비어있고 pt에 gene_order도 없습니다.")
    return [str(g) for g in gene_order]


def _log_config(logger, args):
    cfg = vars(args).copy()
    for k, v in cfg.items():
        if isinstance(v, tuple):
            cfg[k] = list(v)
    lines = ["=" * 60, "  Stage2 PatchFeatureMAE Training Configuration", "=" * 60]
    for k, v in sorted(cfg.items()):
        lines.append(f"  {k:<40s} = {v}")
    lines.append("=" * 60)
    logger.info("\n" + "\n".join(lines))


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    logger = setup_logger(args.log_dir, name="stage2_patchmae")

    seed_everything(args.seed)
    _log_config(logger, args)

    if args.device == "cuda":
        torch.cuda.set_device(args.gpu)
        device = torch.device("cuda", args.gpu)
    else:
        device = torch.device("cpu")

    use_recon   = not args.no_recon
    use_supcon  = args.supcon_weight > 0.0
    last_hook   = args.hook_layers[-1]

    logger.info(
        f"PatchFeatureMAE | target_layer={args.target_layer}  "
        f"decoder_depth={args.decoder_depth}  heads={args.decoder_heads}  "
        f"snp_cond={args.snp_conditioning}  shared={args.shared_decoder}"
    )
    logger.info(
        f"SupCon | enabled={use_supcon}  mode={args.supcon_mode}  "
        f"weight={args.supcon_weight}  temp={args.supcon_temperature}"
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
    num_genes     = len(snp_gene_list)

    tokenizer  = AutoTokenizer.from_pretrained(args.snp_dnabert_dir) if not args.no_snp else None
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
            t1_col=args.t1_col,   pet_col=args.pet_col,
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

    full_modal_indices = train_ds.get_imaging_full_indices() if args.no_snp else train_ds.get_full_modal_indices()
    logger.info(
        f"Full-modal samples: {len(full_modal_indices)}/{len(train_ds)} "
        f"({100 * len(full_modal_indices) / len(train_ds):.1f}%)"
    )
    warmup_loader = DataLoader(
        train_ds, batch_size=args.batch_size,
        sampler=SubsetRandomSampler(full_modal_indices), drop_last=True,
        num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn,
    )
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
    # 인코더 구성 (supcon 스크립트와 동일)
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

    if args.t1_encoder not in ("distanceloss3d", "biomedclip2d", "dinov2_2d"):
        load_pretrained(t1_enc, args.t1_ckpt, strict=False, key=None)
    if args.pet_encoder not in ("biomedclip2d", "dinov2_2d"):
        load_pretrained(pet_enc, args.pet_ckpt, strict=False, key=None)

    if args.grad_ckp:
        t1_enc.enable_grad_checkpointing()
        pet_enc.enable_grad_checkpointing()
        logger.info("Gradient checkpointing 활성화")

    # ── LoRA 주입 ──
    frozen_encs = set(args.freeze_encoder)
    logger.info(f"완전 freeze encoder: {sorted(frozen_encs) if frozen_encs else '없음'}")

    freeze_all_params(t1_enc)
    freeze_all_params(pet_enc)

    if args.lora_target == "all":
        n_blocks = len(t1_enc.vit.blocks)
        lora_layers_1based = list(range(1, n_blocks + 1))
    else:
        lora_layers_1based = list(args.hook_layers)
    lora_indices = [L - 1 for L in lora_layers_1based]
    logger.info(f"LoRA target={args.lora_target} → 레이어(1-based): {lora_layers_1based}")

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

    # ── Reconstruction MAE 구성 ──
    patch_mae = None
    raw_mae = None
    if use_recon:
        if args.recon_branch == "raw":
            # 2D encoder patch size 자동 추출
            def _get_2d_patch_size(enc):
                if hasattr(enc, 'vit') and hasattr(enc.vit, 'patch_embed'):
                    ps = enc.vit.patch_embed.patch_size
                    return ps[0] if isinstance(ps, (tuple, list)) else int(ps)
                if hasattr(enc, 'patch_size_2d'):
                    return int(enc.patch_size_2d)
                raise ValueError(f"Cannot determine 2D patch size from {type(enc).__name__}")

            from adclip.models.raw_pixel_mae import RawPixelMAE
            t1_ps = _get_2d_patch_size(t1_enc)
            pet_ps = _get_2d_patch_size(pet_enc)
            raw_mae = RawPixelMAE(
                dim=args.embed_dim,
                t1_patch_size=t1_ps,
                pet_patch_size=pet_ps,
                in_chans=1,
                decoder_depth=args.decoder_depth,
                decoder_heads=args.decoder_heads,
                decoder_mlp_ratio=args.decoder_mlp_ratio,
                snp_conditioning=args.snp_conditioning,
                shared_decoder=args.shared_decoder,
                per_patch_norm=args.per_patch_norm,
            )
            logger.info(
                f"RawPixelMAE 생성 | t1_ps={t1_ps}  pet_ps={pet_ps}  "
                f"depth={args.decoder_depth}  heads={args.decoder_heads}  "
                f"per_patch_norm={args.per_patch_norm}"
            )
        else:
            patch_mae = PatchFeatureMAE(
                dim=args.embed_dim,
                decoder_depth=args.decoder_depth,
                decoder_heads=args.decoder_heads,
                decoder_mlp_ratio=args.decoder_mlp_ratio,
                snp_conditioning=args.snp_conditioning,
                shared_decoder=args.shared_decoder,
            )
            logger.info(
                f"PatchFeatureMAE 생성 | depth={args.decoder_depth}  heads={args.decoder_heads}  "
                f"mlp_ratio={args.decoder_mlp_ratio}  snp_cond={args.snp_conditioning}  "
                f"shared={args.shared_decoder}"
            )
    else:
        logger.info("--no-recon: reconstruction 없이 contrastive만 학습")

    model = MultiModalStage2Model(
        t1_encoder=t1_enc, pet_encoder=pet_enc, snp_encoder=snp_enc,
        hook_layers=args.hook_layers, proj_dim=args.proj_dim,
        temperature=args.temperature,
        latent_mae=None,
        patch_feature_mae=patch_mae,
        raw_pixel_mae=raw_mae,
        target_layer=args.target_layer,
        embed_dim=args.embed_dim,
        snp_contrastive=args.snp_contrastive,
    ).to(device)

    # ── Loss Weighter ──
    if use_recon and args.loss_weighting == "kendall":
        loss_weighter = KendallLossWeighter(n_tasks=2).to(device)
        logger.info("Loss weighting: Kendall (contrastive, recon)")
    elif use_recon and args.loss_weighting == "softplus":
        loss_weighter = SoftplusLossWeighter(n_tasks=2, reg_coeff=args.softplus_reg).to(device)
        logger.info(f"Loss weighting: Softplus (reg={args.softplus_reg})")
    else:
        loss_weighter = None
        if use_recon:
            logger.info(f"Loss weighting: fixed (recon_weight={args.recon_weight})")

    # ── Optimizer ──
    params = [p for p in model.parameters() if p.requires_grad]
    if loss_weighter is not None:
        params += list(loss_weighter.parameters())

    n_model_params    = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_weighter_params = sum(p.numel() for p in loss_weighter.parameters()) if loss_weighter else 0
    logger.info(
        f"학습 파라미터 | model: {n_model_params:,}  "
        f"weighter: {n_weighter_params:,}  total: {n_model_params + n_weighter_params:,}"
    )

    optim     = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs, eta_min=1e-6)
    scaler    = GradScaler(enabled=args.amp)

    # ── TensorBoard ──
    tb_dir = os.path.join(args.log_dir, "tb")
    writer = SummaryWriter(log_dir=tb_dir)
    logger.info(f"TensorBoard → {tb_dir}")

    # ── Mask helper (Stage2PatchMAETrainer) ──
    mask_helper = Stage2PatchMAETrainer(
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

    # ── Resume ──
    start_epoch = 0
    best_auc = -1.0
    best_acc = -1.0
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
        best_auc  = ckpt.get("best_auc",  -1.0)
        best_acc  = ckpt.get("best_acc",  -1.0)
        best_loss = ckpt.get("best_loss", float("inf"))
        patience_counter = ckpt.get("patience_counter", 0)
        logger.info(
            f"[resume] epoch {ckpt['epoch']} 로드 → start_epoch={start_epoch}  "
            f"best_auc={best_auc:.4f}  best_acc={best_acc:.4f}"
        )
        del ckpt; gc.collect(); torch.cuda.empty_cache()

    def _build_ckpt(epoch, extra=None):
        ckpt = {
            "epoch": epoch, "model": model.state_dict(),
            "optim": optim.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_loss": best_loss, "best_auc": best_auc, "best_acc": best_acc,
            "patience_counter": patience_counter,
            "global_step": global_step,
            "args": vars(args),
        }
        if loss_weighter is not None:
            ckpt["loss_weighter"] = loss_weighter.state_dict()
        if extra:
            ckpt.update(extra)
        return ckpt

    best_loss_ckpt_path = os.path.join(args.out_dir, "best_loss_stage2_patchmae.pt")
    best_auc_ckpt_path  = os.path.join(args.out_dir, "best_auc_stage2_patchmae.pt")
    best_acc_ckpt_path  = os.path.join(args.out_dir, "best_acc_stage2_patchmae.pt")
    latest_ckpt_path    = os.path.join(args.out_dir, "latest_stage2_patchmae.pt")
    if not args.resume:
        patience_counter = 0
    global_step = start_epoch * len(train_loader)
    D = args.embed_dim

    # ──────────────────────────────────────────────────────────────────
    # 학습 루프
    # ──────────────────────────────────────────────────────────────────
    for epoch in range(start_epoch, args.epochs):
        model.train()

        current_loader = warmup_loader if epoch < args.warmup_epochs else train_loader
        n_steps = len(current_loader)
        phase   = "warmup" if epoch < args.warmup_epochs else "train "

        total_loss        = 0.0
        total_c_loss      = 0.0
        total_supcon_loss = 0.0
        total_r_t1        = 0.0
        total_r_pet       = 0.0
        total_r_loss      = 0.0
        processed_steps   = 0

        for step, batch in enumerate(current_loader):
            for k, v in batch.items():
                if torch.is_tensor(v):
                    batch[k] = v.to(device)

            # ── Mask 생성 ──────────────────────────────────────────────
            if use_recon:
                t1_in, pet_in, t1_loss_mask, pet_loss_mask, synth_full, ratio = \
                    mask_helper._build_token_masks(model, batch, epoch)
            else:
                t1_in = pet_in = t1_loss_mask = pet_loss_mask = None
                ratio = 0.0

            # ── Forward ────────────────────────────────────────────────
            with autocast(enabled=args.amp):
                if use_recon:
                    feats, cls_tokens, mae_output = model(
                        batch,
                        recon_branch=args.recon_branch,
                        t1_token_mask=t1_in,
                        pet_token_mask=pet_in,
                    )
                    # mae_output: dict with t1_pred, pet_pred, t1_target, pet_target
                else:
                    feats, cls_tokens, _ = model(batch)
                    mae_output = None

                # ── Contrastive loss ───────────────────────────────────
                c_loss          = torch.tensor(0.0, device=device)
                supcon_loss_val = torch.tensor(0.0, device=device)
                valid_t1  = ~batch["missing_t1"]
                valid_pet = ~batch["missing_pet"]
                labels    = batch["label"]
                n_pairs   = 3 if args.snp_contrastive else 1

                for layer_idx, L in enumerate(args.hook_layers):
                    w    = args.contrastive_weights[layer_idx]
                    z_t1 = feats[f"t1_L{L}"]
                    z_pet= feats[f"pet_L{L}"]

                    # InfoNCE
                    skip_infonce = (L == last_hook and use_supcon
                                    and args.supcon_mode == "replace")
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

                    # SupCon (마지막 hook layer)
                    if use_supcon and L == last_hook:
                        if args.snp_contrastive:
                            valid_snp = ~batch["missing_snp"]
                            z_snp     = feats[f"snp_L{L}"]
                            sc = supervised_contrastive_loss(
                                z_t1, z_pet, valid_t1, valid_pet, labels,
                                temperature=args.supcon_temperature,
                                z_c=z_snp, valid_c=valid_snp,
                            )
                        else:
                            sc = supervised_contrastive_loss(
                                z_t1, z_pet, valid_t1, valid_pet, labels,
                                temperature=args.supcon_temperature,
                            )
                        supcon_loss_val = args.supcon_weight * sc
                        c_loss = c_loss + supcon_loss_val

                # ── Reconstruction loss ────────────────────────────────
                if use_recon and mae_output is not None:
                    # slice 모드: _build_token_masks()가 이미 (B*D, N) 마스크를 반환하므로
                    # mae_output["t1_pred"/"t1_target"]과 shape이 일치. 별도 확장 불필요.
                    r_t1  = patch_feature_recon_loss(
                        mae_output["t1_pred"], mae_output["t1_target"], t1_loss_mask
                    )
                    r_pet = patch_feature_recon_loss(
                        mae_output["pet_pred"], mae_output["pet_target"], pet_loss_mask
                    )
                    r_loss = 0.5 * (r_t1 + r_pet)
                else:
                    r_t1 = r_pet = r_loss = torch.tensor(0.0, device=device)

                # ── Total loss ─────────────────────────────────────────
                if loss_weighter is not None:
                    loss, lw_vals = loss_weighter(c_loss, r_loss)
                else:
                    loss    = c_loss + args.recon_weight * r_loss
                    lw_vals = None

            # ── Backward ───────────────────────────────────────────────
            optim.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            all_params = list(model.parameters())
            if loss_weighter is not None:
                all_params += list(loss_weighter.parameters())
            torch.nn.utils.clip_grad_norm_(all_params, args.grad_clip)
            scaler.step(optim)
            scaler.update()

            c_val   = c_loss.item()
            sc_val  = supcon_loss_val.item()
            r_t1_v  = r_t1.item()  if torch.is_tensor(r_t1)  else float(r_t1)
            r_pet_v = r_pet.item() if torch.is_tensor(r_pet) else float(r_pet)
            r_val   = r_loss.item()if torch.is_tensor(r_loss)else float(r_loss)
            l_val   = loss.item()

            if not torch.isfinite(loss):
                logger.warning(
                    f"  NaN/Inf E{epoch} step {step} "
                    f"(c={c_val:.4f} sc={sc_val:.4f} r={r_val:.4f}) — skipped"
                )
                optim.zero_grad(set_to_none=True)
                continue

            total_loss        += l_val
            total_c_loss      += c_val
            total_supcon_loss += sc_val
            total_r_t1        += r_t1_v
            total_r_pet       += r_pet_v
            total_r_loss      += r_val
            processed_steps   += 1

            # ── TensorBoard (step) ─────────────────────────────────────
            if writer is not None:
                writer.add_scalar("step/loss",       l_val,  global_step)
                writer.add_scalar("step/loss_c",     c_val,  global_step)
                writer.add_scalar("step/loss_supcon",sc_val, global_step)
                writer.add_scalar("step/loss_r",     r_val,  global_step)
                writer.add_scalar("step/loss_r_t1",  r_t1_v, global_step)
                writer.add_scalar("step/loss_r_pet", r_pet_v,global_step)
                writer.add_scalar("step/mask_ratio", ratio,  global_step)
                if lw_vals is not None:
                    writer.add_scalar("step/lw_contrastive", lw_vals[0], global_step)
                    writer.add_scalar("step/lw_recon",       lw_vals[1], global_step)
            global_step += 1

            if step % 20 == 0:
                lw_str = ""
                if lw_vals:
                    lw_str = f" | w=[{lw_vals[0]:.3f},{lw_vals[1]:.3f}]"
                logger.info(
                    f"[{phase}] E{epoch:>3d} | {step:>4d}/{n_steps} | "
                    f"loss {l_val:.4f}  c {c_val:.4f}  sc {sc_val:.4f}  "
                    f"r {r_val:.4f}(t1={r_t1_v:.4f} pet={r_pet_v:.4f}) | "
                    f"mask {ratio:.3f}{lw_str}"
                )

        scheduler.step()

        # ── Epoch 집계 ──────────────────────────────────────────────────
        ps = max(1, processed_steps)
        avg_loss = total_loss        / ps
        avg_c    = total_c_loss      / ps
        avg_sc   = total_supcon_loss / ps
        avg_r    = total_r_loss      / ps
        avg_r_t1 = total_r_t1        / ps
        avg_r_pet= total_r_pet       / ps

        if writer is not None:
            writer.add_scalar("epoch/loss",       avg_loss, epoch)
            writer.add_scalar("epoch/loss_c",     avg_c,    epoch)
            writer.add_scalar("epoch/loss_supcon",avg_sc,   epoch)
            writer.add_scalar("epoch/loss_r",     avg_r,    epoch)
            writer.add_scalar("epoch/loss_r_t1",  avg_r_t1, epoch)
            writer.add_scalar("epoch/loss_r_pet", avg_r_pet,epoch)
            writer.add_scalar("epoch/lr", optim.param_groups[0]["lr"], epoch)

        logger.info(
            f"{'─' * 60}\n"
            f"  Epoch {epoch:>3d}/{args.epochs}  loss={avg_loss:.4f}  "
            f"c={avg_c:.4f}  sc={avg_sc:.4f}  "
            f"r={avg_r:.4f}(t1={avg_r_t1:.4f} pet={avg_r_pet:.4f})\n"
            f"{'─' * 60}"
        )

        # ── Linear Probe 평가 ────────────────────────────────────────────
        do_eval = (
            val_loader is not None
            and args.vis_interval > 0
            and (epoch % args.vis_interval == 0 or epoch == args.epochs - 1)
        )
        if do_eval:
            probe_acc, probe_auc, probe_f1 = evaluate_linear_probe(
                model, probe_train_loader, val_loader, device, args.amp, args.hook_layers,
            )
            model.train()

            if writer is not None:
                writer.add_scalar("val/probe_acc", probe_acc, epoch)
                writer.add_scalar("val/probe_auc", probe_auc, epoch)
                writer.add_scalar("val/probe_f1",  probe_f1,  epoch)
            logger.info(
                f"  [probe] acc={probe_acc:.4f}  auc={probe_auc:.4f}  f1={probe_f1:.4f}"
            )

            improved = False
            if probe_auc > best_auc:
                best_auc = probe_auc; improved = True
                torch.save(
                    _build_ckpt(epoch, {"probe_auc": probe_auc, "probe_acc": probe_acc}),
                    best_auc_ckpt_path,
                )
                logger.info(f"  [best-auc] {probe_auc:.4f} → {best_auc_ckpt_path}")
                if writer is not None:
                    writer.add_scalar("epoch/best_probe_auc", best_auc, epoch)
            if probe_acc > best_acc:
                best_acc = probe_acc; improved = True
                torch.save(
                    _build_ckpt(epoch, {"probe_auc": probe_auc, "probe_acc": probe_acc}),
                    best_acc_ckpt_path,
                )
                logger.info(f"  [best-acc] {probe_acc:.4f} → {best_acc_ckpt_path}")
                if writer is not None:
                    writer.add_scalar("epoch/best_probe_acc", best_acc, epoch)

            if improved:
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= args.patience:
                    logger.info(
                        f"  Early stopping at epoch {epoch} "
                        f"(patience={args.patience}  best_auc={best_auc:.4f})"
                    )
                    break

        elif val_loader is None:
            if avg_loss < best_loss:
                best_loss = avg_loss
                torch.save(_build_ckpt(epoch), best_loss_ckpt_path)
                logger.info(f"  [best-loss] {best_loss:.4f} → {best_loss_ckpt_path}")

        # ── Interval checkpoint ─────────────────────────────────────────
        is_last = (epoch == args.epochs - 1)
        if args.checkpoint_interval > 0 and ((epoch + 1) % args.checkpoint_interval == 0 or is_last):
            ckpt_path = os.path.join(args.out_dir, f"stage2_patchmae_epoch{epoch:03d}.pt")
            torch.save(_build_ckpt(epoch), ckpt_path)
            logger.info(f"  ckpt → {ckpt_path}")

        # ── Latest checkpoint (매 epoch 덮어쓰기) ──
        torch.save(_build_ckpt(epoch), latest_ckpt_path)

        # ── SSL Visualization ───────────────────────────────────────────
        if args.vis_interval > 0 and (epoch % args.vis_interval == 0 or is_last):
            mask_helper.visualize_epoch(model, current_loader, epoch, out_dir=args.out_dir)

        gc.collect()
        torch.cuda.empty_cache()
        writer.flush()

    # ─────────────────────────────────────────
    # 마지막 checkpoint
    # ─────────────────────────────────────────
    last_path = os.path.join(args.out_dir, "last_stage2_patchmae.pt")
    torch.save(_build_ckpt(epoch), last_path)
    logger.info(f"Last checkpoint → {last_path}")

    if val_loader is not None:
        logger.info(f"Best probe_auc={best_auc:.4f}  Best probe_acc={best_acc:.4f}")

    # ─────────────────────────────────────────
    # Test set 평가 (linear probe)
    # ─────────────────────────────────────────
    if test_loader is not None:
        results = {}
        for ckpt_name, ckpt_path in [
            ("best_auc", best_auc_ckpt_path),
            ("best_acc", best_acc_ckpt_path),
        ]:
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
                "test_acc": test_acc, "test_auc": test_auc, "test_f1": test_f1,
            }

        if results:
            result_path = os.path.join(args.out_dir, "test_result.json")
            with open(result_path, "w") as f:
                json.dump(results, f, indent=2)
            logger.info(f"Test 결과 → {result_path}")

    writer.close()


if __name__ == "__main__":
    main()
