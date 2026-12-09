# scripts/train_fusion_baselines.py
# -*- coding: utf-8 -*-
"""
Incomplete-Multimodal Fusion Baselines (supervised AD vs CN)
============================================================

mmFormer / ShaSpec / Flex-MoE 세 가지 결측-모달 fusion 방법을,
**Stage2 fusion 학습 init 에 쓰던 것과 동일한 pretrained encoder**
(BioMedCLIP2D T1/PET + DNABERT-LSTM SNP) 위에 얹어 지도학습(이진분류) 한다.

공통 파이프라인
--------------
  backbone.encode(batch) → per-modality tokens/CLS/validity
     → fusion head(method) → logits + method별 aux loss
     → L = CE(logits, label) + Σ w·aux

지원 method
-----------
  --method mmformer : IntraFormer/InterFormer + MaskModal + deep supervision
  --method shaspec  : shared/specific + residual fusion + DCO/DAO + 결측 생성
  --method flexmoe  : missing-modality bank + Sparse-MoE(G/S-Router)

인코더/LoRA/SNP 옵션은 train_stage2_fusion.py 와 동일한 값을 쓰면 된다.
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
from itertools import combinations
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score,
    precision_score, recall_score, confusion_matrix,
)

from transformers import AutoTokenizer

from adclip.utils.seed import seed_everything
from adclip.utils.logger import setup_logger
from adclip.data.csv_dataset import MultiModalCSVDataset
from adclip.data.transforms import build_monai_transforms
from adclip.data.collate import build_collate_fn
from adclip.models.fusion_backbone import build_backbone, MODALITIES, NUM_MODALITIES
from adclip.models.fusion_mmformer import MMFormerClassifier
from adclip.models.fusion_shaspec import ShaSpecClassifier
from adclip.models.fusion_flexmoe import FlexMoEClassifier


# ═══════════════════════════════════════════════════════════════════
# Args
# ═══════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        "Incomplete-Multimodal Fusion Baselines",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    p.add_argument("--method", type=str, required=True,
                   choices=["mmformer", "shaspec", "flexmoe"])
    p.add_argument("--num-classes", type=int, default=2)
    p.add_argument("--fold", type=str, default=None, help="fold 태그(로깅용)")
    p.add_argument("--no-per-combo", action="store_true",
                   help="test 시 modality 조합별 inference 비활성화")

    # ── Data ──
    g = p.add_argument_group("Data")
    g.add_argument("--csv", type=str, required=True)
    g.add_argument("--val-csv", type=str, default=None)
    g.add_argument("--test-csv", type=str, default=None)
    g.add_argument("--t1-col", type=str, default="t1_path")
    g.add_argument("--pet-col", type=str, default="pet_path")
    g.add_argument("--snp-col", type=str, default="snp")
    g.add_argument("--label-col", type=str, default="label")
    g.add_argument("--t1-img-size", type=int, nargs=3, default=[128, 128, 128])
    g.add_argument("--pet-img-size", type=int, nargs=3, default=[128, 128, 128])
    g.add_argument("--batch-size", type=int, default=4)
    g.add_argument("--num-workers", type=int, default=8)
    g.add_argument("--full-modal-only", action="store_true",
                   help="T1+PET+SNP 모두 존재하는 샘플만 학습 (기본: missing 포함 전체)")

    # ── Runtime ──
    g = p.add_argument_group("Runtime")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--device", type=str, default="cuda")
    g.add_argument("--gpu", type=int, default=0)
    g.add_argument("--amp", action="store_true")
    g.add_argument("--grad-ckp", action="store_true")
    g.add_argument("--out-dir", type=str, default="./outputs_fusion_baseline")
    g.add_argument("--log-dir", type=str, default="./runs_fusion_baseline")

    # ── Training ──
    g = p.add_argument_group("Training")
    g.add_argument("--lr", type=float, default=1e-4)
    g.add_argument("--weight-decay", type=float, default=0.05)
    g.add_argument("--epochs", type=int, default=100)
    g.add_argument("--grad-clip", type=float, default=1.0)
    g.add_argument("--warmup-epochs", type=int, default=10,
                   help="flexmoe: 이 구간은 완전-모달 샘플만 사용(G-Router 일반화 단계)")
    g.add_argument("--patience", type=int, default=20)
    g.add_argument("--checkpoint-interval", type=int, default=0)
    g.add_argument("--eval-interval", type=int, default=1)
    g.add_argument("--balanced-ce", action="store_true",
                   help="train label 역빈도로 CE class weight 적용")
    g.add_argument("--synth-missing-prob", type=float, default=0.0,
                   help=">0 이면 완전-모달 샘플의 모달 1개를 확률적으로 drop (robustness)")
    g.add_argument("--resume", type=str, default=None)

    # ── Encoder / Checkpoint (train_stage2_fusion.py 와 동일) ──
    g = p.add_argument_group("Encoder")
    g.add_argument("--t1-encoder", type=str, default="biomedclip2d",
                   choices=["vit3d", "distanceloss3d", "biomedclip2d", "dinov2_2d"])
    g.add_argument("--pet-encoder", type=str, default="biomedclip2d",
                   choices=["vit3d", "biomedclip2d", "dinov2_2d"])
    g.add_argument("--t1-ckpt", type=str, default=None)
    g.add_argument("--pet-ckpt", type=str, default=None)
    g.add_argument("--t1-patch-size", type=int, nargs=3, default=[16, 16, 16])
    g.add_argument("--pet-patch-size", type=int, nargs=3, default=[16, 16, 16])
    g.add_argument("--t1-apply-transform", action="store_true")
    g.add_argument("--pet-apply-transform", action="store_true")
    g.add_argument("--t1-ckpt-which", type=str, default="auto",
                   choices=["auto", "model_T", "model_S"])
    g.add_argument("--biomedclip-model-name", type=str,
                   default="hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
    g.add_argument("--dinov2-model-name", type=str, default="facebook/dinov2-base")
    g.add_argument("--embed-dim", type=int, default=768)
    g.add_argument("--cls-layer", type=int, default=12)

    # ── LoRA ──
    g = p.add_argument_group("LoRA")
    g.add_argument("--lora-r", type=int, default=32)
    g.add_argument("--lora-alpha", type=int, default=64)
    g.add_argument("--lora-dropout", type=float, default=0.1)
    g.add_argument("--freeze-encoder", type=str, nargs="+", default=[],
                   choices=["t1", "pet", "snp"])

    # ── SNP (3-modal 필수) ──
    g = p.add_argument_group("SNP")
    g.add_argument("--snp-pt-path", type=str, required=True)
    g.add_argument("--snp-gene-list", type=str, default="")
    g.add_argument("--snp-max-gene-len", type=int, default=128)
    g.add_argument("--snp-gene-chunk", type=int, default=32)
    g.add_argument("--snp-lstm-hidden-dim", type=int, default=120)
    g.add_argument("--snp-lstm-num-layers", type=int, default=1)
    g.add_argument("--snp-lstm-dropout", type=float, default=0.5)
    g.add_argument("--snp-lstm-ckpt", type=str, required=True)
    g.add_argument("--snp-dnabert-dir", type=str, required=True)
    g.add_argument("--snp-dnabert-config", type=str, required=True)
    g.add_argument("--snp-from-tf", action="store_true")
    g.add_argument("--snp-freeze-bert", action="store_true")
    g.add_argument("--snp-lora", action="store_true")

    # ── Fusion head hyperparams ──
    g = p.add_argument_group("Fusion head")
    g.add_argument("--head-drop", type=float, default=0.1)
    g.add_argument("--head-heads", type=int, default=8)
    g.add_argument("--head-mlp-ratio", type=float, default=4.0)
    # mmformer (원문: dim512/mlp4096/heads8/depth1/dropout0.1)
    g.add_argument("--mm-depth", type=int, default=1,
                   help="IntraFormer/InterFormer Transformer depth (원문 1)")
    g.add_argument("--mm-aux-weight", type=float, default=1.0,
                   help="deep supervision(sep) 보조 loss 가중치 (원문 train.py: 1.0)")
    # shaspec
    g.add_argument("--sha-feat-dim", type=int, default=768)
    g.add_argument("--sha-dao-weight", type=float, default=0.1,  # α (BraTS)
                   help="distribution alignment(DAO) 가중치 α")
    g.add_argument("--sha-dco-weight", type=float, default=0.02,  # β (BraTS)
                   help="domain classification(DCO) 가중치 β")
    # flexmoe (원문 main.py 기본값)
    g.add_argument("--moe-hidden-dim", type=int, default=128)
    g.add_argument("--moe-num-patches", type=int, default=16)
    g.add_argument("--moe-experts", type=int, default=16)
    g.add_argument("--moe-topk", type=int, default=4)
    g.add_argument("--moe-layers", type=int, default=1)      # num_layers_fus
    g.add_argument("--moe-heads", type=int, default=4)
    g.add_argument("--moe-dropout", type=float, default=0.5)
    g.add_argument("--moe-aux-weight", type=float, default=0.01,
                   help="gate loss (CE + balance) 가중치 (원문 gate_loss_weight=1e-2)")

    args = p.parse_args()
    args.t1_img_size = tuple(args.t1_img_size)
    args.pet_img_size = tuple(args.pet_img_size)
    args.t1_patch_size = tuple(args.t1_patch_size)
    args.pet_patch_size = tuple(args.pet_patch_size)
    return args


# ═══════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════

def _resolve_gene_list(arg, snp_pt_path):
    genes = [g.strip() for g in str(arg).split(",") if g.strip()]
    if genes:
        return genes
    obj = torch.load(snp_pt_path, map_location="cpu")
    gene_order = obj.get("gene_order", [])
    if not gene_order:
        raise ValueError("--snp-gene-list 비어있고 pt 파일에 gene_order 없음")
    return [str(g) for g in gene_order]


def _log_config(logger, args):
    cfg = {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(args).items()}
    lines = ["=" * 60, f"  Fusion Baseline [{args.method}] Configuration", "=" * 60]
    for k, v in sorted(cfg.items()):
        lines.append(f"  {k:<28s} = {v}")
    lines.append("=" * 60)
    logger.info("\n" + "\n".join(lines))


def build_head(args):
    dim = args.embed_dim
    if args.method == "mmformer":
        # token_counts 는 backbone 에서 받아야 하므로 placeholder → main 에서 생성
        return None
    if args.method == "shaspec":
        return ShaSpecClassifier(
            dim=dim, modalities=MODALITIES, num_classes=args.num_classes,
            feat_dim=args.sha_feat_dim, drop=args.head_drop,
        )
    if args.method == "flexmoe":
        return FlexMoEClassifier(
            dim=dim, modalities=MODALITIES, num_classes=args.num_classes,
            hidden_dim=args.moe_hidden_dim, num_patches=args.moe_num_patches,
            num_experts=args.moe_experts, top_k=args.moe_topk,
            num_layers_fus=args.moe_layers, num_heads=args.moe_heads,
            dropout=args.moe_dropout,
        )
    raise ValueError(args.method)


def combine_aux(method, aux, args):
    """method별 aux dict → (weighted_scalar, logdict)."""
    total = None
    logd = {}
    if method == "mmformer":
        for k, v in aux.items():        # aux_t1, aux_pet, aux_snp
            logd[k] = float(v.detach())
            total = v if total is None else total + v
        w = args.mm_aux_weight
        total = (total * w) if total is not None else None
    elif method == "shaspec":
        if "dao" in aux:
            logd["dao"] = float(aux["dao"].detach())
            total = args.sha_dao_weight * aux["dao"]
        if "dco" in aux:
            logd["dco"] = float(aux["dco"].detach())
            term = args.sha_dco_weight * aux["dco"]
            total = term if total is None else total + term
    elif method == "flexmoe":
        logd["gate"] = float(aux["gate"].detach())
        total = args.moe_aux_weight * aux["gate"]
    return total, logd


def synth_drop(batch, prob, device):
    """완전-모달 샘플에서 모달 1개를 확률적으로 drop (missing 플래그만 조정)."""
    if prob <= 0:
        return
    miss = torch.stack([batch["missing_t1"], batch["missing_pet"], batch["missing_snp"]], dim=1)
    full = (~miss).all(dim=1)
    B = miss.size(0)
    do = (torch.rand(B, device=device) < prob) & full
    choice = torch.randint(0, NUM_MODALITIES, (B,), device=device)
    keys = ["missing_t1", "missing_pet", "missing_snp"]
    rows = torch.where(do)[0]
    for r in rows.tolist():
        batch[keys[choice[r]]][r] = True


@torch.no_grad()
def evaluate(model, loader, device, amp):
    model.eval()
    labels, probs = _collect_probs(model, loader, device, amp, keep=None)
    return compute_metrics(labels, probs)


METRIC_KEYS = ["acc", "auc", "f1", "precision", "recall", "specificity"]


def compute_metrics(labels, probs, thresh=0.5):
    """이진분류 6개 metric: acc, auc, f1, precision, recall(sensitivity), specificity."""
    labels = np.asarray(labels)
    probs = np.asarray(probs)
    preds = (probs >= thresh).astype(int)
    out = {}
    out["acc"] = float(accuracy_score(labels, preds))
    try:
        out["auc"] = float(roc_auc_score(labels, probs))
    except ValueError:
        out["auc"] = float("nan")
    out["f1"] = float(f1_score(labels, preds, zero_division=0))
    out["precision"] = float(precision_score(labels, preds, zero_division=0))
    out["recall"] = float(recall_score(labels, preds, zero_division=0))  # sensitivity
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    out["specificity"] = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    return out


@torch.no_grad()
def _collect_probs(model, loader, device, amp, keep=None):
    """
    keep: None=원래 결측 그대로. set(modalities)=해당 조합만 '관측'으로 두고
          나머지는 강제 결측 처리(modality 조합별 inference 용).
    """
    model.eval()
    probs, labels = [], []
    for batch in loader:
        for k, v in batch.items():
            if torch.is_tensor(v):
                batch[k] = v.to(device)
        if keep is not None:
            for m in MODALITIES:
                if m not in keep:
                    batch[f"missing_{m}"] = torch.ones_like(batch[f"missing_{m}"])
        with autocast(enabled=amp):
            logits, _ = model(batch, labels=None)
        probs.append(F.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
        labels.append(batch["label"].cpu().numpy())
    return np.concatenate(labels), np.concatenate(probs)


def all_modality_combos(modalities):
    """비어있지 않은 모든 modality 조합 (크기 1..M). 반환: list of (name, set)."""
    combos = []
    for r in range(1, len(modalities) + 1):
        for c in combinations(modalities, r):
            combos.append(("+".join(c), set(c)))
    return combos


@torch.no_grad()
def evaluate_per_combo(model, loader, device, amp, modalities):
    """각 modality 조합별로 강제 결측 inference → 6 metric dict 반환."""
    res = {}
    for name, keep in all_modality_combos(modalities):
        labels, probs = _collect_probs(model, loader, device, amp, keep=keep)
        res[name] = compute_metrics(labels, probs)
    return res


# ═══════════════════════════════════════════════════════════════════
# Full model wrapper
# ═══════════════════════════════════════════════════════════════════

class FusionBaselineModel(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, batch, labels=None):
        feats = self.backbone.encode(batch)
        return self.head(feats, labels=labels)


def build_model(args, num_genes, logger=None):
    """backbone(pretrained encoder + LoRA) + method별 fusion head → FusionBaselineModel.
    train / inference 공용."""
    backbone = build_backbone(args, num_genes=num_genes, logger=logger)
    if args.method == "mmformer":
        tc = backbone.token_counts()
        tc["snp"] = num_genes
        head = MMFormerClassifier(
            dim=args.embed_dim, modalities=MODALITIES, token_counts=tc,
            num_classes=args.num_classes, depth=args.mm_depth,
        )
    else:
        head = build_head(args)
    return FusionBaselineModel(backbone, head)


def build_data_components(args):
    """xform / gene_list / num_genes / tokenizer / collate_fn 구성 (train / inference 공용)."""
    xform = build_monai_transforms(
        t1_img_size=args.t1_img_size, pet_img_size=args.pet_img_size,
        apply_t1_transform=args.t1_apply_transform,
        apply_pet_transform=args.pet_apply_transform,
    )
    gene_list = _resolve_gene_list(args.snp_gene_list, args.snp_pt_path)
    num_genes = len(gene_list)
    tokenizer = AutoTokenizer.from_pretrained(args.snp_dnabert_dir)
    collate_fn = build_collate_fn(
        tokenizer=tokenizer, max_gene_len=args.snp_max_gene_len,
        t1_img_size=args.t1_img_size, pet_img_size=args.pet_img_size,
        num_genes=max(1, num_genes),
    )
    return xform, gene_list, num_genes, collate_fn


def make_dataset(args, csv_path, gene_list, xform):
    return MultiModalCSVDataset(
        csv_path=csv_path, t1_col=args.t1_col, pet_col=args.pet_col,
        snp_col=args.snp_col, label_col=args.label_col,
        snp_pt_path=args.snp_pt_path, snp_gene_list=gene_list, transform=xform,
    )


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    logger = setup_logger(args.log_dir, name=f"fusion_{args.method}")
    seed_everything(args.seed)
    _log_config(logger, args)

    if args.device == "cuda":
        torch.cuda.set_device(args.gpu)
        device = torch.device("cuda", args.gpu)
    else:
        device = torch.device("cpu")

    # ─── Data ───
    xform = build_monai_transforms(
        t1_img_size=args.t1_img_size, pet_img_size=args.pet_img_size,
        apply_t1_transform=args.t1_apply_transform,
        apply_pet_transform=args.pet_apply_transform,
    )
    gene_list = _resolve_gene_list(args.snp_gene_list, args.snp_pt_path)
    num_genes = len(gene_list)
    tokenizer = AutoTokenizer.from_pretrained(args.snp_dnabert_dir)
    logger.info(f"SNP num_genes={num_genes}")

    collate_fn = build_collate_fn(
        tokenizer=tokenizer, max_gene_len=args.snp_max_gene_len,
        t1_img_size=args.t1_img_size, pet_img_size=args.pet_img_size,
        num_genes=max(1, num_genes),
    )

    def _ds(csv_path):
        return MultiModalCSVDataset(
            csv_path=csv_path, t1_col=args.t1_col, pet_col=args.pet_col,
            snp_col=args.snp_col, label_col=args.label_col,
            snp_pt_path=args.snp_pt_path, snp_gene_list=gene_list, transform=xform,
        )

    train_ds = _ds(args.csv)
    full_idx = train_ds.get_full_modal_indices()        # T1+PET+SNP 모두 존재
    img_full_idx = train_ds.get_imaging_full_indices()  # T1+PET 존재
    logger.info(
        f"train={len(train_ds)}  full-3modal={len(full_idx)}  "
        f"imaging-full={len(img_full_idx)}"
    )
    # 완전-모달 warmup loader 는 3-modal full 우선, 너무 적으면 imaging-full fallback
    warm_idx = full_idx if len(full_idx) >= args.batch_size else img_full_idx
    if len(warm_idx) < args.batch_size:
        warm_idx = list(range(len(train_ds)))

    if args.full_modal_only:
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size,
            sampler=SubsetRandomSampler(warm_idx), drop_last=True,
            num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn,
        )
    else:
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
            num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn,
        )
    warmup_loader = DataLoader(
        train_ds, batch_size=args.batch_size,
        sampler=SubsetRandomSampler(warm_idx), drop_last=True,
        num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn,
    )

    val_loader = None
    if args.val_csv:
        val_loader = DataLoader(
            _ds(args.val_csv), batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn,
        )
    test_loader = None
    if args.test_csv:
        test_loader = DataLoader(
            _ds(args.test_csv), batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn,
        )

    # ─── CE class weights ───
    ce_weight = None
    if args.balanced_ce:
        ys = np.array([train_ds._parse_label(train_ds.df.iloc[i][args.label_col])
                       for i in range(len(train_ds))])
        counts = np.bincount(ys, minlength=args.num_classes).astype(np.float64)
        w = counts.sum() / (args.num_classes * np.clip(counts, 1, None))
        ce_weight = torch.tensor(w, dtype=torch.float32, device=device)
        logger.info(f"balanced CE weight = {w.tolist()}")

    # ─── Backbone + Head ───
    model = build_model(args, num_genes, logger=logger).to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    logger.info(f"학습 파라미터 수 = {sum(p.numel() for p in params):,}")

    optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs, eta_min=1e-6)
    scaler = GradScaler(enabled=args.amp)
    writer = SummaryWriter(log_dir=os.path.join(args.log_dir, "tb"))

    start_epoch, best_auc, best_acc, patience = 0, -1.0, -1.0, 0
    if args.resume and os.path.isfile(args.resume):
        ck = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ck["model"]); optim.load_state_dict(ck["optim"])
        start_epoch = ck["epoch"] + 1
        best_auc = ck.get("best_auc", -1.0); best_acc = ck.get("best_acc", -1.0)
        if "scheduler" in ck:
            scheduler.load_state_dict(ck["scheduler"])
        logger.info(f"[resume] start_epoch={start_epoch} best_auc={best_auc:.4f}")

    best_auc_path = os.path.join(args.out_dir, f"best_auc_{args.method}.pt")
    best_acc_path = os.path.join(args.out_dir, f"best_acc_{args.method}.pt")

    def _ckpt(epoch):
        return {"epoch": epoch, "model": model.state_dict(), "optim": optim.state_dict(),
                "scheduler": scheduler.state_dict(), "best_auc": best_auc,
                "best_acc": best_acc, "args": vars(args)}

    global_step = start_epoch * len(train_loader)

    # ─── Train loop ───
    for epoch in range(start_epoch, args.epochs):
        model.train()
        use_warm = (args.method == "flexmoe") and (epoch < args.warmup_epochs) \
            and (not args.full_modal_only)
        loader = warmup_loader if use_warm else train_loader
        phase = "warm" if use_warm else "train"

        tot = {"loss": 0.0, "ce": 0.0, "aux": 0.0}; n = 0
        for step, batch in enumerate(loader):
            for k, v in batch.items():
                if torch.is_tensor(v):
                    batch[k] = v.to(device)
            if not use_warm:
                synth_drop(batch, args.synth_missing_prob, device)

            labels = batch["label"]
            with autocast(enabled=args.amp):
                logits, aux = model(batch, labels=labels)
                ce = F.cross_entropy(logits, labels, weight=ce_weight)
                aux_term, aux_log = combine_aux(args.method, aux, args)
                loss = ce if aux_term is None else ce + aux_term

            optim.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            scaler.step(optim); scaler.update()

            if not torch.isfinite(loss):
                logger.warning(f"  NaN/Inf loss E{epoch} step {step} — skipped")
                continue

            tot["loss"] += float(loss); tot["ce"] += float(ce)
            tot["aux"] += float(aux_term) if aux_term is not None else 0.0
            n += 1
            if step % 20 == 0:
                extra = " ".join(f"{k}={v:.3f}" for k, v in aux_log.items())
                logger.info(f"[{phase}] E{epoch:>3d} {step:>4d}/{len(loader)} | "
                            f"loss {float(loss):.4f} ce {float(ce):.4f} | {extra}")
            writer.add_scalar("step/loss", float(loss), global_step)
            global_step += 1

        scheduler.step()
        m = max(1, n)
        logger.info(f"── Epoch {epoch} | loss={tot['loss']/m:.4f} "
                    f"ce={tot['ce']/m:.4f} aux={tot['aux']/m:.4f} "
                    f"lr={optim.param_groups[0]['lr']:.2e}")

        # ─── Eval (6 metric) ───
        if val_loader is not None and (epoch % args.eval_interval == 0 or epoch == args.epochs - 1):
            vm = evaluate(model, val_loader, device, args.amp)
            model.train()
            for k in METRIC_KEYS:
                writer.add_scalar(f"val/{k}", vm[k], epoch)
            logger.info("  [val] " + "  ".join(f"{k}={vm[k]:.4f}" for k in METRIC_KEYS))
            acc, auc = vm["acc"], (0.0 if np.isnan(vm["auc"]) else vm["auc"])
            improved = False
            if auc > best_auc:
                best_auc = auc; improved = True
                torch.save(_ckpt(epoch), best_auc_path)
                logger.info(f"  [best-auc] {auc:.4f} → {best_auc_path}")
            if acc > best_acc:
                best_acc = acc; improved = True
                torch.save(_ckpt(epoch), best_acc_path)
            patience = 0 if improved else patience + 1
            if patience >= args.patience:
                logger.info(f"  Early stop @E{epoch} (best_auc={best_auc:.4f})")
                break

        if args.checkpoint_interval > 0 and (epoch + 1) % args.checkpoint_interval == 0:
            torch.save(_ckpt(epoch), os.path.join(args.out_dir, f"{args.method}_ep{epoch:03d}.pt"))
        torch.save(_ckpt(epoch), os.path.join(args.out_dir, f"latest_{args.method}.pt"))
        gc.collect(); torch.cuda.empty_cache(); writer.flush()

    # ─── Test (6 metric + modality 조합별 inference) ───
    if test_loader is not None:
        results = {}
        for name, path in [("best_auc", best_auc_path), ("best_acc", best_acc_path)]:
            if not os.path.isfile(path):
                continue
            model.load_state_dict(torch.load(path, map_location=device)["model"])

            overall = evaluate(model, test_loader, device, args.amp)
            logger.info(f"[TEST-{name}] (실제 결측 그대로) "
                        + "  ".join(f"{k}={overall[k]:.4f}" for k in METRIC_KEYS))

            entry = {"overall": overall}
            if not args.no_per_combo:
                per_combo = evaluate_per_combo(model, test_loader, device, args.amp, MODALITIES)
                entry["per_combo"] = per_combo
                # 표 형태 로그
                hdr = "    {:<16s}".format("combo") + "".join(f"{k:>12s}" for k in METRIC_KEYS)
                logger.info(f"  [TEST-{name}] modality 조합별 inference:\n" + hdr)
                for combo, mm in per_combo.items():
                    row = "    {:<16s}".format(combo) + "".join(f"{mm[k]:>12.4f}" for k in METRIC_KEYS)
                    logger.info(row)
                    for k in METRIC_KEYS:
                        writer.add_scalar(f"test_{name}/{combo}/{k}", mm[k], 0)
            for k in METRIC_KEYS:
                writer.add_scalar(f"test_{name}/overall/{k}", overall[k], 0)
            results[name] = entry

        if results:
            with open(os.path.join(args.out_dir, f"test_result_{args.method}.json"), "w") as f:
                json.dump(results, f, indent=2)
            logger.info(f"  test 결과 저장 → {args.out_dir}/test_result_{args.method}.json")
    writer.close()


if __name__ == "__main__":
    main()
