# scripts/train_stage3_finetune.py
# -*- coding: utf-8 -*-
"""
Stage 3: Downstream Classification Finetuning

두 가지 분류 방법:
  1. mae_encoder  — Latent MAE encoder 출력 → mean pool → MLP classifier
  2. cls_mean     — 각 modality encoder CLS token → valid token mean pooling → MLP classifier
                    (missing modality 가변 처리: 1~3개 token 모두 대응)

--unfreeze 옵션으로 학습 파라미터 제어 (조합 가능):
  (미지정)  : backbone 전체 freeze, MLP head만 학습 (linear probing)
  lora      : MAE encoder에 LoRA 삽입 + mod_embed/mask_embed + MLP head (권장)
  mae       : MAE encoder 전체 unfreeze + mod_embed/mask_embed + MLP head
  enc_lora  : modality encoder의 기존 LoRA adapter (A, B) unfreeze
  full      : backbone 전체 unfreeze (full finetune, 과적합 주의)

사용법:
  python train_stage3_finetune.py \\
    --train-csv train_baseline.csv --val-csv val_baseline.csv \\
    --stage2-ckpt outputs_stage2/best_stage2.pt \\
    --classifier-mode mae_encoder \\
    --unfreeze lora \\
    ...
"""

import gc
import json
import os
import argparse
import contextlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, confusion_matrix, roc_curve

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
    TextEncoderDNABERTLSTM,
)
from adclip.models.latent_mae import LatentMAE
from adclip.models.multimodal import MultiModalStage2Model
from adclip.utils.lora import (
    LoRALinear,
    replace_linear_with_lora,
    apply_lora_to_bert_layers,
    freeze_all_params,
)


# ---------------------------------------------------------------------------
# 선택적 unfreeze 유틸
# ---------------------------------------------------------------------------
def _insert_lora_into_mae_encoder(mae: LatentMAE, r: int, alpha: int, dropout: float):
    """MAE encoder의 TransformerEncoderLayer FFN(linear1, linear2)에만 LoRA를 삽입.
    nn.MultiheadAttention은 out_proj.weight를 직접 참조하므로 LoRA 치환 불가."""
    for layer in mae.encoder.layers:
        # FFN의 linear1, linear2만 LoRA로 교체
        layer.linear1 = LoRALinear(layer.linear1, r=r, alpha=alpha, dropout=dropout)
        layer.linear2 = LoRALinear(layer.linear2, r=r, alpha=alpha, dropout=dropout)
    # LoRA A, B만 trainable (base는 freeze 상태 유지)
    for mod in mae.encoder.modules():
        if isinstance(mod, LoRALinear):
            for p in mod.A.parameters():
                p.requires_grad = True
            for p in mod.B.parameters():
                p.requires_grad = True
    # mod_embed, mask_embed도 trainable
    for p in mae.mod_embed.parameters():
        p.requires_grad = True
    mae.mask_embed.requires_grad_(True)


def _unfreeze_enc_lora(module: nn.Module):
    """module 하위의 기존 LoRALinear.A, .B (modality encoder) 파라미터를 trainable로 설정."""
    for mod in module.modules():
        if isinstance(mod, LoRALinear):
            for p in mod.A.parameters():
                p.requires_grad = True
            for p in mod.B.parameters():
                p.requires_grad = True


def _unfreeze_mae_encoder(mae: LatentMAE):
    """LatentMAE encoder, mod_embed, mask_embed를 전체 trainable로 설정."""
    for p in mae.encoder.parameters():
        p.requires_grad = True
    for p in mae.mod_embed.parameters():
        p.requires_grad = True
    mae.mask_embed.requires_grad_(True)


# ---------------------------------------------------------------------------
# Classifier 정의
# ---------------------------------------------------------------------------
class MLPClassifier(nn.Module):
    """Classifier head. hidden_dim=0이면 Linear(in_dim→num_classes) 단층 (linear probing)."""
    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int, drop: float = 0.1):
        super().__init__()
        if hidden_dim == 0:
            self.net = nn.Linear(in_dim, num_classes)
        else:
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(hidden_dim, num_classes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Stage3 Model: Stage2 backbone (선택적 freeze) + classifier
# ---------------------------------------------------------------------------
class Stage3Model(nn.Module):
    """
    Stage2 모델을 backbone으로 사용하고 classifier를 붙인 finetuning 모델.

    mode:
      - "mae_encoder": patch 토큰 → MAE encoder → mean pool → MLP
      - "cls_mean":    modality encoder CLS → pooling (mean or learnable) → MLP

    unfreeze: set of {"lora", "mae", "enc_lora", "full"} 조합으로 학습 파라미터 제어
      - 빈 set      : backbone 전체 freeze, MLP head만 학습 (linear probing)
      - {"lora"}     : MAE encoder에 LoRA 삽입 + mod_embed/mask_embed + MLP (권장)
      - {"mae"}      : MAE encoder 전체 unfreeze + mod_embed/mask_embed + MLP
      - {"enc_lora"} : modality encoder의 기존 LoRA adapter(A,B) unfreeze
      - {"full"}     : backbone 전체 학습 (과적합 주의)
    """

    def __init__(
        self,
        stage2: MultiModalStage2Model,
        classifier: MLPClassifier,
        mode: str,
        embed_dim: int = 768,
        unfreeze: set = None,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.0,
        cls_pool: str = "mean",
        num_modalities: int = 3,
    ):
        super().__init__()
        self.stage2 = stage2
        self.classifier = classifier
        self.mode = mode
        self.embed_dim = embed_dim
        self.hook_layers = stage2.hook_layers
        self.unfreeze = unfreeze or set()
        self.cls_pool = cls_pool

        if mode == "cls_mean" and cls_pool == "learnable":
            self.mod_weight = nn.Parameter(torch.ones(num_modalities))

        # Step 1: backbone 전체 freeze
        freeze_all_params(self.stage2)

        # Step 2: 선택적 unfreeze
        if "full" in self.unfreeze:
            for p in self.stage2.parameters():
                p.requires_grad = True
        else:
            if "lora" in self.unfreeze:
                _insert_lora_into_mae_encoder(
                    self.stage2.latent_mae, r=lora_r, alpha=lora_alpha, dropout=lora_dropout,
                )
            if "mae" in self.unfreeze:
                _unfreeze_mae_encoder(self.stage2.latent_mae)
            if "enc_lora" in self.unfreeze:
                _unfreeze_enc_lora(self.stage2)

    def _enc_ctx(self):
        """encoder forward에 gradient가 필요한지 판단해 context manager 반환."""
        need_grad = bool({"lora", "enc_lora", "full"} & self.unfreeze)
        return contextlib.nullcontext() if need_grad else torch.no_grad()

    def _mae_ctx(self):
        """MAE encoder forward에 gradient가 필요한지 판단해 context manager 반환."""
        need_grad = bool({"mae", "full"} & self.unfreeze)
        return contextlib.nullcontext() if need_grad else torch.no_grad()

    def forward(self, batch: dict) -> torch.Tensor:
        """Returns: logits (B, num_classes)"""
        device = next(self.classifier.parameters()).device
        D = self.embed_dim

        # ---------- 1) modality encoder → tokens ----------
        with self._enc_ctx():
            t1_out = self.stage2.t1_encoder(
                batch["t1"], return_layers=self.hook_layers
            )
            pet_out = self.stage2.pet_encoder(
                batch["pet"], return_layers=self.hook_layers
            )
            snp_out = self.stage2.snp_encoder(
                batch["snp_input_ids"],
                batch["snp_attention_mask"],
                return_layers=self.hook_layers,
            )

        idx_last = len(self.hook_layers) - 1
        cls_tokens = torch.stack(
            [
                t1_out.cls_feats[idx_last],
                pet_out.cls_feats[idx_last],
                snp_out.cls_feats[idx_last],
            ],
            dim=1,
        )  # (B, 3, D)

        B = cls_tokens.size(0)
        real_missing = torch.stack(
            [batch["missing_t1"], batch["missing_pet"], batch["missing_snp"]],
            dim=1,
        ).to(device)  # (B, 3)

        # ---------- 2) 방법별 feature 추출 ----------
        if self.mode == "mae_encoder":
            # stage2 --recon-branch patch와 동일한 입력 분포:
            # patch 토큰 concat → MAE encoder만 통과 (decoder 생략)
            # missing modality는 해당 모달 토큰 전체를 mask_embed로 치환 (random masking 없음)
            t1_patch  = t1_out.last_hidden[:, 1:, :]   # (B, N_t1, D)
            pet_patch = pet_out.last_hidden[:, 1:, :]   # (B, N_pet, D)
            snp_seq   = snp_out.last_hidden               # (B, G, D) — CLS 없음, 전체 사용

            n_t1  = t1_patch.size(1)
            n_pet = pet_patch.size(1)
            n_snp = snp_seq.size(1)
            T = n_t1 + n_pet + n_snp

            tokens = torch.cat([t1_patch, pet_patch, snp_seq], dim=1)  # (B, T, D)

            mod_ids = torch.cat([
                torch.zeros((B, n_t1),  dtype=torch.long, device=device),
                torch.ones( (B, n_pet), dtype=torch.long, device=device),
                torch.full( (B, n_snp), 2, dtype=torch.long, device=device),
            ], dim=1)  # (B, T)

            # missing modality 토큰 전체를 mask_embed로 치환
            token_missing = torch.cat([
                real_missing[:, 0:1].expand(B, n_t1),
                real_missing[:, 1:2].expand(B, n_pet),
                real_missing[:, 2:3].expand(B, n_snp),
            ], dim=1).unsqueeze(-1).expand(B, T, D)  # (B, T, D)

            with self._mae_ctx():
                mae = self.stage2.latent_mae
                x = tokens + mae.mod_embed(mod_ids)
                x = torch.where(token_missing, mae.mask_embed.expand(B, T, D), x)
                h = mae.encoder(x)  # (B, T, D)

            feat = h.mean(dim=1)  # (B, D) — 전체 토큰 mean pool

        elif self.mode == "cls_mean":
            enc_needs_grad = bool({"enc_lora", "full"} & self.unfreeze)
            cls_src = cls_tokens if enc_needs_grad else cls_tokens.detach()
            valid_mask = (~real_missing).float()  # (B, 3)

            if self.cls_pool == "learnable":
                w = torch.softmax(self.mod_weight, dim=0)       # (3,)
                weighted = valid_mask * w.unsqueeze(0)           # (B, 3)
                weighted = weighted / weighted.sum(dim=1, keepdim=True).clamp(min=1e-6)
                feat = (cls_src * weighted.unsqueeze(-1)).sum(dim=1)  # (B, D)
            else:
                # mean pooling
                valid_float = valid_mask.unsqueeze(-1)           # (B, 3, 1)
                denom = valid_float.sum(dim=1).clamp(min=1e-6)   # (B, 1)
                feat = (cls_src * valid_float).sum(dim=1) / denom  # (B, D)

        else:
            raise ValueError(f"Unknown classifier mode: {self.mode}")

        # ---------- 3) classifier ----------
        return self.classifier(feat)  # (B, num_classes)


# ---------------------------------------------------------------------------
# Train / Eval
# ---------------------------------------------------------------------------
@torch.no_grad()
def collect_eval_outputs(model, loader, criterion, device, amp):
    """평가용 확률/라벨을 수집한다. threshold 결정은 외부에서 수행한다."""
    model.eval()
    total_loss = 0.0
    all_probs, all_labels = [], []

    for batch in loader:
        for k, v in batch.items():
            if torch.is_tensor(v):
                batch[k] = v.to(device)

        with torch.cuda.amp.autocast(enabled=amp):
            logits = model(batch)  # (B,1)
            y = batch["label"].float().unsqueeze(1)
            loss = criterion(logits, y)

        total_loss += loss.item()
        probs = torch.sigmoid(logits).detach().cpu().numpy().ravel()
        labels = batch["label"].detach().cpu().numpy().ravel()
        all_probs.append(probs)
        all_labels.append(labels)

    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    avg_loss = total_loss / max(1, len(loader))
    return avg_loss, all_labels, all_probs


def find_best_threshold(labels, probs):
    """Youden's J (= TPR - FPR)를 최대화하는 threshold를 반환한다."""
    try:
        fpr, tpr, thresholds = roc_curve(labels, probs)
        j_scores = tpr - fpr
        best_idx = np.argmax(j_scores)
        best_thr = float(thresholds[best_idx])
    except ValueError:
        # 단일 클래스만 존재하면 threshold sweep이 불가능하므로 기본값 사용
        best_thr = 0.5
    return best_thr


def compute_metrics_from_probs(labels, probs, threshold=0.5):
    """주어진 확률과 threshold로 분류 metric을 계산한다."""
    preds = (probs >= threshold).astype(int)
    acc = accuracy_score(labels, preds)

    try:
        auc = roc_auc_score(labels, probs)
    except ValueError:
        auc = 0.0  # 단일 클래스만 존재할 때

    f1 = f1_score(labels, preds, zero_division=0)

    try:
        tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
        sen = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spe = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    except ValueError:
        sen, spe = 0.0, 0.0
    bacc = (sen + spe) / 2

    return {
        "acc": acc,
        "auc": auc,
        "f1": f1,
        "bacc": bacc,
        "sen": sen,
        "spe": spe,
        "threshold": float(threshold),
    }


@torch.no_grad()
def evaluate(model, loader, criterion, device, amp, threshold=0.5):
    """기존 evaluate 인터페이스를 유지하되 threshold를 외부에서 주입 가능하게 한다."""
    avg_loss, all_labels, all_probs = collect_eval_outputs(model, loader, criterion, device, amp)
    metrics = compute_metrics_from_probs(all_labels, all_probs, threshold=threshold)
    return (
        avg_loss,
        metrics["acc"],
        metrics["auc"],
        metrics["f1"],
        metrics["bacc"],
        metrics["sen"],
        metrics["spe"],
    )


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        "Stage3 Downstream Classification Finetuning",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ================================================================
    # [1] 데이터
    # ================================================================
    g = p.add_argument_group("Data")
    g.add_argument("--train-csv", type=str, required=True, help="학습 CSV (baseline)")
    g.add_argument("--val-csv",   type=str, default=None,  help="검증 CSV. 미지정 시 검증 생략")
    g.add_argument("--test-csv",  type=str, default=None,  help="테스트 CSV. 학습 완료 후 best model로 평가")
    g.add_argument("--t1-col",    type=str, default="t1_path")
    g.add_argument("--pet-col",   type=str, default="pet_path")
    g.add_argument("--snp-col",   type=str, default="snp")
    g.add_argument("--label-col", type=str, default="label")
    g.add_argument("--t1-img-size",  type=int, nargs=3, default=[128, 128, 128])
    g.add_argument("--pet-img-size", type=int, nargs=3, default=[128, 128, 128])
    g.add_argument("--batch-size",   type=int, default=2)
    g.add_argument("--num-workers",  type=int, default=8)

    # ================================================================
    # [2] Stage2 Checkpoint & 구조 재현
    #     Stage2 학습 커맨드와 동일한 값으로 맞춰야 checkpoint가 올바르게 로드됨
    # ================================================================
    g = p.add_argument_group("Stage2 (checkpoint & architecture)")
    g.add_argument("--stage2-ckpt", type=str, default=None,
                   help="Stage2 체크포인트. 미지정 시 개별 encoder pretrained weight 사용 (baseline)")
    g.add_argument("--t1-ckpt", type=str, default=None,
                   help="T1 encoder pretrained ckpt (stage2-ckpt 미지정 시 사용)")
    g.add_argument("--pet-ckpt", type=str, default=None,
                   help="PET encoder pretrained ckpt (stage2-ckpt 미지정 시 사용)")
    g.add_argument("--snp-lstm-ckpt", type=str, default=None,
                   help="LSTM pretrained ckpt (stage2-ckpt 미지정 시 사용)")
    g.add_argument("--hook-layers", type=int, nargs="+", default=[6, 9, 12],
                   help="Stage2와 동일한 hook layer 인덱스")
    g.add_argument("--embed-dim", type=int, default=768,
                   help="Encoder output embedding dimension (Stage2와 동일하게)")
    g.add_argument("--mae-depth", type=int, default=4,
                   help="[deprecated → --mae-enc-depth/--mae-dec-depth] 미지정 시 fallback")
    g.add_argument("--mae-enc-depth", type=int, default=None,
                   help="LatentMAE encoder depth (Stage2와 동일하게). 미지정 시 --mae-depth")
    g.add_argument("--mae-dec-depth", type=int, default=None,
                   help="LatentMAE decoder depth (Stage2와 동일하게). 미지정 시 --mae-depth")
    g.add_argument("--mae-heads", type=int, default=8,
                   help="LatentMAE attention heads (Stage2와 동일하게)")

    # T1
    g.add_argument("--t1-encoder", type=str, default="biomedclip2d",
                   choices=["vit3d", "distanceloss3d", "biomedclip2d"])
    g.add_argument("--t1-encoder-patch-size", type=int, nargs=3, default=[16, 16, 16],
                   help="t1-encoder=vit3d 또는 distanceloss3d일 때만 사용")

    # PET
    g.add_argument("--pet-encoder", type=str, default="biomedclip2d",
                   choices=["vit3d", "biomedclip2d"])
    g.add_argument("--pet-encoder-patch-size", type=int, nargs=3, default=[16, 16, 16],
                   help="pet-encoder=vit3d일 때만 사용")
    g.add_argument("--biomedclip-model-name", type=str,
                   default="hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")

    # SNP
    g.add_argument("--snp-pt-path",      type=str, required=True)
    g.add_argument("--snp-gene-list",    type=str, default="",
                   help="콤마 구분 gene 목록. 비우면 snp-pt-path의 gene_order 사용")
    g.add_argument("--snp-dnabert-dir",  type=str, required=True)
    g.add_argument("--snp-dnabert-config", type=str, required=True)
    g.add_argument("--snp-from-tf",      action="store_true")
    g.add_argument("--snp-lstm-hidden-dim",  type=int, default=120)
    g.add_argument("--snp-lstm-num-layers",  type=int, default=1)
    g.add_argument("--snp-lstm-dropout",     type=float, default=0.5)
    g.add_argument("--snp-max-gene-len",     type=int, default=128)
    g.add_argument("--snp-gene-chunk",       type=int, default=32)
    g.add_argument("--snp-contrastive",      action="store_true",
                   help="Stage2에서 --snp-contrastive를 사용한 경우 동일하게 지정")

    # LoRA 구조 재현 (Stage2 설정과 동일하게)
    g.add_argument("--lora-r",       type=int,   default=32)
    g.add_argument("--lora-alpha",   type=int,   default=64)
    g.add_argument("--lora-dropout", type=float, default=0.0)
    g.add_argument("--lora-target",  type=str,   default="hook", choices=["hook", "all"],
                   help="Stage2와 동일하게 설정. 'hook'=hook-layers만, 'all'=전체 블록")
    g.add_argument("--freeze-encoder", type=str, nargs="+", default=[],
                   choices=["t1", "pet", "snp"],
                   help="Stage2에서 완전 freeze한 encoder (LoRA 미삽입). Stage2 설정과 동일하게")

    # ================================================================
    # [3] Classifier
    # ================================================================
    g = p.add_argument_group("Classifier")
    g.add_argument("--classifier-mode", type=str, default="mae_encoder",
                   choices=["mae_encoder", "cls_mean"],
                   help="mae_encoder: patch 토큰 → MAE encoder → mean pool → MLP  |  "
                        "cls_mean: modality encoder CLS → pooling → MLP")
    g.add_argument("--cls-pool", type=str, default="mean",
                   choices=["mean", "learnable"],
                   help="cls_mean 모드 전용. mean: 단순 평균  |  learnable: modality별 학습 가중치")
    g.add_argument("--mlp-hidden-dim", type=int, default=256,
                   help="MLP hidden layer dimension. 0이면 Linear 단층 (linear probing)")
    g.add_argument("--mlp-drop",    type=float, default=0.1)
    g.add_argument("--num-classes", type=int,   default=1, help="binary=1")

    # ================================================================
    # [4] Backbone Freeze / Unfreeze
    # ================================================================
    g = p.add_argument_group("Freeze/Unfreeze")
    g.add_argument("--unfreeze", type=str, nargs="*", default=[],
                   choices=["lora", "mae", "enc_lora", "full"],
                   help=(
                       "학습할 backbone 파라미터 (복수 지정 가능). "
                       "미지정: backbone 전체 freeze (linear probing). "
                       "lora: MAE encoder에 LoRA 삽입 + mod_embed/mask_embed + MLP (권장). "
                       "mae: MAE encoder 전체 unfreeze + mod_embed/mask_embed + MLP. "
                       "enc_lora: modality encoder 기존 LoRA adapter(A,B) unfreeze. "
                       "full: backbone 전체 (과적합 주의)."
                   ))

    # ================================================================
    # [5] 학습
    # ================================================================
    g = p.add_argument_group("Training")
    g.add_argument("--epochs",       type=int,   default=50)
    g.add_argument("--lr",           type=float, default=1e-3)
    g.add_argument("--weight-decay", type=float, default=0.01)
    g.add_argument("--grad-clip",    type=float, default=1.0,
                   help="gradient clipping norm (--unfreeze 사용 시 유효)")
    g.add_argument("--amp",          action="store_true")
    g.add_argument("--pos-weight",   type=float, default=1.0,
                   help="BCE pos_weight (클래스 불균형 대응)")
    g.add_argument("--patience",     type=int,   default=10,
                   help="Early stopping patience (val-csv 미지정 시 비활성)")
    g.add_argument("--test-only",    action="store_true",
                   help="학습 없이 best_stage3.pt 로드 후 test-csv 평가만 수행")
    g.add_argument("--use-threshold-sweep", action="store_true",
                   help="val set에서 best threshold(Youden J)를 찾고 test에도 동일 threshold 적용")

    # ================================================================
    # [6] 런타임
    # ================================================================
    g = p.add_argument_group("Runtime")
    g.add_argument("--seed",    type=int, default=42)
    g.add_argument("--gpu",     type=int, default=0)
    g.add_argument("--out-dir", type=str, default="./outputs_stage3")
    g.add_argument("--log-dir", type=str, default="./runs_stage3")

    return p.parse_args()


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


# ---------------------------------------------------------------------------
# Stage2 모델 구조 재현 + checkpoint 로드
# ---------------------------------------------------------------------------
def _build_encoders(args, num_genes):
    """T1, PET, SNP encoder 구조를 생성한다. (가중치 로드는 별도)"""
    # --- T1 encoder ---
    if args.t1_encoder == "distanceloss3d":
        t1_enc = ImageEncoderDistanceLoss3D(
            img_size=tuple(args.t1_img_size),
            patch_size=tuple(args.t1_encoder_patch_size),
            ckpt_path=args.t1_ckpt if not args.stage2_ckpt else None,
        )
    elif args.t1_encoder == "biomedclip2d":
        t1_enc = ImageEncoderBioMedCLIP2D(
            img_size=tuple(args.t1_img_size),
            model_name=args.biomedclip_model_name,
            ckpt_path=args.t1_ckpt if not args.stage2_ckpt else None,
            in_chans=1,
        )
    else:
        t1_enc = ImageEncoderViT3D(
            img_size=tuple(args.t1_img_size),
            patch_size=tuple(args.t1_encoder_patch_size),
            in_chans=1,
        )

    # --- PET encoder ---
    if args.pet_encoder == "biomedclip2d":
        pet_enc = ImageEncoderBioMedCLIP2D(
            img_size=tuple(args.pet_img_size),
            model_name=args.biomedclip_model_name,
            ckpt_path=args.pet_ckpt if not args.stage2_ckpt else None,
            in_chans=1,
        )
    else:
        pet_enc = ImageEncoderViT3D(
            img_size=tuple(args.pet_img_size),
            patch_size=tuple(args.pet_encoder_patch_size),
            in_chans=1,
        )

    # --- SNP encoder ---
    snp_enc = TextEncoderDNABERTLSTM(
        bert_ckpt_dir=args.snp_dnabert_dir,
        bert_config_path=args.snp_dnabert_config,
        bert_from_tf=args.snp_from_tf,
        hidden_dim=args.snp_lstm_hidden_dim,
        n_layers=args.snp_lstm_num_layers,
        drop_prob=args.snp_lstm_dropout,
        out_dim=args.embed_dim,
        lstm_ckpt_path=args.snp_lstm_ckpt if not args.stage2_ckpt else None,
        gene_chunk_size=args.snp_gene_chunk,
        num_genes=num_genes,
    )
    return t1_enc, pet_enc, snp_enc


def build_stage2_model(args, num_genes, device):
    """
    Stage2 모델 구조를 생성하고 checkpoint를 로드한다.

    --stage2-ckpt 지정 시:
      LoRA 삽입 → stage2 state_dict 로드 (기존 동작)
    --stage2-ckpt 미지정 시 (baseline):
      개별 encoder pretrained weight 사용 (LoRA 미삽입)
    """
    t1_enc, pet_enc, snp_enc = _build_encoders(args, num_genes)

    if args.stage2_ckpt:
        # --- Stage2 ckpt 모드: LoRA 삽입 후 state_dict 로드 ---
        frozen_encs = set(args.freeze_encoder)

        freeze_all_params(t1_enc)
        freeze_all_params(pet_enc)

        # LoRA 삽입 대상 결정 (Stage2와 동일하게)
        if args.lora_target == "all":
            n_blocks = len(t1_enc.vit.blocks)
            lora_layers_1based = list(range(1, n_blocks + 1))
        else:
            lora_layers_1based = list(args.hook_layers)
        lora_indices = [L - 1 for L in lora_layers_1based]  # 0-based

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

        freeze_all_params(snp_enc)
        if "snp" not in frozen_encs:
            apply_lora_to_bert_layers(
                snp_enc.model,
                layers_1based=lora_layers_1based,
                r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout,
            )

    # --- Latent MAE ---
    latent_mae = LatentMAE(
        dim=args.embed_dim,
        enc_depth=args.mae_enc_depth or args.mae_depth,
        dec_depth=args.mae_dec_depth or args.mae_depth,
        heads=args.mae_heads,
    )

    # --- MultiModalStage2Model 조립 ---
    stage2 = MultiModalStage2Model(
        t1_encoder=t1_enc,
        pet_encoder=pet_enc,
        snp_encoder=snp_enc,
        hook_layers=args.hook_layers,
        proj_dim=256,
        temperature=0.07,
        latent_mae=latent_mae,
        embed_dim=args.embed_dim,
        snp_contrastive=args.snp_contrastive,
    )

    # --- Checkpoint 로드 ---
    if args.stage2_ckpt:
        ckpt = torch.load(args.stage2_ckpt, map_location="cpu")
        missing, unexpected = stage2.load_state_dict(ckpt["model"], strict=False)
        print(f"[Stage2 ckpt] loaded. missing={len(missing)}, unexpected={len(unexpected)}")
        if missing:
            print(f"  missing keys (처음 10개): {missing[:10]}")
        if unexpected:
            print(f"  unexpected keys (처음 10개): {unexpected[:10]}")
    else:
        print("[Baseline] 개별 encoder pretrained weight 사용 (stage2 ckpt 없음, LoRA 미삽입)")

    return stage2


def _log_config(logger, args):
    """학습 시작 시 모든 설정을 로그에 기록."""
    cfg = vars(args).copy()
    for k, v in cfg.items():
        if isinstance(v, tuple):
            cfg[k] = list(v)
    lines = ["=" * 60, "  Stage3 Training Configuration", "=" * 60]
    for k, v in sorted(cfg.items()):
        lines.append(f"  {k:<35s} = {v}")
    lines.append("=" * 60)
    logger.info("\n" + "\n".join(lines))


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    logger = setup_logger(args.log_dir, name="stage3")
    _log_config(logger, args)
    seed_everything(args.seed)

    torch.cuda.set_device(args.gpu)
    device = torch.device("cuda", args.gpu)

    t1_img_size = tuple(args.t1_img_size)
    pet_img_size = tuple(args.pet_img_size)

    # ---- gene list ----
    snp_gene_list = _resolve_gene_list(args.snp_gene_list, args.snp_pt_path)
    num_genes = len(snp_gene_list)
    logger.info(f"Gene list: {num_genes}개 — {snp_gene_list[:5]}...")

    # ---- dataset / dataloader ----
    xform = build_monai_transforms(
        t1_img_size=t1_img_size,
        pet_img_size=pet_img_size,
        apply_t1_transform=False,
        apply_pet_transform=False,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.snp_dnabert_dir)
    collate_fn = build_collate_fn(
        tokenizer,
        max_gene_len=args.snp_max_gene_len,
        t1_img_size=t1_img_size,
        pet_img_size=pet_img_size,
        num_genes=num_genes,
    )

    train_ds = MultiModalCSVDataset(
        csv_path=args.train_csv,
        t1_col=args.t1_col,
        pet_col=args.pet_col,
        snp_col=args.snp_col,
        label_col=args.label_col,
        snp_pt_path=args.snp_pt_path,
        snp_gene_list=snp_gene_list,
        transform=xform,
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn,
    )

    val_loader = None
    if args.val_csv:
        val_ds = MultiModalCSVDataset(
            csv_path=args.val_csv,
            t1_col=args.t1_col,
            pet_col=args.pet_col,
            snp_col=args.snp_col,
            label_col=args.label_col,
            snp_pt_path=args.snp_pt_path,
            snp_gene_list=snp_gene_list,
            transform=xform,
        )
        val_loader = DataLoader(
            val_ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn,
        )

    test_loader = None
    if args.test_csv:
        test_ds = MultiModalCSVDataset(
            csv_path=args.test_csv,
            t1_col=args.t1_col, pet_col=args.pet_col, snp_col=args.snp_col,
            label_col=args.label_col,
            snp_pt_path=args.snp_pt_path, snp_gene_list=snp_gene_list,
            transform=xform,
        )
        test_loader = DataLoader(
            test_ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn,
        )

    # ---- Stage2 모델 구조 재현 + ckpt 로드 ----
    stage2 = build_stage2_model(args, num_genes, device)

    # ---- Classifier 생성 ----
    classifier = MLPClassifier(
        in_dim=args.embed_dim,
        hidden_dim=args.mlp_hidden_dim,
        num_classes=args.num_classes,
        drop=args.mlp_drop,
    )

    # ---- Stage3 모델 조립 ----
    unfreeze_set = set(args.unfreeze)
    model = Stage3Model(
        stage2=stage2,
        classifier=classifier,
        mode=args.classifier_mode,
        embed_dim=args.embed_dim,
        unfreeze=unfreeze_set,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        cls_pool=args.cls_pool,
    ).to(device)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Classifier mode: {args.classifier_mode}")
    if args.classifier_mode == "cls_mean":
        logger.info(f"CLS pooling: {args.cls_pool}")
    logger.info(f"Unfreeze: {unfreeze_set or {'none (linear probing)'}}")
    logger.info(f"Trainable params: {trainable_params:,} / Total: {total_params:,}")

    # ---- optimizer ----
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6,
    )

    pos_weight = torch.tensor([args.pos_weight], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    tb_dir = os.path.join(args.log_dir, "tb")
    writer = SummaryWriter(log_dir=tb_dir)
    logger.info(f"TensorBoard → {tb_dir}")

    # ---- 학습 루프 ----
    best_metric = -1.0  # val AUC 기준
    best_epoch = -1
    patience_counter = 0
    best_ckpt_path = os.path.join(args.out_dir, "best_stage3.pt")

    # --test-only: 학습 건너뛰고 best ckpt 로드 후 test 평가만 수행
    if args.test_only:
        assert test_loader is not None, "--test-only 사용 시 --test-csv 필수"
        assert os.path.isfile(best_ckpt_path), f"best checkpoint 없음: {best_ckpt_path}"
        best_state = torch.load(best_ckpt_path, map_location=device)
        model.load_state_dict(best_state["model"])
        best_epoch = best_state.get("epoch", -1)
        logger.info(f"[test-only] best model (epoch={best_epoch}) 로드: {best_ckpt_path}")
        pos_weight = torch.tensor([args.pos_weight], device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        if args.use_threshold_sweep:
            if "val_best_threshold" in best_state:
                test_threshold = float(best_state["val_best_threshold"])
                logger.info(f"[test-only] 저장된 val_best_threshold={test_threshold:.4f} 사용")
            elif val_loader is not None:
                _, val_labels, val_probs = collect_eval_outputs(
                    model, val_loader, criterion, device, args.amp
                )
                test_threshold = find_best_threshold(val_labels, val_probs)
                logger.info(f"[test-only] val에서 재계산한 best_threshold={test_threshold:.4f} 사용")
            else:
                test_threshold = 0.5
                logger.warning(
                    "[test-only] --use-threshold-sweep가 켜졌지만 저장된 threshold/val_loader가 없어 0.5를 사용합니다."
                )
        else:
            test_threshold = 0.5

        test_loss, test_labels, test_probs = collect_eval_outputs(
            model, test_loader, criterion, device, args.amp
        )
        test_metrics = compute_metrics_from_probs(test_labels, test_probs, threshold=test_threshold)
        logger.info(
            f"[TEST] loss={test_loss:.4f}  acc={test_metrics['acc']:.4f}  auc={test_metrics['auc']:.4f}  "
            f"bacc={test_metrics['bacc']:.4f}  sen={test_metrics['sen']:.4f}  "
            f"spe={test_metrics['spe']:.4f}  f1={test_metrics['f1']:.4f}  thr={test_threshold:.4f}"
        )
        test_result = {
            "test_loss": test_loss,
            "test_acc": test_metrics["acc"],
            "test_auc": test_metrics["auc"],
            "test_bacc": test_metrics["bacc"],
            "test_sen": test_metrics["sen"],
            "test_spe": test_metrics["spe"],
            "test_f1": test_metrics["f1"],
            "test_threshold": test_threshold,
            "best_epoch": best_epoch,
        }
        result_path = os.path.join(args.out_dir, "test_result.json")
        with open(result_path, "w") as f:
            json.dump(test_result, f, indent=2)
        logger.info(f"Test 결과 저장 → {result_path}")
        writer.close()
        return

    for epoch in range(args.epochs):
        # --- train ---
        model.train()
        train_loss_sum = 0.0

        for step, batch in enumerate(train_loader):
            for k, v in batch.items():
                if torch.is_tensor(v):
                    batch[k] = v.to(device)

            with torch.cuda.amp.autocast(enabled=args.amp):
                logits = model(batch)
                y = batch["label"].float().unsqueeze(1)
                loss = criterion(logits, y)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if args.grad_clip > 0 and unfreeze_set:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            train_loss_sum += loss.item()
            if step % 20 == 0:
                logger.info(
                    f"[E{epoch:03d}][{step}/{len(train_loader)}] "
                    f"loss={loss.item():.4f}  lr={optimizer.param_groups[0]['lr']:.2e}"
                )

        scheduler.step()
        avg_train_loss = train_loss_sum / max(1, len(train_loader))
        writer.add_scalar("train/loss", avg_train_loss, epoch)
        writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], epoch)

        # --- val ---
        if val_loader is not None:
            val_loss, val_labels, val_probs = collect_eval_outputs(
                model, val_loader, criterion, device, args.amp
            )
            val_metrics_05 = compute_metrics_from_probs(val_labels, val_probs, threshold=0.5)

            if args.use_threshold_sweep:
                val_best_threshold = find_best_threshold(val_labels, val_probs)
                val_metrics_sel = compute_metrics_from_probs(
                    val_labels, val_probs, threshold=val_best_threshold
                )
            else:
                val_best_threshold = 0.5
                val_metrics_sel = val_metrics_05

            writer.add_scalar("val/loss", val_loss, epoch)
            writer.add_scalar("val/auc", val_metrics_05["auc"], epoch)
            writer.add_scalar("val/acc@0.5", val_metrics_05["acc"], epoch)
            writer.add_scalar("val/f1@0.5", val_metrics_05["f1"], epoch)
            writer.add_scalar("val/bacc@0.5", val_metrics_05["bacc"], epoch)
            writer.add_scalar("val/sen@0.5", val_metrics_05["sen"], epoch)
            writer.add_scalar("val/spe@0.5", val_metrics_05["spe"], epoch)

            if args.use_threshold_sweep:
                writer.add_scalar("val/acc@best_thr", val_metrics_sel["acc"], epoch)
                writer.add_scalar("val/f1@best_thr", val_metrics_sel["f1"], epoch)
                writer.add_scalar("val/bacc@best_thr", val_metrics_sel["bacc"], epoch)
                writer.add_scalar("val/sen@best_thr", val_metrics_sel["sen"], epoch)
                writer.add_scalar("val/spe@best_thr", val_metrics_sel["spe"], epoch)
                writer.add_scalar("val/best_threshold", val_best_threshold, epoch)

            logger.info(
                f"[E{epoch:03d}] train_loss={avg_train_loss:.4f} | "
                f"val_loss={val_loss:.4f}  auc={val_metrics_05['auc']:.4f}  "
                f"acc@0.5={val_metrics_05['acc']:.4f}  bacc@0.5={val_metrics_05['bacc']:.4f}  "
                f"sen@0.5={val_metrics_05['sen']:.4f}  spe@0.5={val_metrics_05['spe']:.4f}  "
                f"f1@0.5={val_metrics_05['f1']:.4f}"
                + (
                    f"  best_thr={val_best_threshold:.4f}  "
                    f"acc@best_thr={val_metrics_sel['acc']:.4f}  "
                    f"bacc@best_thr={val_metrics_sel['bacc']:.4f}  "
                    f"sen@best_thr={val_metrics_sel['sen']:.4f}  "
                    f"spe@best_thr={val_metrics_sel['spe']:.4f}  "
                    f"f1@best_thr={val_metrics_sel['f1']:.4f}"
                    if args.use_threshold_sweep else ""
                )
            )

            # best model 기준은 기존과 동일하게 val AUC 유지
            val_auc = val_metrics_05["auc"]
            val_acc = val_metrics_sel["acc"]

            if val_auc > best_metric:
                best_metric = val_auc
                best_epoch = epoch
                patience_counter = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "classifier": model.classifier.state_dict(),
                        "model": model.state_dict(),
                        "val_auc": val_auc,
                        "val_acc": val_acc,
                        "val_acc_fixed_05": val_metrics_05["acc"],
                        "val_best_threshold": val_best_threshold,
                        "args": vars(args),
                    },
                    best_ckpt_path,
                )
                logger.info(f"  => Best model saved (AUC={val_auc:.4f}) → {best_ckpt_path}")
            else:
                patience_counter += 1
                if patience_counter >= args.patience:
                    logger.info(
                        f"  Early stopping at epoch {epoch} (patience={args.patience}, "
                        f"best_epoch={best_epoch}, best_auc={best_metric:.4f})"
                    )
                    break
        else:
            logger.info(f"[E{epoch:03d}] train_loss={avg_train_loss:.4f}")
            # val 없으면 매 epoch 저장
            torch.save(
                {
                    "epoch": epoch,
                    "classifier": model.classifier.state_dict(),
                    "model": model.state_dict(),
                    "args": vars(args),
                },
                os.path.join(args.out_dir, f"stage3_epoch{epoch:03d}.pt"),
            )

        gc.collect()
        torch.cuda.empty_cache()
        writer.flush()

    # 마지막 epoch 저장
    last_path = os.path.join(args.out_dir, "last_stage3.pt")
    torch.save(
        {
            "epoch": epoch,
            "classifier": model.classifier.state_dict(),
            "model": model.state_dict(),
            "args": vars(args),
        },
        last_path,
    )
    logger.info(f"Last checkpoint → {last_path}")

    if val_loader is not None:
        logger.info(f"Best epoch={best_epoch}  val_auc={best_metric:.4f}")

    writer.close()

    # ---- Test set 평가 ----
    if test_loader is not None:
        # best model 로드
        if os.path.isfile(best_ckpt_path):
            best_state = torch.load(best_ckpt_path, map_location=device)
            model.load_state_dict(best_state["model"])
            logger.info(f"Test 평가: best model (epoch={best_state.get('epoch', '?')}) 로드")
        else:
            best_state = {}
            logger.info("Test 평가: best checkpoint 없음, 현재 모델 사용")

        # threshold sweep 사용 시, best model 기준 val threshold를 적용
        if args.use_threshold_sweep:
            if os.path.isfile(best_ckpt_path) and ("val_best_threshold" in best_state):
                test_threshold = float(best_state["val_best_threshold"])
                logger.info(f"Test 평가: 저장된 val_best_threshold={test_threshold:.4f} 사용")
            elif val_loader is not None:
                _, val_labels, val_probs = collect_eval_outputs(
                    model, val_loader, criterion, device, args.amp
                )
                test_threshold = find_best_threshold(val_labels, val_probs)
                logger.info(f"Test 평가: val에서 재계산한 best_threshold={test_threshold:.4f} 사용")
            else:
                test_threshold = 0.5
                logger.warning(
                    "Test 평가: --use-threshold-sweep가 켜졌지만 저장된 threshold/val_loader가 없어 0.5를 사용합니다."
                )
        else:
            test_threshold = 0.5

        test_loss, test_labels, test_probs = collect_eval_outputs(
            model, test_loader, criterion, device, args.amp
        )
        test_metrics = compute_metrics_from_probs(test_labels, test_probs, threshold=test_threshold)
        logger.info(
            f"[TEST] loss={test_loss:.4f}  acc={test_metrics['acc']:.4f}  auc={test_metrics['auc']:.4f}  "
            f"bacc={test_metrics['bacc']:.4f}  sen={test_metrics['sen']:.4f}  "
            f"spe={test_metrics['spe']:.4f}  f1={test_metrics['f1']:.4f}  thr={test_threshold:.4f}"
        )

        # test 결과를 파일로 저장
        test_result = {
            "test_loss": test_loss,
            "test_acc": test_metrics["acc"],
            "test_auc": test_metrics["auc"],
            "test_bacc": test_metrics["bacc"],
            "test_sen": test_metrics["sen"],
            "test_spe": test_metrics["spe"],
            "test_f1": test_metrics["f1"],
            "test_threshold": test_threshold,
            "best_epoch": best_state.get("epoch", -1) if os.path.isfile(best_ckpt_path) else -1,
        }
        result_path = os.path.join(args.out_dir, "test_result.json")
        with open(result_path, "w") as f:
            json.dump(test_result, f, indent=2)
        logger.info(f"Test 결과 저장 → {result_path}")


if __name__ == "__main__":
    main()
