# scripts/finetune.py
# -*- coding: utf-8 -*-
"""
Stage 3: Downstream Classification Finetuning

세 가지 분류 방법:
  1. mae_encoder   — Latent MAE encoder 출력 → mean pool → MLP classifier
  2. cls_mean      — 각 modality encoder CLS token → valid token mean pooling → MLP classifier
                     (missing modality 가변 처리: 1~3개 token 모두 대응)
  3. transformer   — 각 modality encoder CLS token → 소형 Transformer encoder
                     (missing modality는 key_padding_mask로 제외) → mean pool → Linear

--unfreeze 옵션으로 학습 파라미터 제어 (조합 가능):
  (미지정)  : backbone 전체 freeze, MLP head만 학습 (linear probing)
  lora      : MAE encoder에 LoRA 삽입 + mod_embed/mask_embed + MLP head (권장)
  mae       : MAE encoder 전체 unfreeze + mod_embed/mask_embed + MLP head
  enc_lora  : modality encoder의 기존 LoRA adapter (A, B) unfreeze
  full      : backbone 전체 unfreeze (full finetune, 과적합 주의)

사용법:
  python finetune.py \\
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
from sklearn.metrics import roc_curve
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, confusion_matrix

from transformers import AutoTokenizer

from ramp.utils.seed import seed_everything
from ramp.utils.logger import setup_logger
from ramp.data.csv_dataset import MultiModalCSVDataset
from ramp.data.transforms import build_monai_transforms
from ramp.data.collate import build_collate_fn

from ramp.models.encoders import (
    ImageEncoderViT3D,
    ImageEncoderDistanceLoss3D,
    ImageEncoderBioMedCLIP2D,
    ImageEncoderDINOv2_2D,
    TextEncoderDNABERTLSTM,
)
from ramp.models.latent_mae import LatentMAE
from ramp.models.cross_modal_mae import CrossModalPatchMAE
from ramp.models.multimodal import MultiModalStage2Model
from ramp.models.heads import VarLenTransformerClassifier
from ramp.utils.lora import (
    LoRALinear,
    replace_linear_with_lora,
    apply_lora_to_bert_layers,
    freeze_all_params,
)


# ---------------------------------------------------------------------------
# 선택적 unfreeze 유틸
# ---------------------------------------------------------------------------
def _insert_lora_into_transformer_encoder(encoder: nn.TransformerEncoder, r: int, alpha: int, dropout: float):
    """TransformerEncoder의 FFN(linear1, linear2)에 LoRA 삽입."""
    for layer in encoder.layers:
        layer.linear1 = LoRALinear(layer.linear1, r=r, alpha=alpha, dropout=dropout)
        layer.linear2 = LoRALinear(layer.linear2, r=r, alpha=alpha, dropout=dropout)
    for mod in encoder.modules():
        if isinstance(mod, LoRALinear):
            for p in mod.A.parameters():
                p.requires_grad = True
            for p in mod.B.parameters():
                p.requires_grad = True


def _insert_lora_into_mae_encoder(mae, r: int, alpha: int, dropout: float):
    """MAE encoder의 TransformerEncoderLayer FFN(linear1, linear2)에만 LoRA를 삽입.
    LatentMAE / CrossModalPatchMAE 모두 지원."""
    _insert_lora_into_transformer_encoder(mae.encoder, r=r, alpha=alpha, dropout=dropout)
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


def _unfreeze_mae_encoder(mae):
    """LatentMAE / CrossModalPatchMAE encoder, mod_embed, mask_embed를 전체 trainable로 설정."""
    for p in mae.encoder.parameters():
        p.requires_grad = True
    for p in mae.mod_embed.parameters():
        p.requires_grad = True
    mae.mask_embed.requires_grad_(True)


# ---------------------------------------------------------------------------
# Classifier 정의
# ---------------------------------------------------------------------------
class MLPClassifier(nn.Module):
    """Classifier head.

    hidden_dims:
      - int 0       → Linear(in_dim → num_classes) 단층 (linear probing)
      - int N       → Linear → GELU → Dropout → Linear (기존 호환)
      - list [a, b] → Linear(in_dim→a) → LN → GELU → Drop → Linear(a→b) → LN → GELU → Drop → Linear(b→out)
    """
    def __init__(self, in_dim: int, hidden_dims, num_classes: int, drop: float = 0.1):
        super().__init__()
        # int → list 변환 (하위 호환)
        if isinstance(hidden_dims, int):
            hidden_dims = [hidden_dims] if hidden_dims > 0 else []

        if len(hidden_dims) == 0:
            self.net = nn.Linear(in_dim, num_classes)
        else:
            layers = []
            prev = in_dim
            for h in hidden_dims:
                layers.append(nn.Linear(prev, h))
                layers.append(nn.LayerNorm(h))
                layers.append(nn.GELU())
                layers.append(nn.Dropout(drop))
                prev = h
            layers.append(nn.Linear(prev, num_classes))
            self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)



# ---------------------------------------------------------------------------
# Stage3 Model: Stage2 backbone (선택적 freeze) + classifier
# ---------------------------------------------------------------------------
class Stage3Model(nn.Module):
    """
    Stage2 모델을 backbone으로 사용하고 classifier를 붙인 finetuning 모델.

    mode:
      - "mae_encoder":   patch 토큰 → MAE encoder → mean pool → MLP
      - "cls_mean":      modality encoder CLS → pooling (mean or learnable) → MLP
      - "transformer":   modality encoder CLS → 소형 Transformer → masked mean pool → Linear

    unfreeze: set of {"lora", "mae", "enc_lora", "full"} 조합으로 학습 파라미터 제어
      - 빈 set      : backbone 전체 freeze, classifier head만 학습 (linear probing)
      - {"lora"}     : MAE encoder에 LoRA 삽입 + mod_embed/mask_embed + head (권장)
      - {"mae"}      : MAE encoder 전체 unfreeze + mod_embed/mask_embed + head
      - {"enc_lora"} : modality encoder의 기존 LoRA adapter(A,B) unfreeze
      - {"full"}     : backbone 전체 학습 (과적합 주의)
    """

    def __init__(
        self,
        stage2: MultiModalStage2Model,
        classifier: nn.Module,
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
        self.use_snp = stage2.use_snp
        self.num_modalities = num_modalities

        if mode == "cls_mean" and cls_pool == "learnable":
            self.mod_weight = nn.Parameter(torch.ones(num_modalities))

        # MAE 객체 결정 (LatentMAE 또는 CrossModalPatchMAE)
        self._mae = stage2.latent_mae or stage2.cross_modal_mae
        self._mae_type = "crossmodal" if stage2.cross_modal_mae is not None else "latent"

        # Step 1: backbone 전체 freeze
        freeze_all_params(self.stage2)

        # Step 2: 선택적 unfreeze
        if "full" in self.unfreeze:
            for p in self.stage2.parameters():
                p.requires_grad = True
        else:
            if "lora" in self.unfreeze and self._mae is not None:
                _insert_lora_into_mae_encoder(
                    self._mae, r=lora_r, alpha=lora_alpha, dropout=lora_dropout,
                )
            if "mae" in self.unfreeze and self._mae is not None:
                _unfreeze_mae_encoder(self._mae)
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
        M = self.num_modalities  # 2 or 3

        # ---------- 1) modality encoder → tokens ----------
        with self._enc_ctx():
            t1_out = self.stage2.t1_encoder(
                batch["t1"], return_layers=self.hook_layers
            )
            pet_out = self.stage2.pet_encoder(
                batch["pet"], return_layers=self.hook_layers
            )
            snp_out = None
            if self.use_snp:
                snp_out = self.stage2.snp_encoder(
                    batch["snp_input_ids"],
                    batch["snp_attention_mask"],
                    return_layers=self.hook_layers,
                )

        idx_last = len(self.hook_layers) - 1
        cls_list = [t1_out.cls_feats[idx_last], pet_out.cls_feats[idx_last]]
        missing_list = [batch["missing_t1"], batch["missing_pet"]]
        if self.use_snp and snp_out is not None:
            cls_list.append(snp_out.cls_feats[idx_last])
            missing_list.append(batch["missing_snp"])

        cls_tokens = torch.stack(cls_list, dim=1)  # (B, M, D)
        B = cls_tokens.size(0)
        real_missing = torch.stack(missing_list, dim=1).to(device)  # (B, M)

        # ---------- 2) 방법별 feature 추출 ----------
        if self.mode == "mae_encoder":
            t1_patch  = t1_out.last_hidden[:, 1:, :]   # (B, N_t1, D)
            pet_patch = pet_out.last_hidden[:, 1:, :]   # (B, N_pet, D)

            n_t1  = t1_patch.size(1)
            n_pet = pet_patch.size(1)

            if self._mae_type == "crossmodal":
                # CrossModalPatchMAE: encoder만 통과 (decoder 생략)
                mae = self._mae
                t1_mod_ids = torch.zeros((B, n_t1), dtype=torch.long, device=device)
                pet_mod_ids = torch.ones((B, n_pet), dtype=torch.long, device=device)

                t1_x = t1_patch + mae.mod_embed(t1_mod_ids)
                pet_x = pet_patch + mae.mod_embed(pet_mod_ids)

                # missing modality → mask_embed로 치환
                t1_missing_exp = batch["missing_t1"].unsqueeze(1).unsqueeze(2).expand(B, n_t1, D)
                pet_missing_exp = batch["missing_pet"].unsqueeze(1).unsqueeze(2).expand(B, n_pet, D)
                t1_x = torch.where(t1_missing_exp, mae.mask_embed.expand(B, n_t1, D), t1_x)
                pet_x = torch.where(pet_missing_exp, mae.mask_embed.expand(B, n_pet, D), pet_x)

                # SNP prior (post-warmup → cross_modal=True)
                if self.use_snp and snp_out is not None:
                    snp_tokens = snp_out.last_hidden
                    snp_mod_ids = torch.full((B, snp_tokens.size(1)), 2, dtype=torch.long, device=device)
                    snp_x = snp_tokens + mae.mod_embed(snp_mod_ids)
                    enc_input = torch.cat([t1_x, pet_x, snp_x], dim=1)
                else:
                    enc_input = torch.cat([t1_x, pet_x], dim=1)

                with self._mae_ctx():
                    h = mae.encoder(enc_input)

                # T1+PET portion만 사용 (SNP 부분 제외)
                h = h[:, :n_t1 + n_pet, :]
                feat = h.mean(dim=1)  # (B, D)

            else:
                # LatentMAE: patch 토큰 concat → MAE encoder
                token_parts = [t1_patch, pet_patch]
                mod_parts = [
                    torch.zeros((B, n_t1), dtype=torch.long, device=device),
                    torch.ones((B, n_pet), dtype=torch.long, device=device),
                ]
                missing_parts = [
                    real_missing[:, 0:1].expand(B, n_t1),
                    real_missing[:, 1:2].expand(B, n_pet),
                ]

                if self.use_snp and snp_out is not None:
                    snp_seq = snp_out.last_hidden  # (B, G, D)
                    n_snp = snp_seq.size(1)
                    token_parts.append(snp_seq)
                    mod_parts.append(torch.full((B, n_snp), 2, dtype=torch.long, device=device))
                    missing_parts.append(real_missing[:, 2:3].expand(B, n_snp))

                tokens = torch.cat(token_parts, dim=1)
                mod_ids = torch.cat(mod_parts, dim=1)
                T = tokens.size(1)

                token_missing = torch.cat(missing_parts, dim=1).unsqueeze(-1).expand(B, T, D)

                with self._mae_ctx():
                    mae = self._mae
                    x = tokens + mae.mod_embed(mod_ids)
                    x = torch.where(token_missing, mae.mask_embed.expand(B, T, D), x)
                    h = mae.encoder(x)

                feat = h.mean(dim=1)  # (B, D)

        elif self.mode == "cls_mean":
            enc_needs_grad = bool({"enc_lora", "full"} & self.unfreeze)
            cls_src = cls_tokens if enc_needs_grad else cls_tokens.detach()
            valid_mask = (~real_missing).float()  # (B, M)

            if self.cls_pool == "learnable":
                w = torch.softmax(self.mod_weight, dim=0)       # (M,)
                weighted = valid_mask * w.unsqueeze(0)           # (B, M)
                weighted = weighted / weighted.sum(dim=1, keepdim=True).clamp(min=1e-6)
                feat = (cls_src * weighted.unsqueeze(-1)).sum(dim=1)  # (B, D)
            else:
                valid_float = valid_mask.unsqueeze(-1)           # (B, M, 1)
                denom = valid_float.sum(dim=1).clamp(min=1e-6)   # (B, 1)
                feat = (cls_src * valid_float).sum(dim=1) / denom  # (B, D)

        elif self.mode == "transformer":
            enc_needs_grad = bool({"enc_lora", "full"} & self.unfreeze)
            cls_src = cls_tokens if enc_needs_grad else cls_tokens.detach()
            valid_mask = ~real_missing  # (B, M) bool — True = 존재
            return self.classifier(cls_src, valid_mask)  # (B, num_classes)

        else:
            raise ValueError(f"Unknown classifier mode: {self.mode}")

        # ---------- 3) classifier ----------
        return self.classifier(feat)  # (B, num_classes)


# ---------------------------------------------------------------------------
# Train / Eval
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, loader, criterion, device, amp):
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
        auc = 0.0  # 단일 클래스만 존재할 때

    f1 = f1_score(all_labels, preds, zero_division=0)

    try:
        tn, fp, fn, tp = confusion_matrix(all_labels, preds, labels=[0, 1]).ravel()
        sen = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spe = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    except ValueError:
        sen, spe = 0.0, 0.0
    bacc = (sen + spe) / 2

    return avg_loss, acc, auc, f1, bacc, sen, spe


@torch.no_grad()
def evaluate_ensemble(models, loader, criterion, device, amp):
    """여러 모델의 sigmoid 확률을 평균해서 평가."""
    for m in models:
        m.eval()
    total_loss = 0.0
    all_probs, all_labels = [], []

    for batch in loader:
        for k, v in batch.items():
            if torch.is_tensor(v):
                batch[k] = v.to(device)

        with torch.cuda.amp.autocast(enabled=amp):
            probs_list = [torch.sigmoid(m(batch)) for m in models]
            probs_avg = torch.stack(probs_list, dim=0).mean(dim=0)
            eps = 1e-7
            p_clip = probs_avg.clamp(eps, 1 - eps)
            avg_logit = torch.log(p_clip / (1 - p_clip))
            y = batch["label"].float().unsqueeze(1)
            loss = criterion(avg_logit, y)

        total_loss += loss.item()
        all_probs.append(probs_avg.cpu().numpy().ravel())
        all_labels.append(batch["label"].cpu().numpy().ravel())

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

    try:
        tn, fp, fn, tp = confusion_matrix(all_labels, preds, labels=[0, 1]).ravel()
        sen = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spe = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    except ValueError:
        sen, spe = 0.0, 0.0
    bacc = (sen + spe) / 2

    return avg_loss, acc, auc, f1, bacc, sen, spe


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
    g.add_argument("--init-ckpt", type=str, default=None,
                   help="기존 Stage3 ckpt 로 전체 모델(backbone+classifier) warm-start. "
                        "stage2-ckpt 로드 후 적용 (예: MCI 를 AD/NC Stage3 ckpt 로 초기화). strict=False.")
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
    g.add_argument("--mae-type", type=str, default="crossmodal", choices=["latent", "crossmodal"],
                   help="crossmodal(ours): CrossModalPatchMAE. latent: LatentMAE. Stage2와 동일하게.")
    g.add_argument("--mae-dec-heads", type=int, default=None,
                   help="CrossModalPatchMAE decoder heads (미지정 시 mae-heads)")
    g.add_argument("--mae-dec-mlp-ratio", type=float, default=None,
                   help="CrossModalPatchMAE decoder FFN ratio")
    g.add_argument("--shared-decoder", action="store_true",
                   help="CrossModalPatchMAE: T1/PET 동일 decoder (Stage2와 동일하게)")
    g.add_argument("--mae-dec-pos-embed", dest="mae_dec_pos_embed", action="store_true",
                   help="CrossModalPatchMAE decoder sin/cos positional embedding 재주입 (ours, 기본 ON). Stage2와 동일하게.")
    g.add_argument("--no-mae-dec-pos-embed", dest="mae_dec_pos_embed", action="store_false",
                   help="decoder positional embedding 재주입 비활성화 (Stage2와 동일 값 필수)")
    g.set_defaults(mae_dec_pos_embed=True)
    # ── Decoder design ablation (A/B/C) — Stage2와 동일하게 설정 필수 ──
    g.add_argument("--decoder-context", type=str, default="own", choices=["own", "full"],
                   help="own(A) / full(B/C). Stage2와 동일 값 필수.")
    g.add_argument("--decoder-arch", type=str, default="split", choices=["split", "joint"],
                   help="split(A/B) / joint(C). Stage2와 동일 값 필수.")
    g.add_argument("--dec-mod-embed", action="store_true",
                   help="decoder 입력에 modality embedding 재주입 (B/C). Stage2와 동일 값 필수.")
    g.add_argument("--no-snp", action="store_true",
                   help="SNP modality 완전 제거. 2-modality(T1+PET) 모델로 finetune. SNP 관련 인자 불필요.")

    # T1
    g.add_argument("--t1-encoder", type=str, default="biomedclip2d",
                   choices=["vit3d", "distanceloss3d", "biomedclip2d", "dinov2_2d"])
    g.add_argument("--t1-encoder-patch-size", type=int, nargs=3, default=[16, 16, 16],
                   help="t1-encoder=vit3d 또는 distanceloss3d일 때만 사용")

    # PET
    g.add_argument("--pet-encoder", type=str, default="biomedclip2d",
                   choices=["vit3d", "biomedclip2d", "dinov2_2d"])
    g.add_argument("--pet-encoder-patch-size", type=int, nargs=3, default=[16, 16, 16],
                   help="pet-encoder=vit3d일 때만 사용")
    g.add_argument("--biomedclip-model-name", type=str,
                   default="hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
    g.add_argument("--dinov2-model-name", type=str, default="facebook/dinov2-base",
                   help="DINOv2 HuggingFace model name (dinov2_2d encoder 사용 시)")

    # SNP (--no-snp 시 불필요)
    g.add_argument("--snp-pt-path",      type=str, default=None)
    g.add_argument("--snp-gene-list",    type=str, default="",
                   help="콤마 구분 gene 목록. 비우면 snp-pt-path의 gene_order 사용")
    g.add_argument("--snp-dnabert-dir",  type=str, default=None)
    g.add_argument("--snp-dnabert-config", type=str, default=None)
    g.add_argument("--snp-from-tf",      action="store_true")
    g.add_argument("--snp-lstm-hidden-dim",  type=int, default=120)
    g.add_argument("--snp-lstm-num-layers",  type=int, default=1)
    g.add_argument("--snp-lstm-dropout",     type=float, default=0.5)
    g.add_argument("--snp-max-gene-len",     type=int, default=128)
    g.add_argument("--snp-gene-chunk",       type=int, default=32)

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
    g.add_argument("--classifier-mode", type=str, default="cls_mean",
                   choices=["mae_encoder", "cls_mean", "transformer"],
                   help="mae_encoder: patch 토큰 → MAE encoder → mean pool → MLP  |  "
                        "cls_mean: modality encoder CLS → pooling → MLP  |  "
                        "transformer: CLS tokens → 소형 Transformer → masked mean pool → Linear")
    g.add_argument("--cls-pool", type=str, default="learnable",
                   choices=["mean", "learnable"],
                   help="cls_mean 모드 전용. mean: 단순 평균  |  learnable: modality별 학습 가중치")
    g.add_argument("--mlp-hidden-dim", type=int, nargs="+", default=[256],
                   help="MLP hidden layer dimensions (복수 지정 가능, 점진 축소 권장). "
                        "예: 256 → 1-hidden, 512 256 → 2-hidden, 0 → linear probing")
    g.add_argument("--mlp-drop",    type=float, default=0.1)
    g.add_argument("--num-classes", type=int,   default=1, help="binary=1")

    # transformer classifier 전용 옵션
    g.add_argument("--tf-cls-depth", type=int, default=2,
                   help="transformer classifier의 Transformer encoder depth")
    g.add_argument("--tf-cls-heads", type=int, default=4,
                   help="transformer classifier의 attention head 수")
    g.add_argument("--tf-cls-mlp-ratio", type=float, default=4.0,
                   help="transformer classifier의 FFN hidden dim 배율")
    g.add_argument("--tf-cls-drop", type=float, default=0.1,
                   help="transformer classifier의 dropout")

    # ================================================================
    # [4] Backbone Freeze / Unfreeze
    # ================================================================
    g = p.add_argument_group("Freeze/Unfreeze")
    g.add_argument("--unfreeze", type=str, nargs="*", default=["enc_lora"],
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
    g.add_argument("--grad-accum",   type=int,   default=1,
                   help="gradient accumulation steps. effective batch = batch-size * grad-accum. "
                        "BatchNorm 없는 모델이라 bs*accum 와 수학적으로 동일 (메모리 제약 대응).")
    g.add_argument("--amp",          action="store_true")
    g.add_argument("--pos-weight",   type=float, default=1.0,
                   help="BCE pos_weight (클래스 불균형 대응)")
    g.add_argument("--patience",     type=int,   default=10,
                   help="Early stopping patience (val-csv 미지정 시 비활성)")
    g.add_argument("--test-only",    action="store_true",
                   help="학습 없이 best_stage3.pt 로드 후 test-csv 평가만 수행")

    # ================================================================
    # [6] 런타임
    # ================================================================
    g = p.add_argument_group("Runtime")
    g.add_argument("--seed",    type=int, default=42)
    g.add_argument("--gpu",     type=int, default=0)
    g.add_argument("--out-dir", type=str, default="./outputs_stage3")
    g.add_argument("--log-dir", type=str, default="./runs_stage3")
    g.add_argument("--ckpt-dir", type=str, default=None,
                   help="(test-only) ckpt 로드 디렉터리. None이면 out-dir에서 로드")
    g.add_argument("--threshold-sweep", action="store_true",
                   help="(test-only) threshold sweep 후 best_youden/f1/sen_0.8 출력")

    args = p.parse_args()

    if not args.no_snp:
        for arg_name in ("snp_pt_path", "snp_dnabert_dir", "snp_dnabert_config"):
            if getattr(args, arg_name) is None:
                raise ValueError(f"--{arg_name.replace('_', '-')} is required (or use --no-snp)")

    return args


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
    """T1, PET, SNP encoder 구조를 생성한다. (가중치 로드는 별도)
    --no-snp 시 snp_enc=None 반환."""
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
    elif args.t1_encoder == "dinov2_2d":
        t1_enc = ImageEncoderDINOv2_2D(
            img_size=tuple(args.t1_img_size),
            model_name=args.dinov2_model_name,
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
    elif args.pet_encoder == "dinov2_2d":
        pet_enc = ImageEncoderDINOv2_2D(
            img_size=tuple(args.pet_img_size),
            model_name=args.dinov2_model_name,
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
            lstm_ckpt_path=args.snp_lstm_ckpt if not args.stage2_ckpt else None,
            gene_chunk_size=args.snp_gene_chunk,
            num_genes=num_genes,
        )
    return t1_enc, pet_enc, snp_enc


def build_stage2_model(args, num_genes, device):
    """
    Stage2 모델 구조를 생성하고 checkpoint를 로드한다.

    --stage2-ckpt 지정 시:
      LoRA 삽입 → stage2 state_dict 로드 (Stage2 LoRA 가중치까지 복원)
    --stage2-ckpt 미지정 시 (baseline):
      개별 encoder pretrained weight 사용 + LoRA 삽입 (A,B random init)
    """
    t1_enc, pet_enc, snp_enc = _build_encoders(args, num_genes)

    # --- LoRA 삽입 (stage2-ckpt 유무와 무관하게 항상 적용) ---
    frozen_encs = set(args.freeze_encoder)

    freeze_all_params(t1_enc)
    freeze_all_params(pet_enc)

    if args.lora_target == "all":
        n_blocks = len(t1_enc.vit.blocks)
        lora_layers_1based = list(range(1, n_blocks + 1))
    else:
        lora_layers_1based = list(args.hook_layers)
    lora_indices = [L - 1 for L in lora_layers_1based]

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
                snp_enc.model,
                layers_1based=lora_layers_1based,
                r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout,
            )

    # --- MAE 생성 (mae_type에 따라 분기) ---
    latent_mae = None
    cross_modal_mae = None

    if args.mae_type == "crossmodal":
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
    else:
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
        cross_modal_mae=cross_modal_mae,
        embed_dim=args.embed_dim,
        snp_contrastive=False,  # paper config: SNP not used in contrastive learning
    )

    # --- Checkpoint 로드 ---
    if args.stage2_ckpt:
        ckpt = torch.load(args.stage2_ckpt, map_location="cpu")
        state = ckpt["model"]
        # Stage3 ckpt 호환: state_dict이 "stage2." prefix를 가지면 제거 후 로드
        if any(k.startswith("stage2.") for k in state):
            state = {k[len("stage2."):]: v for k, v in state.items()
                     if k.startswith("stage2.")}
            print("[Stage3 ckpt 감지] 'stage2.' prefix 제거 후 Stage2 부분만 로드 "
                  "(classifier는 새로 초기화)")
        missing, unexpected = stage2.load_state_dict(state, strict=False)
        print(f"[Stage2 ckpt] loaded. missing={len(missing)}, unexpected={len(unexpected)}")
        if missing:
            print(f"  missing keys (처음 10개): {missing[:10]}")
        if unexpected:
            print(f"  unexpected keys (처음 10개): {unexpected[:10]}")
    else:
        print("[Baseline] 개별 encoder pretrained weight 사용 + LoRA 삽입 (A,B random init)")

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
    if args.no_snp:
        snp_gene_list = []
        num_genes = 0
        logger.info("--no-snp: SNP modality 제거, 2-modality(T1+PET) finetune")
    else:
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

    tokenizer = AutoTokenizer.from_pretrained(args.snp_dnabert_dir) if not args.no_snp else None
    collate_fn = build_collate_fn(
        tokenizer,
        max_gene_len=args.snp_max_gene_len,
        t1_img_size=t1_img_size,
        pet_img_size=pet_img_size,
        num_genes=num_genes,
    )

    def _make_dataset(csv_path):
        return MultiModalCSVDataset(
            csv_path=csv_path,
            t1_col=args.t1_col,
            pet_col=args.pet_col,
            snp_col=None if args.no_snp else args.snp_col,
            label_col=args.label_col,
            snp_pt_path=None if args.no_snp else args.snp_pt_path,
            snp_gene_list=snp_gene_list,
            transform=xform,
        )

    train_ds = _make_dataset(args.train_csv)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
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

    # ---- Stage2 모델 구조 재현 + ckpt 로드 ----
    stage2 = build_stage2_model(args, num_genes, device)

    # ---- Classifier 생성 ----
    num_mod = 2 if args.no_snp else 3
    if args.classifier_mode == "transformer":
        classifier = VarLenTransformerClassifier(
            embed_dim=args.embed_dim,
            num_modalities=num_mod,
            num_classes=args.num_classes,
            depth=args.tf_cls_depth,
            num_heads=args.tf_cls_heads,
            mlp_ratio=args.tf_cls_mlp_ratio,
            drop=args.tf_cls_drop,
        )
    else:
        # --mlp-hidden-dim: [0] → linear probing, [256] → 1-hidden, [512, 128] → multi-hidden
        h_dims = args.mlp_hidden_dim
        if len(h_dims) == 1 and h_dims[0] == 0:
            h_dims = []
        classifier = MLPClassifier(
            in_dim=args.embed_dim,
            hidden_dims=h_dims,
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
        num_modalities=num_mod,
    ).to(device)

    # --- init-ckpt: 기존 Stage3 ckpt 로 전체 모델 warm-start (예: MCI 를 AD/NC ckpt 로 초기화) ---
    if getattr(args, "init_ckpt", None):
        ick = torch.load(args.init_ckpt, map_location=device)
        istate = ick["model"] if isinstance(ick, dict) and "model" in ick else ick
        imissing, iunexpected = model.load_state_dict(istate, strict=False)
        logger.info(f"[init-ckpt] loaded from {args.init_ckpt}  "
                    f"missing={len(imissing)}, unexpected={len(iunexpected)}")
        if imissing:
            logger.info(f"  missing(처음 5): {list(imissing)[:5]}")
        if iunexpected:
            logger.info(f"  unexpected(처음 5): {list(iunexpected)[:5]}")

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Classifier mode: {args.classifier_mode}")
    if args.classifier_mode == "cls_mean":
        logger.info(f"CLS pooling: {args.cls_pool}")
    elif args.classifier_mode == "transformer":
        logger.info(f"Transformer classifier: depth={args.tf_cls_depth}, heads={args.tf_cls_heads}, "
                     f"mlp_ratio={args.tf_cls_mlp_ratio}, drop={args.tf_cls_drop}")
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
    best_auc = -1.0
    best_acc = -1.0
    best_auc_epoch = -1
    best_acc_epoch = -1
    patience_counter = 0
    best_auc_ckpt_path = os.path.join(args.out_dir, "best_auc_stage3.pt")
    best_acc_ckpt_path = os.path.join(args.out_dir, "best_acc_stage3.pt")
    # test-only 시 별도 ckpt 디렉터리에서 로드
    _ckpt_load_dir = args.ckpt_dir if args.ckpt_dir else args.out_dir
    load_auc_path = os.path.join(_ckpt_load_dir, "best_auc_stage3.pt")
    load_acc_path = os.path.join(_ckpt_load_dir, "best_acc_stage3.pt")

    # --test-only: 학습 건너뛰고 best ckpt 로드 후 test 평가만 수행
    if args.test_only:
        assert test_loader is not None, "--test-only 사용 시 --test-csv 필수"
        pos_weight = torch.tensor([args.pos_weight], device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        test_result = {}

        # 확률 캐시 (threshold sweep용)
        probs_cache = {}
        labels_cache = None

        @torch.no_grad()
        def _get_probs(m):
            m.eval()
            ps, ls = [], []
            for batch in test_loader:
                for k, v in batch.items():
                    if torch.is_tensor(v):
                        batch[k] = v.to(device)
                with torch.cuda.amp.autocast(enabled=args.amp):
                    logits = m(batch)
                ps.append(torch.sigmoid(logits).cpu().numpy().ravel())
                ls.append(batch["label"].cpu().numpy().ravel())
            return np.concatenate(ps), np.concatenate(ls)

        def _metrics_at(probs, labels, thr):
            preds = (probs >= thr).astype(int)
            acc = accuracy_score(labels, preds)
            f1 = f1_score(labels, preds, zero_division=0)
            try:
                tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
                sen = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                spe = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            except ValueError:
                sen, spe = 0.0, 0.0
            return dict(threshold=round(thr, 4),
                        acc=acc, bacc=(sen + spe) / 2,
                        sen=sen, spe=spe, f1=f1)

        def _find_best(sweep, mode):
            if mode == "youden":
                return max(sweep, key=lambda m: m["sen"] + m["spe"] - 1)
            if mode == "f1":
                return max(sweep, key=lambda m: m["f1"])
            if mode == "sen_ge_0.8":
                ok = [m for m in sweep if m["sen"] >= 0.8]
                return max(ok, key=lambda m: m["spe"]) if ok else max(sweep, key=lambda m: m["sen"])

        for ckpt_name, ckpt_path in [("best_auc", load_auc_path), ("best_acc", load_acc_path)]:
            if not os.path.isfile(ckpt_path):
                logger.info(f"[test-only] {ckpt_name} checkpoint 없음: {ckpt_path}, skip")
                continue
            best_state = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(best_state["model"])
            ep = best_state.get("epoch", -1)
            logger.info(f"[test-only] {ckpt_name} model (epoch={ep}) 로드: {ckpt_path}")

            t_loss, t_acc, t_auc, t_f1, t_bacc, t_sen, t_spe = evaluate(
                model, test_loader, criterion, device, args.amp
            )
            logger.info(
                f"[TEST-{ckpt_name}] loss={t_loss:.4f}  acc={t_acc:.4f}  auc={t_auc:.4f}  "
                f"bacc={t_bacc:.4f}  sen={t_sen:.4f}  spe={t_spe:.4f}  f1={t_f1:.4f}"
            )
            test_result[ckpt_name] = {
                "test_loss": t_loss, "test_acc": t_acc, "test_auc": t_auc,
                "test_bacc": t_bacc, "test_sen": t_sen, "test_spe": t_spe,
                "test_f1": t_f1, "best_epoch": ep,
            }

            if args.threshold_sweep:
                probs, labels = _get_probs(model)
                probs_cache[ckpt_name] = probs
                labels_cache = labels
                thrs = np.arange(0.05, 0.96, 0.05)
                sweep = [_metrics_at(probs, labels, t) for t in thrs]
                test_result[ckpt_name].update({
                    "auc": float(t_auc), "best_epoch": ep,
                    "sweep": sweep,
                    "best_youden": _find_best(sweep, "youden"),
                    "best_f1": _find_best(sweep, "f1"),
                    "best_sen_0.8": _find_best(sweep, "sen_ge_0.8"),
                })
                by = test_result[ckpt_name]["best_youden"]
                logger.info(
                    f"[SWEEP-{ckpt_name}] Youden thr={by['threshold']} "
                    f"ACC={by['acc']:.4f} SEN={by['sen']:.4f} SPE={by['spe']:.4f} "
                    f"BACC={by['bacc']:.4f} F1={by['f1']:.4f}")

        # ---- Ensemble: best_auc + best_acc 두 모델 확률 평균 ----
        if all(os.path.isfile(p) for p in [load_auc_path, load_acc_path]):
            from copy import deepcopy
            model_auc = deepcopy(model)
            model_acc = deepcopy(model)
            model_auc.load_state_dict(
                torch.load(load_auc_path, map_location=device)["model"])
            model_acc.load_state_dict(
                torch.load(load_acc_path, map_location=device)["model"])

            t_loss, t_acc, t_auc, t_f1, t_bacc, t_sen, t_spe = evaluate_ensemble(
                [model_auc, model_acc], test_loader, criterion, device, args.amp
            )
            logger.info(
                f"[TEST-ensemble] loss={t_loss:.4f}  acc={t_acc:.4f}  auc={t_auc:.4f}  "
                f"bacc={t_bacc:.4f}  sen={t_sen:.4f}  spe={t_spe:.4f}  f1={t_f1:.4f}"
            )
            test_result["ensemble"] = {
                "test_loss": t_loss, "test_acc": t_acc, "test_auc": t_auc,
                "test_bacc": t_bacc, "test_sen": t_sen, "test_spe": t_spe,
                "test_f1": t_f1,
            }
            if args.threshold_sweep and "best_auc" in probs_cache and "best_acc" in probs_cache:
                ens_probs = 0.5 * (probs_cache["best_auc"] + probs_cache["best_acc"])
                try:
                    ens_auc = float(roc_auc_score(labels_cache, ens_probs))
                except ValueError:
                    ens_auc = 0.0
                thrs = np.arange(0.05, 0.96, 0.05)
                sweep = [_metrics_at(ens_probs, labels_cache, t) for t in thrs]
                test_result["ensemble"].update({
                    "auc": ens_auc, "sweep": sweep,
                    "best_youden": _find_best(sweep, "youden"),
                    "best_f1": _find_best(sweep, "f1"),
                    "best_sen_0.8": _find_best(sweep, "sen_ge_0.8"),
                })
                by = test_result["ensemble"]["best_youden"]
                logger.info(
                    f"[SWEEP-ensemble] Youden thr={by['threshold']} "
                    f"ACC={by['acc']:.4f} SEN={by['sen']:.4f} SPE={by['spe']:.4f} "
                    f"BACC={by['bacc']:.4f} F1={by['f1']:.4f}")
            del model_auc, model_acc

        result_name = "threshold_sweep.json" if args.threshold_sweep else "test_result.json"
        result_path = os.path.join(args.out_dir, result_name)
        with open(result_path, "w") as f:
            json.dump(test_result, f, indent=2, ensure_ascii=False)
        logger.info(f"Test 결과 저장 → {result_path}")
        writer.close()
        return

    for epoch in range(args.epochs):
        # --- train ---
        model.train()
        train_loss_sum = 0.0

        accum = max(1, args.grad_accum)
        optimizer.zero_grad(set_to_none=True)
        n_batches = len(train_loader)
        for step, batch in enumerate(train_loader):
            for k, v in batch.items():
                if torch.is_tensor(v):
                    batch[k] = v.to(device)

            if args.no_snp:
                B = batch["t1"].size(0)
                batch.setdefault("missing_snp", torch.zeros(B, dtype=torch.bool, device=device))

            with torch.cuda.amp.autocast(enabled=args.amp):
                logits = model(batch)
                y = batch["label"].float().unsqueeze(1)
                loss = criterion(logits, y)

            scaler.scale(loss / accum).backward()
            if (step + 1) % accum == 0 or (step + 1) == n_batches:
                if args.grad_clip > 0 and unfreeze_set:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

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
            val_loss, val_acc, val_auc, val_f1, val_bacc, val_sen, val_spe = evaluate(
                model, val_loader, criterion, device, args.amp
            )
            writer.add_scalar("val/loss", val_loss, epoch)
            writer.add_scalar("val/acc", val_acc, epoch)
            writer.add_scalar("val/auc", val_auc, epoch)
            writer.add_scalar("val/f1", val_f1, epoch)
            writer.add_scalar("val/bacc", val_bacc, epoch)
            writer.add_scalar("val/sen", val_sen, epoch)
            writer.add_scalar("val/spe", val_spe, epoch)

            logger.info(
                f"[E{epoch:03d}] train_loss={avg_train_loss:.4f} | "
                f"val_loss={val_loss:.4f}  acc={val_acc:.4f}  auc={val_auc:.4f}  "
                f"bacc={val_bacc:.4f}  sen={val_sen:.4f}  spe={val_spe:.4f}  f1={val_f1:.4f}"
            )

            # best model 저장: AUC / ACC 각각 독립 추적
            improved = False

            if val_auc > best_auc:
                best_auc = val_auc
                best_auc_epoch = epoch
                improved = True
                torch.save(
                    {
                        "epoch": epoch,
                        "classifier": model.classifier.state_dict(),
                        "model": model.state_dict(),
                        "val_auc": val_auc,
                        "val_acc": val_acc,
                        "args": vars(args),
                    },
                    best_auc_ckpt_path,
                )
                logger.info(f"  => Best AUC model saved (AUC={val_auc:.4f}) → {best_auc_ckpt_path}")

            if val_acc > best_acc:
                best_acc = val_acc
                best_acc_epoch = epoch
                improved = True
                torch.save(
                    {
                        "epoch": epoch,
                        "classifier": model.classifier.state_dict(),
                        "model": model.state_dict(),
                        "val_auc": val_auc,
                        "val_acc": val_acc,
                        "args": vars(args),
                    },
                    best_acc_ckpt_path,
                )
                logger.info(f"  => Best ACC model saved (ACC={val_acc:.4f}) → {best_acc_ckpt_path}")

            if improved:
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= args.patience:
                    logger.info(
                        f"  Early stopping at epoch {epoch} (patience={args.patience}, "
                        f"best_auc_epoch={best_auc_epoch}, best_auc={best_auc:.4f}, "
                        f"best_acc_epoch={best_acc_epoch}, best_acc={best_acc:.4f})"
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
        logger.info(f"Best AUC epoch={best_auc_epoch}  val_auc={best_auc:.4f}")
        logger.info(f"Best ACC epoch={best_acc_epoch}  val_acc={best_acc:.4f}")

    writer.close()

    # ---- Test set 평가 ----
    if test_loader is not None:
        test_result = {}

        for ckpt_name, ckpt_path in [("best_auc", best_auc_ckpt_path), ("best_acc", best_acc_ckpt_path)]:
            if not os.path.isfile(ckpt_path):
                logger.info(f"Test 평가: {ckpt_name} checkpoint 없음, skip")
                continue
            best_state = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(best_state["model"])
            ep = best_state.get("epoch", "?")
            logger.info(f"Test 평가: {ckpt_name} model (epoch={ep}) 로드")

            t_loss, t_acc, t_auc, t_f1, t_bacc, t_sen, t_spe = evaluate(
                model, test_loader, criterion, device, args.amp
            )
            logger.info(
                f"[TEST-{ckpt_name}] loss={t_loss:.4f}  acc={t_acc:.4f}  auc={t_auc:.4f}  "
                f"bacc={t_bacc:.4f}  sen={t_sen:.4f}  spe={t_spe:.4f}  f1={t_f1:.4f}"
            )
            test_result[ckpt_name] = {
                "test_loss": t_loss, "test_acc": t_acc, "test_auc": t_auc,
                "test_bacc": t_bacc, "test_sen": t_sen, "test_spe": t_spe,
                "test_f1": t_f1, "best_epoch": best_state.get("epoch", -1),
            }

        result_path = os.path.join(args.out_dir, "test_result.json")
        with open(result_path, "w") as f:
            json.dump(test_result, f, indent=2)
        logger.info(f"Test 결과 저장 → {result_path}")


if __name__ == "__main__":
    main()
