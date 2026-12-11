# scripts/finetune.py
# -*- coding: utf-8 -*-
"""
Stage 3: Downstream Classification Finetuning

Three classification methods:
  1. mae_encoder   — Latent MAE encoder output → mean pool → MLP classifier
  2. cls_mean      — per-modality encoder CLS token → valid-token mean pooling → MLP classifier
                     (handles variable missing modalities: works for 1-3 tokens)
  3. transformer   — per-modality encoder CLS token → small Transformer encoder
                     (missing modalities excluded via key_padding_mask) → mean pool → Linear

Control trainable params with --unfreeze (combinable):
  (unset)   : freeze whole backbone, train only MLP head (linear probing)
  lora      : insert LoRA into MAE encoder + mod_embed/mask_embed + MLP head (recommended)
  mae       : unfreeze whole MAE encoder + mod_embed/mask_embed + MLP head
  enc_lora  : unfreeze the modality encoder's existing LoRA adapters (A, B)
  full      : unfreeze whole backbone (full finetune, watch for overfitting)

Usage:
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
# Selective unfreeze utilities
# ---------------------------------------------------------------------------
def _insert_lora_into_transformer_encoder(encoder: nn.TransformerEncoder, r: int, alpha: int, dropout: float):
    """Insert LoRA into the TransformerEncoder's FFN (linear1, linear2)."""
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
    """Insert LoRA only into the MAE encoder's TransformerEncoderLayer FFN (linear1, linear2).
    Supports both LatentMAE and CrossModalPatchMAE."""
    _insert_lora_into_transformer_encoder(mae.encoder, r=r, alpha=alpha, dropout=dropout)
    # make mod_embed, mask_embed trainable too
    for p in mae.mod_embed.parameters():
        p.requires_grad = True
    mae.mask_embed.requires_grad_(True)


def _unfreeze_enc_lora(module: nn.Module):
    """Set existing LoRALinear.A, .B (modality encoder) params under module to trainable."""
    for mod in module.modules():
        if isinstance(mod, LoRALinear):
            for p in mod.A.parameters():
                p.requires_grad = True
            for p in mod.B.parameters():
                p.requires_grad = True


def _unfreeze_mae_encoder(mae):
    """Set the whole LatentMAE / CrossModalPatchMAE encoder, mod_embed, mask_embed to trainable."""
    for p in mae.encoder.parameters():
        p.requires_grad = True
    for p in mae.mod_embed.parameters():
        p.requires_grad = True
    mae.mask_embed.requires_grad_(True)


# ---------------------------------------------------------------------------
# Classifier definition
# ---------------------------------------------------------------------------
class MLPClassifier(nn.Module):
    """Classifier head.

    hidden_dims:
      - int 0       → single Linear(in_dim → num_classes) layer (linear probing)
      - int N       → Linear → GELU → Dropout → Linear (backward compatible)
      - list [a, b] → Linear(in_dim→a) → LN → GELU → Drop → Linear(a→b) → LN → GELU → Drop → Linear(b→out)
    """
    def __init__(self, in_dim: int, hidden_dims, num_classes: int, drop: float = 0.1):
        super().__init__()
        # convert int → list (backward compatible)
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
# Stage3 Model: Stage2 backbone (selective freeze) + classifier
# ---------------------------------------------------------------------------
class Stage3Model(nn.Module):
    """
    Finetuning model using the Stage2 model as backbone with a classifier attached.

    mode:
      - "mae_encoder":   patch tokens → MAE encoder → mean pool → MLP
      - "cls_mean":      modality encoder CLS → pooling (mean or learnable) → MLP
      - "transformer":   modality encoder CLS → small Transformer → masked mean pool → Linear

    unfreeze: control trainable params with a set of {"lora", "mae", "enc_lora", "full"}
      - empty set    : freeze whole backbone, train only classifier head (linear probing)
      - {"lora"}     : insert LoRA into MAE encoder + mod_embed/mask_embed + head (recommended)
      - {"mae"}      : unfreeze whole MAE encoder + mod_embed/mask_embed + head
      - {"enc_lora"} : unfreeze the modality encoder's existing LoRA adapters (A,B)
      - {"full"}     : train whole backbone (watch for overfitting)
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

        # determine MAE object (LatentMAE or CrossModalPatchMAE)
        self._mae = stage2.latent_mae or stage2.cross_modal_mae
        self._mae_type = "crossmodal" if stage2.cross_modal_mae is not None else "latent"

        # Step 1: freeze whole backbone
        freeze_all_params(self.stage2)

        # Step 2: selective unfreeze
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
        """Return a context manager depending on whether encoder forward needs gradients."""
        need_grad = bool({"lora", "enc_lora", "full"} & self.unfreeze)
        return contextlib.nullcontext() if need_grad else torch.no_grad()

    def _mae_ctx(self):
        """Return a context manager depending on whether MAE encoder forward needs gradients."""
        need_grad = bool({"mae", "full"} & self.unfreeze)
        return contextlib.nullcontext() if need_grad else torch.no_grad()

    def forward(self, batch: dict) -> torch.Tensor:
        """Returns: logits (B, num_classes)"""
        device = next(self.classifier.parameters()).device
        D = self.embed_dim
        M = self.num_modalities  # 2 or 3

        # ---------- 1) modality encoders → tokens ----------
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

        # ---------- 2) feature extraction per method ----------
        if self.mode == "mae_encoder":
            t1_patch  = t1_out.last_hidden[:, 1:, :]   # (B, N_t1, D)
            pet_patch = pet_out.last_hidden[:, 1:, :]   # (B, N_pet, D)

            n_t1  = t1_patch.size(1)
            n_pet = pet_patch.size(1)

            if self._mae_type == "crossmodal":
                # CrossModalPatchMAE: encoder only (skip decoder)
                mae = self._mae
                t1_mod_ids = torch.zeros((B, n_t1), dtype=torch.long, device=device)
                pet_mod_ids = torch.ones((B, n_pet), dtype=torch.long, device=device)

                t1_x = t1_patch + mae.mod_embed(t1_mod_ids)
                pet_x = pet_patch + mae.mod_embed(pet_mod_ids)

                # missing modality → replace with mask_embed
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

                # use only the T1+PET portion (exclude the SNP part)
                h = h[:, :n_t1 + n_pet, :]
                feat = h.mean(dim=1)  # (B, D)

            else:
                # LatentMAE: concat patch tokens → MAE encoder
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
            valid_mask = ~real_missing  # (B, M) bool — True = present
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
        auc = 0.0  # when only a single class is present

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
    """Evaluate by averaging sigmoid probabilities across multiple models."""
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
    # [1] Data
    # ================================================================
    g = p.add_argument_group("Data")
    g.add_argument("--train-csv", type=str, required=True, help="training CSV (baseline)")
    g.add_argument("--val-csv",   type=str, default=None,  help="validation CSV. If unset, validation is skipped")
    g.add_argument("--test-csv",  type=str, default=None,  help="test CSV. Evaluate with best model after training")
    g.add_argument("--t1-col",    type=str, default="t1_path")
    g.add_argument("--pet-col",   type=str, default="pet_path")
    g.add_argument("--snp-col",   type=str, default="snp")
    g.add_argument("--label-col", type=str, default="label")
    g.add_argument("--t1-img-size",  type=int, nargs=3, default=[128, 128, 128])
    g.add_argument("--pet-img-size", type=int, nargs=3, default=[128, 128, 128])
    g.add_argument("--batch-size",   type=int, default=2)
    g.add_argument("--num-workers",  type=int, default=8)

    # ================================================================
    # [2] Stage2 Checkpoint & architecture reproduction
    #     Must match the Stage2 training command exactly for the checkpoint to load correctly
    # ================================================================
    g = p.add_argument_group("Stage2 (checkpoint & architecture)")
    g.add_argument("--stage2-ckpt", type=str, default=None,
                   help="Stage2 checkpoint. If unset, use per-encoder pretrained weights (baseline)")
    g.add_argument("--init-ckpt", type=str, default=None,
                   help="Warm-start the whole model (backbone+classifier) from an existing Stage3 ckpt. "
                        "Applied after loading stage2-ckpt (e.g. init MCI from an AD/NC Stage3 ckpt). strict=False.")
    g.add_argument("--t1-ckpt", type=str, default=None,
                   help="T1 encoder pretrained ckpt (used when stage2-ckpt is unset)")
    g.add_argument("--pet-ckpt", type=str, default=None,
                   help="PET encoder pretrained ckpt (used when stage2-ckpt is unset)")
    g.add_argument("--snp-lstm-ckpt", type=str, default=None,
                   help="LSTM pretrained ckpt (used when stage2-ckpt is unset)")
    g.add_argument("--hook-layers", type=int, nargs="+", default=[6, 9, 12],
                   help="hook layer indices, same as Stage2")
    g.add_argument("--embed-dim", type=int, default=768,
                   help="Encoder output embedding dimension (same as Stage2)")
    g.add_argument("--mae-depth", type=int, default=4,
                   help="[deprecated → --mae-enc-depth/--mae-dec-depth] fallback when unset")
    g.add_argument("--mae-enc-depth", type=int, default=None,
                   help="LatentMAE encoder depth (same as Stage2). Falls back to --mae-depth when unset")
    g.add_argument("--mae-dec-depth", type=int, default=None,
                   help="LatentMAE decoder depth (same as Stage2). Falls back to --mae-depth when unset")
    g.add_argument("--mae-heads", type=int, default=8,
                   help="LatentMAE attention heads (same as Stage2)")
    g.add_argument("--mae-type", type=str, default="crossmodal", choices=["latent", "crossmodal"],
                   help="crossmodal(ours): CrossModalPatchMAE. latent: LatentMAE. Same as Stage2.")
    g.add_argument("--mae-dec-heads", type=int, default=None,
                   help="CrossModalPatchMAE decoder heads (falls back to mae-heads when unset)")
    g.add_argument("--mae-dec-mlp-ratio", type=float, default=None,
                   help="CrossModalPatchMAE decoder FFN ratio")
    g.add_argument("--shared-decoder", action="store_true",
                   help="CrossModalPatchMAE: shared T1/PET decoder (same as Stage2)")
    g.add_argument("--mae-dec-pos-embed", dest="mae_dec_pos_embed", action="store_true",
                   help="Re-inject sin/cos positional embedding into the CrossModalPatchMAE decoder (ours, ON by default). Same as Stage2.")
    g.add_argument("--no-mae-dec-pos-embed", dest="mae_dec_pos_embed", action="store_false",
                   help="Disable decoder positional embedding re-injection (must match the Stage2 value)")
    g.set_defaults(mae_dec_pos_embed=True)
    # ── Decoder design ablation (A/B/C) — must be set the same as Stage2 ──
    g.add_argument("--decoder-context", type=str, default="own", choices=["own", "full"],
                   help="own(A) / full(B/C). Must match the Stage2 value.")
    g.add_argument("--decoder-arch", type=str, default="split", choices=["split", "joint"],
                   help="split(A/B) / joint(C). Must match the Stage2 value.")
    g.add_argument("--dec-mod-embed", action="store_true",
                   help="Re-inject modality embedding into decoder input (B/C). Must match the Stage2 value.")
    g.add_argument("--no-snp", action="store_true",
                   help="Remove the SNP modality entirely. Finetune as a 2-modality (T1+PET) model. SNP-related args not needed.")

    # T1
    g.add_argument("--t1-encoder", type=str, default="biomedclip2d",
                   choices=["vit3d", "distanceloss3d", "biomedclip2d", "dinov2_2d"])
    g.add_argument("--t1-encoder-patch-size", type=int, nargs=3, default=[16, 16, 16],
                   help="used only when t1-encoder=vit3d or distanceloss3d")

    # PET
    g.add_argument("--pet-encoder", type=str, default="biomedclip2d",
                   choices=["vit3d", "biomedclip2d", "dinov2_2d"])
    g.add_argument("--pet-encoder-patch-size", type=int, nargs=3, default=[16, 16, 16],
                   help="used only when pet-encoder=vit3d")
    g.add_argument("--biomedclip-model-name", type=str,
                   default="hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
    g.add_argument("--dinov2-model-name", type=str, default="facebook/dinov2-base",
                   help="DINOv2 HuggingFace model name (when using the dinov2_2d encoder)")

    # SNP (not needed with --no-snp)
    g.add_argument("--snp-pt-path",      type=str, default=None)
    g.add_argument("--snp-gene-list",    type=str, default="",
                   help="comma-separated gene list. If empty, use snp-pt-path's gene_order")
    g.add_argument("--snp-dnabert-dir",  type=str, default=None)
    g.add_argument("--snp-dnabert-config", type=str, default=None)
    g.add_argument("--snp-from-tf",      action="store_true")
    g.add_argument("--snp-lstm-hidden-dim",  type=int, default=120)
    g.add_argument("--snp-lstm-num-layers",  type=int, default=1)
    g.add_argument("--snp-lstm-dropout",     type=float, default=0.5)
    g.add_argument("--snp-max-gene-len",     type=int, default=128)
    g.add_argument("--snp-gene-chunk",       type=int, default=32)

    # LoRA architecture reproduction (same as Stage2 settings)
    g.add_argument("--lora-r",       type=int,   default=32)
    g.add_argument("--lora-alpha",   type=int,   default=64)
    g.add_argument("--lora-dropout", type=float, default=0.0)
    g.add_argument("--lora-target",  type=str,   default="hook", choices=["hook", "all"],
                   help="Set the same as Stage2. 'hook'=hook-layers only, 'all'=all blocks")
    g.add_argument("--freeze-encoder", type=str, nargs="+", default=[],
                   choices=["t1", "pet", "snp"],
                   help="Encoders fully frozen in Stage2 (no LoRA inserted). Same as Stage2 settings")

    # ================================================================
    # [3] Classifier
    # ================================================================
    g = p.add_argument_group("Classifier")
    g.add_argument("--classifier-mode", type=str, default="cls_mean",
                   choices=["mae_encoder", "cls_mean", "transformer"],
                   help="mae_encoder: patch tokens → MAE encoder → mean pool → MLP  |  "
                        "cls_mean: modality encoder CLS → pooling → MLP  |  "
                        "transformer: CLS tokens → small Transformer → masked mean pool → Linear")
    g.add_argument("--cls-pool", type=str, default="learnable",
                   choices=["mean", "learnable"],
                   help="cls_mean mode only. mean: simple average  |  learnable: per-modality learned weights")
    g.add_argument("--mlp-hidden-dim", type=int, nargs="+", default=[256],
                   help="MLP hidden layer dimensions (multiple allowed, gradual reduction recommended). "
                        "e.g. 256 → 1-hidden, 512 256 → 2-hidden, 0 → linear probing")
    g.add_argument("--mlp-drop",    type=float, default=0.1)
    g.add_argument("--num-classes", type=int,   default=1, help="binary=1")

    # transformer classifier specific options
    g.add_argument("--tf-cls-depth", type=int, default=2,
                   help="Transformer encoder depth of the transformer classifier")
    g.add_argument("--tf-cls-heads", type=int, default=4,
                   help="number of attention heads of the transformer classifier")
    g.add_argument("--tf-cls-mlp-ratio", type=float, default=4.0,
                   help="FFN hidden dim ratio of the transformer classifier")
    g.add_argument("--tf-cls-drop", type=float, default=0.1,
                   help="dropout of the transformer classifier")

    # ================================================================
    # [4] Backbone Freeze / Unfreeze
    # ================================================================
    g = p.add_argument_group("Freeze/Unfreeze")
    g.add_argument("--unfreeze", type=str, nargs="*", default=["enc_lora"],
                   choices=["lora", "mae", "enc_lora", "full"],
                   help=(
                       "backbone params to train (multiple allowed). "
                       "unset: freeze whole backbone (linear probing). "
                       "lora: insert LoRA into MAE encoder + mod_embed/mask_embed + MLP (recommended). "
                       "mae: unfreeze whole MAE encoder + mod_embed/mask_embed + MLP. "
                       "enc_lora: unfreeze modality encoder's existing LoRA adapters (A,B). "
                       "full: whole backbone (watch for overfitting)."
                   ))

    # ================================================================
    # [5] Training
    # ================================================================
    g = p.add_argument_group("Training")
    g.add_argument("--epochs",       type=int,   default=50)
    g.add_argument("--lr",           type=float, default=1e-3)
    g.add_argument("--weight-decay", type=float, default=0.01)
    g.add_argument("--grad-clip",    type=float, default=1.0,
                   help="gradient clipping norm (effective when --unfreeze is used)")
    g.add_argument("--grad-accum",   type=int,   default=1,
                   help="gradient accumulation steps. effective batch = batch-size * grad-accum. "
                        "Model has no BatchNorm so this is mathematically equivalent to bs*accum (handles memory limits).")
    g.add_argument("--amp",          action="store_true")
    g.add_argument("--pos-weight",   type=float, default=1.0,
                   help="BCE pos_weight (handles class imbalance)")
    g.add_argument("--patience",     type=int,   default=10,
                   help="Early stopping patience (disabled when val-csv is unset)")
    g.add_argument("--test-only",    action="store_true",
                   help="Skip training; load best_stage3.pt and only evaluate test-csv")

    # ================================================================
    # [6] Runtime
    # ================================================================
    g = p.add_argument_group("Runtime")
    g.add_argument("--seed",    type=int, default=42)
    g.add_argument("--gpu",     type=int, default=0)
    g.add_argument("--out-dir", type=str, default="./outputs_stage3")
    g.add_argument("--log-dir", type=str, default="./runs_stage3")
    g.add_argument("--ckpt-dir", type=str, default=None,
                   help="(test-only) ckpt load directory. If None, load from out-dir")
    g.add_argument("--threshold-sweep", action="store_true",
                   help="(test-only) run threshold sweep then print best_youden/f1/sen_0.8")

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
        raise ValueError("--snp-gene-list is empty and --snp-pt-path is missing.")
    obj = torch.load(snp_pt_path, map_location="cpu")
    gene_order = obj.get("gene_order", [])
    if not gene_order:
        raise ValueError("--snp-gene-list is empty and the pt file has no gene_order.")
    return [str(g) for g in gene_order]


# ---------------------------------------------------------------------------
# Reproduce Stage2 model architecture + load checkpoint
# ---------------------------------------------------------------------------
def _build_encoders(args, num_genes):
    """Build the T1, PET, SNP encoder architectures. (weight loading is separate)
    Returns snp_enc=None with --no-snp."""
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
    Build the Stage2 model architecture and load the checkpoint.

    When --stage2-ckpt is set:
      insert LoRA → load stage2 state_dict (restores Stage2 LoRA weights too)
    When --stage2-ckpt is unset (baseline):
      use per-encoder pretrained weights + insert LoRA (A,B random init)
    """
    t1_enc, pet_enc, snp_enc = _build_encoders(args, num_genes)

    # --- insert LoRA (always applied, regardless of stage2-ckpt) ---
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

    # --- build MAE (branch by mae_type) ---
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

    # --- assemble MultiModalStage2Model ---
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

    # --- load checkpoint ---
    if args.stage2_ckpt:
        ckpt = torch.load(args.stage2_ckpt, map_location="cpu")
        state = ckpt["model"]
        # Stage3 ckpt compatibility: if state_dict has a "stage2." prefix, strip it before loading
        if any(k.startswith("stage2.") for k in state):
            state = {k[len("stage2."):]: v for k, v in state.items()
                     if k.startswith("stage2.")}
            print("[Stage3 ckpt detected] stripped 'stage2.' prefix and loaded only the Stage2 part "
                  "(classifier is re-initialized)")
        missing, unexpected = stage2.load_state_dict(state, strict=False)
        print(f"[Stage2 ckpt] loaded. missing={len(missing)}, unexpected={len(unexpected)}")
        if missing:
            print(f"  missing keys (first 10): {missing[:10]}")
        if unexpected:
            print(f"  unexpected keys (first 10): {unexpected[:10]}")
    else:
        print("[Baseline] using per-encoder pretrained weights + LoRA insertion (A,B random init)")

    return stage2


def _log_config(logger, args):
    """Log all settings at the start of training."""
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
        logger.info("--no-snp: removed SNP modality, 2-modality (T1+PET) finetune")
    else:
        snp_gene_list = _resolve_gene_list(args.snp_gene_list, args.snp_pt_path)
        num_genes = len(snp_gene_list)
        logger.info(f"Gene list: {num_genes} genes — {snp_gene_list[:5]}...")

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

    # ---- reproduce Stage2 model architecture + load ckpt ----
    stage2 = build_stage2_model(args, num_genes, device)

    # ---- build classifier ----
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

    # ---- assemble Stage3 model ----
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

    # --- init-ckpt: warm-start the whole model from an existing Stage3 ckpt (e.g. init MCI from an AD/NC ckpt) ---
    if getattr(args, "init_ckpt", None):
        ick = torch.load(args.init_ckpt, map_location=device)
        istate = ick["model"] if isinstance(ick, dict) and "model" in ick else ick
        imissing, iunexpected = model.load_state_dict(istate, strict=False)
        logger.info(f"[init-ckpt] loaded from {args.init_ckpt}  "
                    f"missing={len(imissing)}, unexpected={len(iunexpected)}")
        if imissing:
            logger.info(f"  missing (first 5): {list(imissing)[:5]}")
        if iunexpected:
            logger.info(f"  unexpected (first 5): {list(iunexpected)[:5]}")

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

    # ---- training loop ----
    best_auc = -1.0
    best_acc = -1.0
    best_auc_epoch = -1
    best_acc_epoch = -1
    patience_counter = 0
    best_auc_ckpt_path = os.path.join(args.out_dir, "best_auc_stage3.pt")
    best_acc_ckpt_path = os.path.join(args.out_dir, "best_acc_stage3.pt")
    # for test-only, load from a separate ckpt directory
    _ckpt_load_dir = args.ckpt_dir if args.ckpt_dir else args.out_dir
    load_auc_path = os.path.join(_ckpt_load_dir, "best_auc_stage3.pt")
    load_acc_path = os.path.join(_ckpt_load_dir, "best_acc_stage3.pt")

    # --test-only: skip training, load best ckpt, and only run test evaluation
    if args.test_only:
        assert test_loader is not None, "--test-csv is required when using --test-only"
        pos_weight = torch.tensor([args.pos_weight], device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        test_result = {}

        # probability cache (for threshold sweep)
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
                logger.info(f"[test-only] {ckpt_name} checkpoint not found: {ckpt_path}, skip")
                continue
            best_state = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(best_state["model"])
            ep = best_state.get("epoch", -1)
            logger.info(f"[test-only] loaded {ckpt_name} model (epoch={ep}): {ckpt_path}")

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

        # ---- Ensemble: average probabilities of the best_auc + best_acc models ----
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
        logger.info(f"Saved test results → {result_path}")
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

            # save best model: track AUC / ACC independently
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
            # no val → save every epoch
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

    # save final epoch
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

    # ---- Test set evaluation ----
    if test_loader is not None:
        test_result = {}

        for ckpt_name, ckpt_path in [("best_auc", best_auc_ckpt_path), ("best_acc", best_acc_ckpt_path)]:
            if not os.path.isfile(ckpt_path):
                logger.info(f"Test eval: {ckpt_name} checkpoint not found, skip")
                continue
            best_state = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(best_state["model"])
            ep = best_state.get("epoch", "?")
            logger.info(f"Test eval: loaded {ckpt_name} model (epoch={ep})")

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
        logger.info(f"Saved test results → {result_path}")


if __name__ == "__main__":
    main()
