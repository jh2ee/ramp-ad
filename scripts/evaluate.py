# scripts/evaluate_representation.py
# -*- coding: utf-8 -*-
"""
Evaluate Representation Quality + Local Consistency of a Stage2 checkpoint.

1. Representation Quality:
   - Silhouette score (cosine distance)
   - Intra-class cosine similarity
   - Inter-class cosine similarity

2. Local Consistency:
   - Patch-level similarity (adjacent patch cosine sim)
   - Patch variance (within-sample patch feature norm std)
   - Reconstruction consistency (MAE reconstruction R², MAE models only)

Output:
   - representation_quality.csv
   - local_consistency.csv
   - console summary

Usage:
  python evaluate_representation.py \
    --ckpt checkpoint.pt \
    --csv  test.csv \
    --snp-pt-path 10gene.pt \
    --snp-dnabert-dir checkpoint-230000 \
    --snp-dnabert-config config.json \
    --gpu 0 --amp
"""

import argparse
import csv
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast
from sklearn.metrics import silhouette_score as sklearn_silhouette
from sklearn.preprocessing import normalize as sk_normalize

from transformers import AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ramp.data.csv_dataset import MultiModalCSVDataset
from ramp.data.transforms import build_monai_transforms
from ramp.data.collate import build_collate_fn
from ramp.models.encoders import (
    ImageEncoderViT3D,
    ImageEncoderDistanceLoss3D,
    ImageEncoderBioMedCLIP2D,
    TextEncoderDNABERTLSTM,
)
from ramp.models.latent_mae import LatentMAE
from ramp.models.multimodal import MultiModalStage2Model
from ramp.utils.lora import (
    replace_linear_with_lora,
    apply_lora_to_bert_layers,
    freeze_all_params,
)


# ═══════════════════════════════════════════════════════════════════
# Args
# ═══════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        "Representation Quality & Local Consistency Evaluation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--csv", type=str, required=True, help="Test CSV")
    p.add_argument("--out-dir", type=str, default=None,
                   help="Output directory for results (defaults to the ckpt directory)")
    p.add_argument("--n-samples", type=int, default=500)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=4)

    # Reconstruction consistency
    p.add_argument("--recon-mask-ratio", type=float, default=0.5,
                   help="Masking ratio used for reconstruction consistency evaluation")
    p.add_argument("--recon-n-trials", type=int, default=5,
                   help="Number of repeats for reconstruction consistency evaluation")

    # override / fallback
    p.add_argument("--snp-pt-path", type=str, default=None)
    p.add_argument("--snp-dnabert-dir", type=str, default=None)
    p.add_argument("--snp-dnabert-config", type=str, default=None)
    p.add_argument("--snp-from-tf", action="store_true", default=None)

    # model architecture override (used when ckpt has no args)
    p.add_argument("--t1-encoder", type=str, default=None,
                   choices=["vit3d", "distanceloss3d", "biomedclip2d", "dinov2_2d"])
    p.add_argument("--pet-encoder", type=str, default=None,
                   choices=["vit3d", "biomedclip2d", "dinov2_2d"])
    p.add_argument("--t1-img-size", type=int, nargs=3, default=None)
    p.add_argument("--pet-img-size", type=int, nargs=3, default=None)
    p.add_argument("--t1-patch-size", type=int, nargs=3, default=None)
    p.add_argument("--pet-patch-size", type=int, nargs=3, default=None)
    p.add_argument("--hook-layers", type=int, nargs="+", default=None)
    p.add_argument("--embed-dim", type=int, default=None)
    p.add_argument("--proj-dim", type=int, default=None)
    p.add_argument("--lora-r", type=int, default=None)
    p.add_argument("--lora-alpha", type=int, default=None)
    p.add_argument("--lora-dropout", type=float, default=None)
    p.add_argument("--lora-target", type=str, default=None, choices=["hook", "all"])
    p.add_argument("--no-recon", action="store_true", default=False)
    p.add_argument("--biomedclip-model-name", type=str, default=None)

    p.add_argument("--layers", type=int, nargs="+", default=None)
    return p.parse_args()


# ═══════════════════════════════════════════════════════════════════
# Model rebuild (same as visualize.py)
# ═══════════════════════════════════════════════════════════════════

def _resolve_gene_list(snp_gene_list_arg, snp_pt_path):
    if snp_gene_list_arg:
        return [g.strip() for g in str(snp_gene_list_arg).split(",") if g.strip()]
    obj = torch.load(snp_pt_path, map_location="cpu")
    gene_order = obj.get("gene_order", [])
    if not gene_order:
        raise ValueError("pt file has no gene_order.")
    return [str(g) for g in gene_order]


def _infer_config_from_state_dict(sd: dict) -> dict:
    """Infer model config from state_dict when the checkpoint has no args."""
    cfg = {}
    if "proj.t1.fc1.weight" in sd:
        cfg["embed_dim"] = sd["proj.t1.fc1.weight"].shape[0]
    if "proj.t1.fc2.weight" in sd:
        cfg["proj_dim"] = sd["proj.t1.fc2.weight"].shape[0]
    cfg["no_recon"] = not any("latent_mae" in k for k in sd)
    cfg["snp_contrastive"] = any(k.startswith("proj.snp") for k in sd)
    t1_lora = any(".A.weight" in k for k in sd if k.startswith("t1_encoder."))
    pet_lora = any(".A.weight" in k for k in sd if k.startswith("pet_encoder."))
    snp_lora = any(".A.weight" in k for k in sd if k.startswith("snp_encoder."))
    cfg["has_lora"] = t1_lora or pet_lora
    freeze = []
    if not t1_lora:
        freeze.append("t1")
    if not pet_lora:
        freeze.append("pet")
    if not snp_lora:
        freeze.append("snp")
    cfg["freeze_encoder"] = freeze
    has_split_qkv = any("t1_encoder.vit.blocks.0.attn.q.weight" in k for k in sd)
    if has_split_qkv:
        cfg["t1_encoder"] = "biomedclip2d"
    has_pet_split = any("pet_encoder.vit.blocks.0.attn.q.weight" in k for k in sd)
    if has_pet_split:
        cfg["pet_encoder"] = "biomedclip2d"
    return cfg


def build_model_from_ckpt(ckpt_path, device, override_args=None):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    sa = ckpt.get("args", None)

    if sa is None:
        print("[ckpt] 'args' not found — inferring config from state_dict + CLI args")
        inferred = _infer_config_from_state_dict(ckpt["model"])
        sa = {}
        oa = override_args

        sa["embed_dim"] = getattr(oa, "embed_dim", None) or inferred.get("embed_dim", 768)
        sa["proj_dim"] = getattr(oa, "proj_dim", None) or inferred.get("proj_dim", 256)
        sa["no_recon"] = getattr(oa, "no_recon", False) or inferred.get("no_recon", False)
        sa["snp_contrastive"] = inferred.get("snp_contrastive", False)
        sa["hook_layers"] = getattr(oa, "hook_layers", None) or [6, 9, 12]
        sa["temperature"] = 0.07
        sa["contrastive_weights"] = [1.0] * len(sa["hook_layers"])

        sa["t1_encoder"] = getattr(oa, "t1_encoder", None) or inferred.get("t1_encoder", "biomedclip2d")
        sa["pet_encoder"] = getattr(oa, "pet_encoder", None) or inferred.get("pet_encoder", "biomedclip2d")
        sa["t1_img_size"] = list(getattr(oa, "t1_img_size", None) or [128, 128, 128])
        sa["pet_img_size"] = list(getattr(oa, "pet_img_size", None) or [128, 128, 128])
        sa["t1_patch_size"] = list(getattr(oa, "t1_patch_size", None) or [16, 16, 16])
        sa["pet_patch_size"] = list(getattr(oa, "pet_patch_size", None) or [16, 16, 16])
        sa["biomedclip_model_name"] = (
            getattr(oa, "biomedclip_model_name", None)
            or "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        )

        if inferred.get("has_lora", False):
            sa["lora_r"] = getattr(oa, "lora_r", None) or 32
            sa["lora_alpha"] = getattr(oa, "lora_alpha", None) or 64
            sa["lora_dropout"] = getattr(oa, "lora_dropout", None) or 0.0
            sa["lora_target"] = getattr(oa, "lora_target", None) or "hook"
        else:
            sa["lora_r"] = 0

        sa["snp_pt_path"] = getattr(oa, "snp_pt_path", None)
        sa["snp_dnabert_dir"] = getattr(oa, "snp_dnabert_dir", None)
        sa["snp_dnabert_config"] = getattr(oa, "snp_dnabert_config", None)
        sa["snp_from_tf"] = bool(getattr(oa, "snp_from_tf", False) or False)
        sa["snp_gene_list"] = ""
        sa["snp_lstm_hidden_dim"] = 120
        sa["snp_lstm_num_layers"] = 1
        sa["snp_lstm_dropout"] = 0.5
        sa["snp_gene_chunk"] = 32
        sa["snp_max_gene_len"] = 128
        sa["freeze_encoder"] = inferred.get("freeze_encoder", [])
        sa["recon_branch"] = "cls"
        sa["mae_depth"] = 4
        sa["mae_heads"] = 8

        required_paths = ["snp_pt_path", "snp_dnabert_dir", "snp_dnabert_config"]
        for k in required_paths:
            if sa.get(k) is None:
                raise ValueError(f"ckpt has no args, so the --{k.replace('_', '-')} CLI argument is required.")
    else:
        if override_args:
            for key in ["snp_pt_path", "snp_dnabert_dir", "snp_dnabert_config", "snp_from_tf"]:
                val = getattr(override_args, key, None)
                if val is not None:
                    sa[key] = val

    snp_gene_list = _resolve_gene_list(sa.get("snp_gene_list", ""), sa["snp_pt_path"])
    num_genes = len(snp_gene_list)

    t1_img_size = tuple(sa.get("t1_img_size", (128, 128, 128)))
    pet_img_size = tuple(sa.get("pet_img_size", (128, 128, 128)))
    hook_layers = sa.get("hook_layers", [6, 9, 12])
    embed_dim = sa.get("embed_dim", 768)

    t1_encoder = sa.get("t1_encoder", "biomedclip2d")
    if t1_encoder == "distanceloss3d":
        t1_enc = ImageEncoderDistanceLoss3D(
            img_size=t1_img_size,
            patch_size=tuple(sa.get("t1_patch_size", sa.get("t1_encoder_patch_size", (16, 16, 16)))),
        )
    elif t1_encoder == "biomedclip2d":
        t1_enc = ImageEncoderBioMedCLIP2D(
            img_size=t1_img_size,
            model_name=sa.get("biomedclip_model_name",
                              "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"),
            in_chans=1,
        )
    else:
        t1_enc = ImageEncoderViT3D(
            img_size=t1_img_size,
            patch_size=tuple(sa.get("t1_patch_size", (16, 16, 16))),
            in_chans=1,
        )

    pet_encoder = sa.get("pet_encoder", "biomedclip2d")
    if pet_encoder == "biomedclip2d":
        pet_enc = ImageEncoderBioMedCLIP2D(
            img_size=pet_img_size,
            model_name=sa.get("biomedclip_model_name",
                              "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"),
            in_chans=1,
        )
    else:
        pet_enc = ImageEncoderViT3D(
            img_size=pet_img_size,
            patch_size=tuple(sa.get("pet_patch_size", (16, 16, 16))),
            in_chans=1,
        )

    snp_enc = TextEncoderDNABERTLSTM(
        bert_ckpt_dir=sa["snp_dnabert_dir"],
        bert_config_path=sa["snp_dnabert_config"],
        bert_from_tf=sa.get("snp_from_tf", False),
        hidden_dim=sa.get("snp_lstm_hidden_dim", 120),
        n_layers=sa.get("snp_lstm_num_layers", 1),
        drop_prob=sa.get("snp_lstm_dropout", 0.5),
        out_dim=embed_dim,
        gene_chunk_size=sa.get("snp_gene_chunk", 32),
        num_genes=num_genes,
    )

    frozen_encs = set(sa.get("freeze_encoder", []))
    freeze_all_params(t1_enc)
    freeze_all_params(pet_enc)

    lora_r = sa.get("lora_r", 32)
    if lora_r and lora_r > 0:
        lora_target = sa.get("lora_target", "hook")
        lora_alpha = sa.get("lora_alpha", 64)
        lora_dropout = sa.get("lora_dropout", 0.0)

        if lora_target == "all":
            n_blocks = len(t1_enc.vit.blocks)
            lora_layers_1based = list(range(1, n_blocks + 1))
        else:
            lora_layers_1based = list(hook_layers)
        lora_indices = [L - 1 for L in lora_layers_1based]

        for idx in lora_indices:
            if "t1" not in frozen_encs:
                replace_linear_with_lora(t1_enc.vit.blocks[idx], r=lora_r, alpha=lora_alpha, dropout=lora_dropout)
            if "pet" not in frozen_encs:
                replace_linear_with_lora(pet_enc.vit.blocks[idx], r=lora_r, alpha=lora_alpha, dropout=lora_dropout)

        freeze_all_params(snp_enc)
        if "snp" not in frozen_encs:
            apply_lora_to_bert_layers(
                snp_enc.model, layers_1based=lora_layers_1based,
                r=lora_r, alpha=lora_alpha, dropout=lora_dropout,
            )
    else:
        freeze_all_params(snp_enc)
        print("[ckpt] No LoRA detected — loading without LoRA")

    no_recon = sa.get("no_recon", False)
    latent_mae = None if no_recon else LatentMAE(
        dim=embed_dim,
        enc_depth=sa.get("mae_enc_depth") or sa.get("mae_depth", 4),
        dec_depth=sa.get("mae_dec_depth") or sa.get("mae_depth", 4),
        heads=sa.get("mae_heads", 8),
    )

    model = MultiModalStage2Model(
        t1_encoder=t1_enc, pet_encoder=pet_enc, snp_encoder=snp_enc,
        hook_layers=hook_layers,
        proj_dim=sa.get("proj_dim", 256),
        temperature=sa.get("temperature", 0.07),
        latent_mae=latent_mae,
        snp_contrastive=sa.get("snp_contrastive", False),
    )

    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    print(f"[ckpt] loaded. missing={len(missing)}, unexpected={len(unexpected)}")

    model = model.to(device)
    model.eval()

    info = dict(
        hook_layers=hook_layers,
        t1_img_size=t1_img_size,
        pet_img_size=pet_img_size,
        snp_pt_path=sa["snp_pt_path"],
        snp_dnabert_dir=sa["snp_dnabert_dir"],
        snp_gene_list=snp_gene_list,
        num_genes=num_genes,
        embed_dim=embed_dim,
        no_recon=no_recon,
        recon_branch=sa.get("recon_branch", "cls"),
        contrastive_weights=sa.get("contrastive_weights", [1.0] * len(hook_layers)),
        epoch=ckpt.get("epoch", "?"),
        snp_max_gene_len=sa.get("snp_max_gene_len", 128),
        t1_encoder_type=sa.get("t1_encoder", "biomedclip2d"),
        pet_encoder_type=sa.get("pet_encoder", "biomedclip2d"),
        t1_patch_size=tuple(sa.get("t1_patch_size", sa.get("t1_encoder_patch_size", (16, 16, 16)))),
        pet_patch_size=tuple(sa.get("pet_patch_size", (16, 16, 16))),
    )
    return model, info


# ═══════════════════════════════════════════════════════════════════
# Feature Collection (CLS + Patch)
# ═══════════════════════════════════════════════════════════════════

@torch.no_grad()
def collect_all_features(model, loader, device, amp, hook_layers, n_samples, embed_dim):
    """
    Collect CLS projection features + raw CLS features + patch tokens.

    Returns:
        dict with:
        - t1_proj / pet_proj: {L: (N, proj_dim)} — projected features
        - t1_cls / pet_cls: (N, D) — raw CLS from last hook layer
        - t1_patches / pet_patches: (N, n_patches, D) — patch tokens from last layer
        - valid_t1, valid_pet: (N,) bool
        - labels: (N,) int
    """
    all_t1_proj = {L: [] for L in hook_layers}
    all_pet_proj = {L: [] for L in hook_layers}
    all_t1_cls, all_pet_cls = [], []
    all_t1_patches, all_pet_patches = [], []
    all_valid_t1, all_valid_pet = [], []
    all_labels = []
    collected = 0

    model.eval()
    for batch in loader:
        for k, v in batch.items():
            if torch.is_tensor(v):
                batch[k] = v.to(device)

        B = batch["t1"].size(0)

        with autocast(enabled=amp):
            t1_out = model.t1_encoder(batch["t1"], return_layers=model.hook_layers)
            pet_out = model.pet_encoder(batch["pet"], return_layers=model.hook_layers)
            snp_out = model.snp_encoder(
                batch["snp_input_ids"], batch["snp_attention_mask"],
                return_layers=model.hook_layers,
            )

        # Projected features (per layer)
        for i, L in enumerate(hook_layers):
            all_t1_proj[L].append(model.proj["t1"](t1_out.cls_feats[i]).cpu())
            all_pet_proj[L].append(model.proj["pet"](pet_out.cls_feats[i]).cpu())

        # Raw CLS from last hook layer
        idx_last = len(hook_layers) - 1
        all_t1_cls.append(t1_out.cls_feats[idx_last].float().cpu())
        all_pet_cls.append(pet_out.cls_feats[idx_last].float().cpu())

        # Patch tokens from last_hidden (B, 1+N, D) → (B, N, D)
        all_t1_patches.append(t1_out.last_hidden[:, 1:, :].float().cpu())
        all_pet_patches.append(pet_out.last_hidden[:, 1:, :].float().cpu())

        all_valid_t1.append((~batch["missing_t1"]).cpu())
        all_valid_pet.append((~batch["missing_pet"]).cpu())
        all_labels.append(batch["label"].cpu())
        collected += B

        if collected >= n_samples:
            break

    if not all_valid_t1:
        return None

    N = min(collected, n_samples)
    return dict(
        t1_proj={L: torch.cat(all_t1_proj[L], dim=0)[:N] for L in hook_layers},
        pet_proj={L: torch.cat(all_pet_proj[L], dim=0)[:N] for L in hook_layers},
        t1_cls=torch.cat(all_t1_cls, dim=0)[:N],
        pet_cls=torch.cat(all_pet_cls, dim=0)[:N],
        t1_patches=torch.cat(all_t1_patches, dim=0)[:N],
        pet_patches=torch.cat(all_pet_patches, dim=0)[:N],
        valid_t1=torch.cat(all_valid_t1, dim=0)[:N].numpy().astype(bool),
        valid_pet=torch.cat(all_valid_pet, dim=0)[:N].numpy().astype(bool),
        labels=torch.cat(all_labels, dim=0)[:N].numpy(),
    )


# ═══════════════════════════════════════════════════════════════════
# 1. Representation Quality Metrics
# ═══════════════════════════════════════════════════════════════════

def compute_representation_quality(
    t1_proj: Dict[int, torch.Tensor],
    pet_proj: Dict[int, torch.Tensor],
    valid_t1: np.ndarray,
    valid_pet: np.ndarray,
    labels: np.ndarray,
    hook_layers: List[int],
) -> List[dict]:
    """
    Per-layer representation quality:
      - Silhouette score (cosine)
      - Intra-class cosine similarity
      - Inter-class cosine similarity
    """
    results = []

    for L in hook_layers:
        idx_t1 = np.where(valid_t1)[0]
        idx_pet = np.where(valid_pet)[0]

        feats_list = []
        labels_list = []
        for i in idx_t1:
            feats_list.append(t1_proj[L][i].numpy())
            labels_list.append(labels[i])
        for i in idx_pet:
            feats_list.append(pet_proj[L][i].numpy())
            labels_list.append(labels[i])

        if len(feats_list) < 10 or len(np.unique(labels_list)) < 2:
            results.append({
                "layer": L,
                "silhouette": float("nan"),
                "intra_class_sim": float("nan"),
                "inter_class_sim": float("nan"),
                "n_samples": len(feats_list),
            })
            continue

        feats_np = np.stack(feats_list, axis=0).astype(np.float64)
        labels_np = np.array(labels_list)
        feats_norm = sk_normalize(feats_np, norm="l2")

        # Silhouette
        sil = sklearn_silhouette(feats_norm, labels_np, metric="cosine")

        # Intra / inter class sim
        sim = feats_norm @ feats_norm.T
        same_class = labels_np[:, None] == labels_np[None, :]
        diff_class = ~same_class
        np.fill_diagonal(same_class, False)

        intra_sim = sim[same_class].mean() if same_class.any() else float("nan")
        inter_sim = sim[diff_class].mean() if diff_class.any() else float("nan")

        results.append({
            "layer": L,
            "silhouette": float(sil),
            "intra_class_sim": float(intra_sim),
            "inter_class_sim": float(inter_sim),
            "n_samples": len(feats_np),
        })

    return results


# ═══════════════════════════════════════════════════════════════════
# 2. Local Consistency Metrics
# ═══════════════════════════════════════════════════════════════════

def _infer_grid_shape(n_patches: int, encoder_type: str, img_size: tuple, patch_size: tuple) -> Tuple[int, int]:
    """Infer 2D grid shape from encoder type and patch count."""
    if encoder_type in ("biomedclip2d", "dinov2_2d"):
        gs = int(round(n_patches ** 0.5))
        if gs * gs == n_patches:
            return (gs, gs)
        for h in range(1, n_patches + 1):
            if n_patches % h == 0:
                w = n_patches // h
                if abs(h - w) <= 2:
                    return (h, w)
        return (1, n_patches)
    else:
        gd = img_size[0] // patch_size[0]
        gh = img_size[1] // patch_size[1]
        gw = img_size[2] // patch_size[2]
        if gd * gh * gw == n_patches:
            return (gd * gh, gw)
        gs = int(round(n_patches ** 0.5))
        return (gs, max(1, n_patches // gs))


def build_adjacency_mask(H: int, W: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build a 4-neighbor adjacency mask over an HxW grid.

    Returns:
        adj_mask:    (N, N) bool — up/down/left/right adjacent pairs
        nonadj_mask: (N, N) bool — everything except self/adjacent
        self_mask:   (N, N) bool — diagonal
    """
    N = H * W
    adj = np.zeros((N, N), dtype=bool)
    for r in range(H):
        for c in range(W):
            i = r * W + c
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W:
                    adj[i, nr * W + nc] = True
    self_mask = np.eye(N, dtype=bool)
    nonadj = ~adj & ~self_mask
    return adj, nonadj, self_mask


def compute_local_consistency_metrics(
    patches: torch.Tensor,
    valid_mask: np.ndarray,
    grid_shape: Tuple[int, int],
) -> Tuple[dict, np.ndarray]:
    """
    Patch-level local consistency analysis.

    Per sample:
      1. L2 normalize → Z (N, D)
      2. S = Z @ Z.T → (N, N)
      3. accumulate → avg_S

    Mask-based metrics:
      - adjacent_sim     = avg_S[adj_mask].mean()
      - non_adjacent_sim = avg_S[nonadj_mask].mean()
      - locality_gap     = adjacent_sim - non_adjacent_sim
      - all_pair_sim     = avg_S[~self_mask].mean()
      - patch_variance   = feature variance across spatial dim
    """
    idx = np.where(valid_mask)[0]
    n_valid = len(idx)
    N = patches.size(1)

    if n_valid < 1:
        nan_m = dict(adjacent_sim=float("nan"), non_adjacent_sim=float("nan"),
                     locality_gap=float("nan"), all_pair_sim=float("nan"),
                     patch_variance=float("nan"), n_valid_samples=0)
        return nan_m, np.zeros((N, N))

    H, W = grid_shape
    adj_mask, nonadj_mask, self_mask = build_adjacency_mask(H, W)

    p = patches[idx].float()                 # (M, N, D)
    p_norm = F.normalize(p, dim=-1)          # L2 normalize
    sim_all = torch.bmm(p_norm, p_norm.transpose(1, 2))  # (M, N, N)
    avg_sim = sim_all.mean(dim=0).numpy()    # (N, N)

    adj_sim = float(avg_sim[adj_mask].mean())
    nonadj_sim = float(avg_sim[nonadj_mask].mean())
    all_pair_sim = float(avg_sim[~self_mask].mean())
    locality_gap = adj_sim - nonadj_sim

    # patch_variance: per-sample spatial variance, averaged
    patch_var = float(p.var(dim=1).mean().item())

    metrics = dict(
        adjacent_sim=adj_sim,
        non_adjacent_sim=nonadj_sim,
        locality_gap=locality_gap,
        all_pair_sim=all_pair_sim,
        patch_variance=patch_var,
        n_valid_samples=n_valid,
    )
    return metrics, avg_sim


def plot_similarity_heatmap(
    avg_sim: np.ndarray,
    grid_shape: Tuple[int, int],
    modality: str,
    metrics: dict,
    out_path: str,
    dpi: int = 150,
):
    """Average cosine similarity matrix + per-patch locality gap heatmap."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    H, W = grid_shape
    N = H * W
    adj_mask, nonadj_mask, _ = build_adjacency_mask(H, W)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # ── Left: full similarity heatmap (N x N) ──
    ax = axes[0]
    im = ax.imshow(avg_sim, cmap="RdBu_r", vmin=-0.2, vmax=1.0, aspect="equal")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(
        f"{modality} Patch Cosine Similarity  (N={metrics['n_valid_samples']} subjects avg)\n"
        f"adj={metrics['adjacent_sim']:.4f}  non-adj={metrics['non_adjacent_sim']:.4f}  "
        f"gap={metrics['locality_gap']:.4f}",
        fontsize=9,
    )
    ax.set_xlabel("patch index")
    ax.set_ylabel("patch index")

    # ── Right: per-patch locality gap on spatial grid (H x W) ──
    ax2 = axes[1]
    adj_per = np.zeros(N)
    nonadj_per = np.zeros(N)
    for i in range(N):
        if adj_mask[i].any():
            adj_per[i] = avg_sim[i, adj_mask[i]].mean()
        if nonadj_mask[i].any():
            nonadj_per[i] = avg_sim[i, nonadj_mask[i]].mean()
    gap_map = (adj_per - nonadj_per).reshape(H, W)

    im2 = ax2.imshow(gap_map, cmap="YlOrRd", aspect="equal")
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    ax2.set_title(
        f"{modality} Per-Patch Locality Gap  (adj - non_adj)\n"
        f"mean gap={metrics['locality_gap']:.4f}  patch_var={metrics['patch_variance']:.6f}",
        fontsize=9,
    )
    ax2.set_xlabel("column")
    ax2.set_ylabel("row")
    ax2.set_xticks(np.arange(-0.5, W, 1), minor=True)
    ax2.set_yticks(np.arange(-0.5, H, 1), minor=True)
    ax2.grid(which="minor", color="white", linewidth=0.5, alpha=0.5)
    ax2.tick_params(which="minor", size=0)

    plt.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  Heatmap saved -> {out_path}")


def compute_reconstruction_consistency(
    model, features: dict, device,
    mask_ratio: float = 0.5, n_trials: int = 5,
) -> float:
    """MAE only: CLS masking → reconstruction R². Non-MAE models return NaN."""
    if model.latent_mae is None:
        return float("nan")

    model.eval()
    valid = features["valid_t1"] & features["valid_pet"]
    idx = np.where(valid)[0]
    if len(idx) < 4:
        return float("nan")

    t1_cls = features["t1_cls"][idx].to(device)
    pet_cls = features["pet_cls"][idx].to(device)
    Ns, D = t1_cls.shape
    snp_cls = torch.zeros(Ns, D, device=device)
    cls_tokens = torch.stack([t1_cls, pet_cls, snp_cls], dim=1)

    all_r2 = []
    with torch.no_grad():
        for _ in range(n_trials):
            mask = torch.rand(Ns, 3, D, device=device) < mask_ratio
            pred = model.latent_mae(tokens=cls_tokens, mask=mask)
            mp, mt = pred[mask], cls_tokens[mask]
            if mt.numel() < 10:
                continue
            mse = ((mp - mt) ** 2).mean().item()
            var = mt.var().item()
            if var > 1e-10:
                all_r2.append(1.0 - mse / var)
    return float(np.mean(all_r2)) if all_r2 else float("nan")


def compute_local_consistency(
    model, features: dict, info: dict, device,
    out_dir: str, mask_ratio: float = 0.5, n_trials: int = 5, dpi: int = 150,
) -> List[dict]:
    """Local consistency: adjacency-based patch similarity + heatmaps."""
    results = []

    for mod_name, patches_key, valid_key, enc_key, is_key, ps_key in [
        ("T1", "t1_patches", "valid_t1", "t1_encoder_type", "t1_img_size", "t1_patch_size"),
        ("PET", "pet_patches", "valid_pet", "pet_encoder_type", "pet_img_size", "pet_patch_size"),
    ]:
        patches = features[patches_key]
        valid = features[valid_key]
        grid_shape = _infer_grid_shape(
            patches.size(1),
            info.get(enc_key, "biomedclip2d"),
            info.get(is_key, (128, 128, 128)),
            info.get(ps_key, (16, 16, 16)),
        )

        metrics, avg_sim = compute_local_consistency_metrics(patches, valid, grid_shape)

        heatmap_path = os.path.join(out_dir, f"sim_heatmap_{mod_name}_ep{info['epoch']}.png")
        plot_similarity_heatmap(avg_sim, grid_shape, mod_name, metrics, heatmap_path, dpi)

        results.append({
            "modality": mod_name,
            "n_patches": patches.size(1),
            "grid": f"{grid_shape[0]}x{grid_shape[1]}",
            "adjacent_sim": metrics["adjacent_sim"],
            "non_adjacent_sim": metrics["non_adjacent_sim"],
            "locality_gap": metrics["locality_gap"],
            "all_pair_sim": metrics["all_pair_sim"],
            "patch_variance": metrics["patch_variance"],
            "n_valid_samples": metrics["n_valid_samples"],
        })

    recon_r2 = compute_reconstruction_consistency(
        model, features, device, mask_ratio=mask_ratio, n_trials=n_trials)
    for r in results:
        r["reconstruction_r2"] = recon_r2

    return results


# ═══════════════════════════════════════════════════════════════════
# CSV Output
# ═══════════════════════════════════════════════════════════════════

def save_csv(rows: List[dict], path: str):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"Saved -> {path}")


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def main():
    args = parse_args()

    torch.cuda.set_device(args.gpu)
    device = torch.device("cuda", args.gpu)

    # ── Model ──
    print(f"Loading checkpoint: {args.ckpt}")
    model, info = build_model_from_ckpt(args.ckpt, device, override_args=args)
    print(f"  epoch={info['epoch']}, hook_layers={info['hook_layers']}, "
          f"no_recon={info['no_recon']}")

    # ── Data ──
    xform = build_monai_transforms(
        t1_img_size=info["t1_img_size"],
        pet_img_size=info["pet_img_size"],
        apply_t1_transform=False,
        apply_pet_transform=False,
    )
    tokenizer = AutoTokenizer.from_pretrained(info["snp_dnabert_dir"])
    collate_fn = build_collate_fn(
        tokenizer,
        max_gene_len=info["snp_max_gene_len"],
        t1_img_size=info["t1_img_size"],
        pet_img_size=info["pet_img_size"],
        num_genes=info["num_genes"],
    )
    ds = MultiModalCSVDataset(
        csv_path=args.csv,
        snp_pt_path=info["snp_pt_path"],
        snp_gene_list=info["snp_gene_list"],
        transform=xform,
    )
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn,
    )

    # ── Feature Collection ──
    print(f"Collecting features from {len(ds)} samples (max {args.n_samples})...")
    features = collect_all_features(
        model, loader, device, args.amp,
        hook_layers=info["hook_layers"],
        n_samples=args.n_samples,
        embed_dim=info["embed_dim"],
    )
    if features is None:
        print("Feature collection failed")
        return

    n_total = len(features["labels"])
    n_ad = (features["labels"] == 1).sum()
    n_cn = (features["labels"] == 0).sum()
    print(f"  Collected: {n_total} samples (AD={n_ad}, CN={n_cn})")

    # ── Output directory ──
    out_dir = args.out_dir or os.path.join(os.path.dirname(args.ckpt), "eval")
    os.makedirs(out_dir, exist_ok=True)

    eval_layers = args.layers if args.layers else info["hook_layers"]
    eval_layers = [L for L in eval_layers if L in info["hook_layers"]]

    # ══════════════════════════════════════════════════════════════
    # 1. Representation Quality
    # ══════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  1. Representation Quality")
    print("=" * 70)

    rep_quality = compute_representation_quality(
        features["t1_proj"], features["pet_proj"],
        features["valid_t1"], features["valid_pet"],
        features["labels"], eval_layers,
    )

    for r in rep_quality:
        print(f"  Layer {r['layer']:>2d} | "
              f"Silhouette={r['silhouette']:.4f}  "
              f"Intra={r['intra_class_sim']:.4f}  "
              f"Inter={r['inter_class_sim']:.4f}  "
              f"(N={r['n_samples']})")

    rep_path = os.path.join(out_dir, f"representation_quality_ep{info['epoch']}.csv")
    save_csv(rep_quality, rep_path)

    # ══════════════════════════════════════════════════════════════
    # 2. Local Consistency
    # ══════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  2. Local Consistency (adjacency-based)")
    print("=" * 70)

    local_con = compute_local_consistency(
        model, features, info, device,
        out_dir=out_dir,
        mask_ratio=args.recon_mask_ratio,
        n_trials=args.recon_n_trials,
    )

    for r in local_con:
        print(f"  {r['modality']:>3s} | "
              f"adj={r['adjacent_sim']:.4f}  "
              f"non-adj={r['non_adjacent_sim']:.4f}  "
              f"gap={r['locality_gap']:.4f}  "
              f"all_pair={r['all_pair_sim']:.4f}  "
              f"var={r['patch_variance']:.6f}  "
              f"recon_r2={r['reconstruction_r2']:.4f}  "
              f"grid={r['grid']}  (N={r['n_valid_samples']})")

    local_path = os.path.join(out_dir, f"local_consistency_summary_ep{info['epoch']}.csv")
    save_csv(local_con, local_path)

    # ══════════════════════════════════════════════════════════════
    # Summary
    # ══════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  Summary")
    print("=" * 70)
    last_L = eval_layers[-1]
    last_rep = [r for r in rep_quality if r["layer"] == last_L]
    if last_rep:
        r = last_rep[0]
        print(f"  [Layer {last_L}] Representation Quality:")
        print(f"    Silhouette score    : {r['silhouette']:.4f}")
        print(f"    Intra-class sim     : {r['intra_class_sim']:.4f}")
        print(f"    Inter-class sim     : {r['inter_class_sim']:.4f}")
        print(f"    Separability gap    : {r['intra_class_sim'] - r['inter_class_sim']:.4f}")

    if local_con:
        print(f"\n  Local Consistency:")
        for r in local_con:
            print(f"    {r['modality']:>3s} adj_sim={r['adjacent_sim']:.4f}  "
                  f"non_adj={r['non_adjacent_sim']:.4f}  "
                  f"locality_gap={r['locality_gap']:.4f}")
        recon_r2 = local_con[0]["reconstruction_r2"]
        has_mae = "N/A" if np.isnan(recon_r2) else f"{recon_r2:.4f}"
        print(f"    Reconstruction R2   : {has_mae}")

    print("=" * 70)
    print(f"\n  Output files:")
    print(f"    {rep_path}")
    print(f"    {local_path}")
    for r in local_con:
        hm = os.path.join(out_dir, f"sim_heatmap_{r['modality']}_ep{info['epoch']}.png")
        print(f"    {hm}")
    print()


if __name__ == "__main__":
    main()
