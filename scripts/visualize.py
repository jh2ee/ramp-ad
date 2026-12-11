# scripts/visualize.py
# -*- coding: utf-8 -*-
"""
Load a checkpoint, produce t-SNE + UMAP visualizations, and print representation quality metrics.

Visualization:
  - Row 1: t-SNE (per hook layer)
  - Row 2: UMAP   (per hook layer)
  - Color  = class (AD: red, CN: blue)
  - Marker = modality (T1: o, PET: ^)
  - Gray line = same-subject T1-PET pair
  - Per-class confidence ellipse (2-sigma)

Metrics (console + CSV):
  - Silhouette score
  - Intra-class cosine similarity
  - Inter-class cosine similarity

Usage:
  python visualize.py \
    --ckpt checkpoint.pt \
    --csv  test.csv \
    --snp-pt-path 10gene.pt \
    --snp-dnabert-dir checkpoint-230000 \
    --snp-dnabert-config config.json \
    --gpu 0
"""

import argparse
import csv
import os
import sys
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import matplotlib.transforms as transforms
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score as sklearn_silhouette

try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

from transformers import AutoTokenizer

# project root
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
        "t-SNE / UMAP Visualization + Representation Quality Metrics",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--ckpt", type=str, required=True, help="Stage2 checkpoint (.pt)")
    p.add_argument("--csv", type=str, required=True, help="CSV to evaluate (val/test)")
    p.add_argument("--out-dir", type=str, default=None,
                   help="Output directory. Defaults to the ckpt directory")
    p.add_argument("--n-samples", type=int, default=500)
    p.add_argument("--perplexity", type=float, default=30, help="t-SNE perplexity")
    p.add_argument("--max-iter", type=int, default=1000, help="t-SNE max iterations")
    p.add_argument("--umap-n-neighbors", type=int, default=15, help="UMAP n_neighbors")
    p.add_argument("--umap-min-dist", type=float, default=0.1, help="UMAP min_dist")
    p.add_argument("--max-lines", type=int, default=60)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--dpi", type=int, default=150)

    # override / fallback fields (required when ckpt has no args)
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
    p.add_argument("--no-recon", action="store_true", default=False,
                   help="Set when loading a checkpoint without LatentMAE")
    p.add_argument("--biomedclip-model-name", type=str, default=None)

    p.add_argument("--layers", type=int, nargs="+", default=None,
                   help="Subset of hook layers to visualize")
    p.add_argument("--no-umap", action="store_true", help="Skip UMAP")

    return p.parse_args()


# ═══════════════════════════════════════════════════════════════════
# Model rebuild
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

    # embed_dim / proj_dim
    if "proj.t1.fc1.weight" in sd:
        cfg["embed_dim"] = sd["proj.t1.fc1.weight"].shape[0]
    if "proj.t1.fc2.weight" in sd:
        cfg["proj_dim"] = sd["proj.t1.fc2.weight"].shape[0]

    # no_recon: True when no latent_mae key is present
    cfg["no_recon"] = not any("latent_mae" in k for k in sd)

    # snp_contrastive: whether a proj.snp key exists
    cfg["snp_contrastive"] = any(k.startswith("proj.snp") for k in sd)

    # LoRA presence
    # LoRA: LoRALinear uses .base.weight + .A.weight + .B.weight pattern
    # Detect per encoder
    t1_lora = any(".A.weight" in k for k in sd if k.startswith("t1_encoder."))
    pet_lora = any(".A.weight" in k for k in sd if k.startswith("pet_encoder."))
    snp_lora = any(".A.weight" in k for k in sd if k.startswith("snp_encoder."))
    cfg["has_lora"] = t1_lora or pet_lora
    # Encoders without LoRA should be frozen (skip LoRA insertion)
    freeze = []
    if not t1_lora:
        freeze.append("t1")
    if not pet_lora:
        freeze.append("pet")
    if not snp_lora:
        freeze.append("snp")
    cfg["freeze_encoder"] = freeze

    # encoder type: BioMedCLIP2D uses split q/k/v (attn.q.weight), ViT3D uses qkv.weight
    has_split_qkv = any("t1_encoder.vit.blocks.0.attn.q.weight" in k for k in sd)
    has_fused_qkv = any("t1_encoder.vit.blocks.0.attn.qkv.weight" in k for k in sd)
    if has_split_qkv:
        cfg["t1_encoder"] = "biomedclip2d"
    elif has_fused_qkv:
        cfg["t1_encoder"] = "distanceloss3d"
    # PET
    has_pet_split = any("pet_encoder.vit.blocks.0.attn.q.weight" in k for k in sd)
    if has_pet_split:
        cfg["pet_encoder"] = "biomedclip2d"

    return cfg


def build_model_from_ckpt(ckpt_path, device, override_args=None):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    sa = ckpt.get("args", None)

    # if args missing, infer from state_dict + CLI override
    if sa is None:
        print("[ckpt] 'args' not found — inferring config from state_dict + CLI args")
        inferred = _infer_config_from_state_dict(ckpt["model"])
        sa = {}

        # fill from CLI or inferred values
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

        # LoRA
        if inferred.get("has_lora", False):
            sa["lora_r"] = getattr(oa, "lora_r", None) or 32
            sa["lora_alpha"] = getattr(oa, "lora_alpha", None) or 64
            sa["lora_dropout"] = getattr(oa, "lora_dropout", None) or 0.0
            lora_target = getattr(oa, "lora_target", None) or "hook"
            sa["lora_target"] = lora_target
        else:
            sa["lora_r"] = 0  # 0 skips LoRA insertion

        # SNP paths: must be provided via CLI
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

        # validate required paths
        required_paths = ["snp_pt_path", "snp_dnabert_dir", "snp_dnabert_config"]
        for k in required_paths:
            if sa.get(k) is None:
                raise ValueError(f"ckpt has no args, so the --{k.replace('_', '-')} CLI argument is required.")
    else:
        # existing logic: CLI override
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

    # --- Encoders ---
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

    # --- LoRA ---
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

    # --- LatentMAE ---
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
    if missing:
        print(f"  missing (first 5): {missing[:5]}")
    if unexpected:
        print(f"  unexpected (first 5): {unexpected[:5]}")

    model = model.to(device)
    model.eval()

    info = dict(
        hook_layers=hook_layers,
        snp_contrastive=sa.get("snp_contrastive", False),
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
    )
    return model, info


# ═══════════════════════════════════════════════════════════════════
# Feature extraction
# ═══════════════════════════════════════════════════════════════════

@torch.no_grad()
def collect_features(model, loader, device, amp, hook_layers, n_samples, embed_dim):
    all_t1 = {L: [] for L in hook_layers}
    all_pet = {L: [] for L in hook_layers}
    all_valid_t1, all_valid_pet = [], []
    all_labels = []
    all_ptids = []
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

        for i, L in enumerate(hook_layers):
            all_t1[L].append(model.proj["t1"](t1_out.cls_feats[i]).cpu())
            all_pet[L].append(model.proj["pet"](pet_out.cls_feats[i]).cpu())

        all_valid_t1.append((~batch["missing_t1"]).cpu())
        all_valid_pet.append((~batch["missing_pet"]).cpu())
        all_labels.append(batch["label"].cpu())
        all_ptids.extend(batch.get("ptid", [""] * B))
        collected += B

        if collected >= n_samples:
            break

    if not all_valid_t1:
        return None

    return dict(
        t1_feats={L: torch.cat(all_t1[L], dim=0)[:n_samples] for L in hook_layers},
        pet_feats={L: torch.cat(all_pet[L], dim=0)[:n_samples] for L in hook_layers},
        valid_t1=torch.cat(all_valid_t1, dim=0)[:n_samples].numpy().astype(bool),
        valid_pet=torch.cat(all_valid_pet, dim=0)[:n_samples].numpy().astype(bool),
        labels=torch.cat(all_labels, dim=0)[:n_samples].numpy(),
        ptids=all_ptids[:n_samples],
    )


# ═══════════════════════════════════════════════════════════════════
# Representation Quality Metrics
# ═══════════════════════════════════════════════════════════════════

def compute_representation_metrics(feats_np: np.ndarray, labels: np.ndarray):
    """
    Compute representation quality metrics on pooled features.

    Args:
        feats_np: (N, D) — all valid features (T1+PET pooled)
        labels: (N,) — class labels

    Returns:
        dict with silhouette, intra_class_sim, inter_class_sim
    """
    from sklearn.preprocessing import normalize as sk_normalize

    if len(np.unique(labels)) < 2 or len(feats_np) < 10:
        return {"silhouette": float("nan"), "intra_class_sim": float("nan"),
                "inter_class_sim": float("nan")}

    feats_norm = sk_normalize(feats_np.astype(np.float64), norm="l2")

    # Silhouette score (cosine distance = 1 - cosine_sim)
    sil = sklearn_silhouette(feats_norm, labels, metric="cosine")

    # Intra / inter class cosine similarity
    sim_matrix = feats_norm @ feats_norm.T  # (N, N)
    N = len(labels)
    same_class = labels[:, None] == labels[None, :]
    diff_class = ~same_class

    # Exclude diagonal for intra-class
    np.fill_diagonal(same_class, False)
    intra_sim = sim_matrix[same_class].mean() if same_class.any() else float("nan")
    inter_sim = sim_matrix[diff_class].mean() if diff_class.any() else float("nan")

    return {
        "silhouette": float(sil),
        "intra_class_sim": float(intra_sim),
        "inter_class_sim": float(inter_sim),
    }


# ═══════════════════════════════════════════════════════════════════
# Visualization Utilities
# ═══════════════════════════════════════════════════════════════════

COLOR_AD = "#E84C4C"
COLOR_CN = "#4C9BE8"
MARKER_T1 = "o"
MARKER_PET = "^"


def draw_confidence_ellipse(ax, x, y, color, n_std=2.0, alpha=0.12, linestyle="--"):
    """Draw a 2-sigma confidence ellipse for a 2D point cloud."""
    if len(x) < 3:
        return
    cov = np.cov(x, y)
    if np.any(~np.isfinite(cov)):
        return
    pearson = cov[0, 1] / (np.sqrt(cov[0, 0] * cov[1, 1]) + 1e-12)
    ell_radius_x = np.sqrt(1 + pearson)
    ell_radius_y = np.sqrt(1 - pearson)
    ellipse = Ellipse(
        (0, 0), width=ell_radius_x * 2, height=ell_radius_y * 2,
        facecolor=color, alpha=alpha, edgecolor=color, linewidth=1.2,
        linestyle=linestyle, zorder=0,
    )
    scale_x = np.sqrt(cov[0, 0]) * n_std
    scale_y = np.sqrt(cov[1, 1]) * n_std
    mean_x, mean_y = np.mean(x), np.mean(y)
    transf = transforms.Affine2D() \
        .rotate_deg(45) \
        .scale(scale_x, scale_y) \
        .translate(mean_x, mean_y)
    ellipse.set_transform(transf + ax.transData)
    ax.add_patch(ellipse)


def _prepare_vectors(data, layer, valid_t1, valid_pet, labels, ptids):
    """Build combined vectors, tags, labels for a given layer."""
    idx_t1 = np.where(valid_t1)[0]
    idx_pet = np.where(valid_pet)[0]
    if len(idx_t1) < 5 or len(idx_pet) < 5:
        return None

    t1_f = data["t1_feats"][layer]
    pet_f = data["pet_feats"][layer]

    vecs, tags, sample_labels, sample_ptids = [], [], [], []
    for i in idx_t1:
        vecs.append(t1_f[i].numpy())
        tags.append(0)
        sample_labels.append(labels[i])
        sample_ptids.append(ptids[i])
    t1_count = len(idx_t1)
    for i in idx_pet:
        vecs.append(pet_f[i].numpy())
        tags.append(1)
        sample_labels.append(labels[i])
        sample_ptids.append(ptids[i])

    vecs_arr = np.stack(vecs, axis=0).astype(np.float64)
    if np.any(~np.isfinite(vecs_arr)):
        vecs_arr = np.nan_to_num(vecs_arr, nan=0.0, posinf=1.0, neginf=-1.0)
    vecs_arr += np.random.default_rng(42).normal(0, 1e-4, vecs_arr.shape)

    return dict(
        vecs=vecs_arr,
        tags=np.array(tags),
        labels=np.array(sample_labels),
        ptids=sample_ptids,
        t1_count=t1_count,
    )


def plot_embedding_on_ax(
    ax, emb, tags_arr, labels_arr, ptids, t1_count,
    max_lines, title, draw_clusters=True,
):
    """Draw scatter + subject lines + cluster ellipses on a single axis."""
    # Subject-pair connecting lines
    ptid_to_t1_emb = {ptids[i]: emb[i] for i in range(t1_count)}
    line_pairs = []
    for j in range(t1_count, len(ptids)):
        pid = ptids[j]
        if pid and pid in ptid_to_t1_emb:
            line_pairs.append((ptid_to_t1_emb[pid], emb[j]))

    for t1_pt, pet_pt in line_pairs[:max_lines]:
        ax.plot(
            [t1_pt[0], pet_pt[0]], [t1_pt[1], pet_pt[1]],
            color="gray", alpha=0.25, linewidth=0.7, zorder=1,
        )

    # Cluster ellipses
    if draw_clusters:
        for cls_val, color in [(0, COLOR_CN), (1, COLOR_AD)]:
            sel = labels_arr == cls_val
            if sel.sum() >= 3:
                draw_confidence_ellipse(ax, emb[sel, 0], emb[sel, 1], color)

    # Scatter: class x modality
    combos = [
        (0, 0, COLOR_CN, MARKER_T1,  "CN-T1"),
        (0, 1, COLOR_CN, MARKER_PET, "CN-PET"),
        (1, 0, COLOR_AD, MARKER_T1,  "AD-T1"),
        (1, 1, COLOR_AD, MARKER_PET, "AD-PET"),
    ]
    for cls_val, mod_val, color, marker, label_str in combos:
        sel = (labels_arr == cls_val) & (tags_arr == mod_val)
        n = sel.sum()
        if n == 0:
            continue
        ax.scatter(
            emb[sel, 0], emb[sel, 1],
            c=color, marker=marker, s=25, alpha=0.75,
            label=f"{label_str} (n={n})",
            edgecolors="white", linewidths=0.3, zorder=2,
        )

    n_lines = min(len(line_pairs), max_lines)
    ax.set_title(title + f"\n{n_lines} matched pairs", fontsize=9)
    ax.legend(fontsize=6, loc="best", markerscale=1.0)
    ax.set_xlabel("dim-0", fontsize=8)
    ax.set_ylabel("dim-1", fontsize=8)


# ═══════════════════════════════════════════════════════════════════
# Main Plotting
# ═══════════════════════════════════════════════════════════════════

def plot_all(
    data: dict,
    layers: list,
    contrastive_weights: list,
    all_hook_layers: list,
    epoch,
    out_dir: str,
    perplexity: float = 30,
    max_iter: int = 1000,
    umap_n_neighbors: int = 15,
    umap_min_dist: float = 0.1,
    max_lines: int = 60,
    dpi: int = 150,
    do_umap: bool = True,
    metrics_per_layer: Optional[dict] = None,
):
    valid_t1 = data["valid_t1"]
    valid_pet = data["valid_pet"]
    labels = data["labels"]
    ptids = data["ptids"]

    n_layers = len(layers)
    n_rows = 2 if (do_umap and HAS_UMAP) else 1
    fig, axes = plt.subplots(n_rows, n_layers, figsize=(7 * n_layers, 6 * n_rows))
    if n_layers == 1 and n_rows == 1:
        axes = np.array([[axes]])
    elif n_layers == 1:
        axes = axes.reshape(n_rows, 1)
    elif n_rows == 1:
        axes = axes.reshape(1, n_layers)

    for col_idx, L in enumerate(layers):
        prep = _prepare_vectors(data, L, valid_t1, valid_pet, labels, ptids)
        if prep is None or len(prep["vecs"]) < 10:
            axes[0, col_idx].set_title(f"L{L}: insufficient samples")
            if n_rows > 1:
                axes[1, col_idx].set_title(f"L{L}: insufficient samples")
            continue

        vecs_arr = prep["vecs"]
        tags_arr = prep["tags"]
        labels_arr = prep["labels"]
        sample_ptids = prep["ptids"]
        t1_count = prep["t1_count"]

        w_idx = all_hook_layers.index(L) if L in all_hook_layers else 0
        w = contrastive_weights[w_idx] if w_idx < len(contrastive_weights) else 0

        # Metrics subtitle
        met_str = ""
        if metrics_per_layer and L in metrics_per_layer:
            m = metrics_per_layer[L]
            met_str = (f"  sil={m['silhouette']:.3f}  "
                       f"intra={m['intra_class_sim']:.3f}  "
                       f"inter={m['inter_class_sim']:.3f}")

        # ── t-SNE ──
        perp_actual = min(perplexity, len(vecs_arr) - 1)
        try:
            tsne_emb = TSNE(
                n_components=2, perplexity=perp_actual,
                random_state=42, max_iter=max_iter,
            ).fit_transform(vecs_arr)
        except Exception as e:
            axes[0, col_idx].set_title(f"L{L}: t-SNE failed ({e})")
            tsne_emb = None

        if tsne_emb is not None and np.all(np.isfinite(tsne_emb)):
            title = f"t-SNE  Layer {L} (w={w}){met_str}"
            plot_embedding_on_ax(
                axes[0, col_idx], tsne_emb, tags_arr, labels_arr,
                sample_ptids, t1_count, max_lines, title,
            )
        else:
            axes[0, col_idx].set_title(f"L{L}: t-SNE NaN / collapsed")

        # ── UMAP ──
        if n_rows > 1:
            try:
                umap_emb = umap.UMAP(
                    n_components=2, n_neighbors=umap_n_neighbors,
                    min_dist=umap_min_dist, random_state=42, metric="cosine",
                ).fit_transform(vecs_arr)
            except Exception as e:
                axes[1, col_idx].set_title(f"L{L}: UMAP failed ({e})")
                umap_emb = None

            if umap_emb is not None and np.all(np.isfinite(umap_emb)):
                title = f"UMAP  Layer {L} (w={w}){met_str}"
                plot_embedding_on_ax(
                    axes[1, col_idx], umap_emb, tags_arr, labels_arr,
                    sample_ptids, t1_count, max_lines, title,
                )
            else:
                axes[1, col_idx].set_title(f"L{L}: UMAP NaN / collapsed")

    row_labels = ["t-SNE"]
    if n_rows > 1:
        row_labels.append("UMAP")

    fig.suptitle(
        f"Embedding Visualization  epoch={epoch}\n"
        f"Color: AD=red, CN=blue  |  Marker: T1=o, PET=^  |  "
        f"Gray line: same subject  |  Ellipse: 2-sigma cluster",
        fontsize=10, y=1.02,
    )
    plt.tight_layout()

    csv_name = os.path.basename(out_dir).split("_")[0] if out_dir else "vis"
    out_path = os.path.join(out_dir, f"embedding_ep{epoch}.png")
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Visualization saved -> {out_path}")

    return out_path


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def main():
    args = parse_args()

    torch.cuda.set_device(args.gpu)
    device = torch.device("cuda", args.gpu)

    # ── Load model ──
    print(f"Loading checkpoint: {args.ckpt}")
    model, info = build_model_from_ckpt(args.ckpt, device, override_args=args)
    print(f"  epoch={info['epoch']}, hook_layers={info['hook_layers']}")

    # ── Data loader ──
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

    # ── Collect features ──
    print(f"Collecting features from {len(ds)} samples (max {args.n_samples})...")
    data = collect_features(
        model, loader, device, args.amp,
        hook_layers=info["hook_layers"],
        n_samples=args.n_samples,
        embed_dim=info["embed_dim"],
    )
    if data is None:
        print("Feature collection failed")
        return

    n_ad = (data["labels"] == 1).sum()
    n_cn = (data["labels"] == 0).sum()
    print(f"  Collected: {len(data['labels'])} samples (AD={n_ad}, CN={n_cn}), "
          f"valid_t1={data['valid_t1'].sum()}, valid_pet={data['valid_pet'].sum()}")

    # ── Layer selection ──
    vis_layers = args.layers if args.layers else info["hook_layers"]
    vis_layers = [L for L in vis_layers if L in info["hook_layers"]]
    if not vis_layers:
        print("No valid layers to visualize.")
        return

    # ── Output directory ──
    if args.out_dir:
        out_dir = args.out_dir
    else:
        out_dir = os.path.join(os.path.dirname(args.ckpt), "vis")
    os.makedirs(out_dir, exist_ok=True)

    # ── Representation Quality Metrics (per layer) ──
    print("\n" + "=" * 70)
    print("  Representation Quality Metrics")
    print("=" * 70)

    valid_t1 = data["valid_t1"]
    valid_pet = data["valid_pet"]
    labels = data["labels"]

    metrics_per_layer = {}
    all_metrics_rows = []

    for L in vis_layers:
        # Pool T1 + PET features for this layer
        idx_t1 = np.where(valid_t1)[0]
        idx_pet = np.where(valid_pet)[0]

        feats_list = []
        labels_list = []
        for i in idx_t1:
            feats_list.append(data["t1_feats"][L][i].numpy())
            labels_list.append(labels[i])
        for i in idx_pet:
            feats_list.append(data["pet_feats"][L][i].numpy())
            labels_list.append(labels[i])

        if len(feats_list) < 10:
            continue

        feats_np = np.stack(feats_list, axis=0)
        labels_np = np.array(labels_list)

        m = compute_representation_metrics(feats_np, labels_np)
        metrics_per_layer[L] = m

        print(f"  Layer {L:>2d} | "
              f"Silhouette={m['silhouette']:.4f}  "
              f"Intra-class sim={m['intra_class_sim']:.4f}  "
              f"Inter-class sim={m['inter_class_sim']:.4f}  "
              f"(N={len(feats_np)})")

        all_metrics_rows.append({
            "layer": L,
            "silhouette": m["silhouette"],
            "intra_class_sim": m["intra_class_sim"],
            "inter_class_sim": m["inter_class_sim"],
            "n_samples": len(feats_np),
        })

    print("=" * 70)

    # Save metrics CSV
    if all_metrics_rows:
        csv_path = os.path.join(out_dir, f"representation_quality_ep{info['epoch']}.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=all_metrics_rows[0].keys())
            writer.writeheader()
            writer.writerows(all_metrics_rows)
        print(f"Metrics saved -> {csv_path}")

    # ── Visualization ──
    do_umap = not args.no_umap
    if do_umap and not HAS_UMAP:
        print("Warning: umap-learn not installed. Install with: pip install umap-learn")
        print("         UMAP will be skipped.")
        do_umap = False

    plot_all(
        data=data,
        layers=vis_layers,
        contrastive_weights=info["contrastive_weights"],
        all_hook_layers=info["hook_layers"],
        epoch=info["epoch"],
        out_dir=out_dir,
        perplexity=args.perplexity,
        max_iter=args.max_iter,
        umap_n_neighbors=args.umap_n_neighbors,
        umap_min_dist=args.umap_min_dist,
        max_lines=args.max_lines,
        dpi=args.dpi,
        do_umap=do_umap,
        metrics_per_layer=metrics_per_layer,
    )


if __name__ == "__main__":
    main()
