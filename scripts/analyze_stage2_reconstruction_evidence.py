#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage2 checkpoint 기반 reconstruction evidence analysis.

목표:
1. Regularization evidence
   - class separability (silhouette / intra / inter)
   - effective rank / participation ratio
   - masked-token reconstruction stability (CLS level)

2. Spatial-detail evidence
   - patch locality gap / patch variance
   - masked-token reconstruction stability (patch level)

출력:
  <out-dir>/regularization_summary_ep{epoch}.csv
  <out-dir>/local_consistency_summary_ep{epoch}.csv
  <out-dir>/mask_stability_ep{epoch}.csv
  <out-dir>/reconstruction_evidence_ep{epoch}.md
  <out-dir>/sim_heatmap_T1_ep{epoch}.png
  <out-dir>/sim_heatmap_PET_ep{epoch}.png
"""

import argparse
import math
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast
from transformers import AutoTokenizer

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

from scripts.evaluate_representation import (  # noqa: E402
    compute_local_consistency,
    compute_representation_quality,
    save_csv,
)
from adclip.data.csv_dataset import MultiModalCSVDataset  # noqa: E402
from adclip.data.transforms import build_monai_transforms  # noqa: E402
from adclip.data.collate import build_collate_fn  # noqa: E402
from adclip.models.encoders import (  # noqa: E402
    ImageEncoderViT3D,
    ImageEncoderDistanceLoss3D,
    ImageEncoderBioMedCLIP2D,
    ImageEncoderDINOv2_2D,
    TextEncoderDNABERTLSTM,
)
from adclip.models.latent_mae import LatentMAE  # noqa: E402
from adclip.models.cross_modal_mae import CrossModalPatchMAE  # noqa: E402
from adclip.models.raw_pixel_mae import RawPixelMAE  # noqa: E402
from adclip.models.multimodal import MultiModalStage2Model  # noqa: E402
from adclip.utils.lora import (  # noqa: E402
    replace_linear_with_lora,
    apply_lora_to_bert_layers,
    freeze_all_params,
)


def parse_args():
    p = argparse.ArgumentParser(
        "Stage2 reconstruction evidence analysis",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--ckpt", type=str, required=True, help="Stage2 training checkpoint (.pt)")
    p.add_argument("--csv", type=str, required=True, help="evaluation CSV")
    p.add_argument("--out-dir", type=str, default=None,
                   help="결과 저장 디렉토리. 미지정 시 ckpt 디렉토리/recon_evidence")
    p.add_argument("--n-samples", type=int, default=500,
                   help="representation/locality metric에 사용할 최대 샘플 수")
    p.add_argument("--stability-samples", type=int, default=128,
                   help="mask stability metric에 사용할 최대 full-modal 샘플 수")
    p.add_argument("--mask-ratios", type=float, nargs="+", default=[0.25, 0.5, 0.75],
                   help="masked reconstruction stability 평가 비율")
    p.add_argument("--mask-trials", type=int, default=5,
                   help="각 mask ratio별 반복 수")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument("--layers", type=int, nargs="+", default=None)

    # fallback / override for old checkpoints
    p.add_argument("--snp-pt-path", type=str, default=None)
    p.add_argument("--snp-dnabert-dir", type=str, default=None)
    p.add_argument("--snp-dnabert-config", type=str, default=None)
    p.add_argument("--snp-from-tf", action="store_true", default=None)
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
    p.add_argument("--biomedclip-model-name", type=str, default=None)
    return p.parse_args()


def _resolve_gene_list(snp_gene_list_arg, snp_pt_path):
    if snp_gene_list_arg:
        return [g.strip() for g in str(snp_gene_list_arg).split(",") if g.strip()]
    if not snp_pt_path:
        return []
    obj = torch.load(snp_pt_path, map_location="cpu")
    gene_order = obj.get("gene_order", [])
    if not gene_order:
        return []
    return [str(g) for g in gene_order]


def _infer_config_from_state_dict(sd: dict) -> dict:
    cfg = {}
    if "proj.t1.fc1.weight" in sd:
        cfg["embed_dim"] = sd["proj.t1.fc1.weight"].shape[0]
    if "proj.t1.fc2.weight" in sd:
        cfg["proj_dim"] = sd["proj.t1.fc2.weight"].shape[0]
    has_latent = any("latent_mae" in k for k in sd)
    has_cross = any("cross_modal_mae" in k for k in sd)
    has_raw = any("raw_pixel_mae" in k for k in sd)
    has_patch_feature = any("patch_feature_mae" in k for k in sd)
    cfg["no_recon"] = not any((has_latent, has_cross, has_raw, has_patch_feature))
    cfg["snp_contrastive"] = any(k.startswith("proj.snp") for k in sd)
    cfg["mae_type"] = "crossmodal" if has_cross else "latent"
    if has_patch_feature:
        cfg["recon_module"] = "patch_feature"
    elif has_raw:
        cfg["recon_module"] = "raw"
    elif has_cross:
        cfg["recon_module"] = "crossmodal"
    elif has_latent:
        cfg["recon_module"] = "latent"
    else:
        cfg["recon_module"] = "none"
    t1_lora = any(".A.weight" in k for k in sd if k.startswith("t1_encoder."))
    pet_lora = any(".A.weight" in k for k in sd if k.startswith("pet_encoder."))
    snp_lora = any(".A.weight" in k for k in sd if k.startswith("snp_encoder."))
    freeze = []
    if not t1_lora:
        freeze.append("t1")
    if not pet_lora:
        freeze.append("pet")
    if not snp_lora:
        freeze.append("snp")
    cfg["freeze_encoder"] = freeze
    return cfg


def _get_2d_patch_size(enc):
    if hasattr(enc, "vit") and hasattr(enc.vit, "patch_embed"):
        ps = enc.vit.patch_embed.patch_size
        return ps[0] if isinstance(ps, (tuple, list)) else int(ps)
    if hasattr(enc, "patch_size_2d"):
        return int(enc.patch_size_2d)
    raise ValueError(f"Cannot determine 2D patch size from {type(enc).__name__}")


def build_model_from_stage2_ckpt(ckpt_path: str, device, override_args=None):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    sd = ckpt["model"]
    if any(k.startswith("patch_feature_mae.") for k in sd):
        raise NotImplementedError(
            "patch_feature_mae checkpoint는 아직 analyze_stage2_reconstruction_evidence.py에서 지원하지 않습니다. "
            "현재 스크립트는 latent_mae / cross_modal_mae / raw_pixel_mae 계열을 우선 대상으로 합니다."
        )
    sa = ckpt.get("args", None)

    if sa is None:
        inferred = _infer_config_from_state_dict(sd)
        oa = override_args
        sa = {
            "embed_dim": getattr(oa, "embed_dim", None) or inferred.get("embed_dim", 768),
            "proj_dim": getattr(oa, "proj_dim", None) or inferred.get("proj_dim", 256),
            "no_recon": inferred.get("no_recon", False),
            "snp_contrastive": inferred.get("snp_contrastive", False),
            "mae_type": inferred.get("mae_type", "latent"),
            "recon_module": inferred.get("recon_module", "none"),
            "hook_layers": getattr(oa, "hook_layers", None) or [6, 9, 12],
            "temperature": 0.07,
            "t1_encoder": getattr(oa, "t1_encoder", None) or "biomedclip2d",
            "pet_encoder": getattr(oa, "pet_encoder", None) or "biomedclip2d",
            "t1_img_size": list(getattr(oa, "t1_img_size", None) or [128, 128, 128]),
            "pet_img_size": list(getattr(oa, "pet_img_size", None) or [128, 128, 128]),
            "t1_patch_size": list(getattr(oa, "t1_patch_size", None) or [16, 16, 16]),
            "pet_patch_size": list(getattr(oa, "pet_patch_size", None) or [16, 16, 16]),
            "biomedclip_model_name": getattr(oa, "biomedclip_model_name", None)
            or "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
            "lora_r": getattr(oa, "lora_r", None) or 32,
            "lora_alpha": getattr(oa, "lora_alpha", None) or 64,
            "lora_dropout": getattr(oa, "lora_dropout", None) or 0.0,
            "lora_target": getattr(oa, "lora_target", None) or "hook",
            "freeze_encoder": inferred.get("freeze_encoder", []),
            "snp_pt_path": getattr(oa, "snp_pt_path", None),
            "snp_dnabert_dir": getattr(oa, "snp_dnabert_dir", None),
            "snp_dnabert_config": getattr(oa, "snp_dnabert_config", None),
            "snp_from_tf": bool(getattr(oa, "snp_from_tf", False) or False),
            "snp_gene_list": "",
            "snp_lstm_hidden_dim": 120,
            "snp_lstm_num_layers": 1,
            "snp_lstm_dropout": 0.5,
            "snp_gene_chunk": 32,
            "snp_max_gene_len": 128,
            "recon_branch": "cls",
            "mae_depth": 4,
            "mae_heads": 8,
            "mae_enc_depth": None,
            "mae_dec_depth": None,
            "mae_dec_heads": None,
            "mae_dec_mlp_ratio": None,
            "shared_decoder": False,
            "no_snp": False,
        }
        for k in ("snp_pt_path", "snp_dnabert_dir", "snp_dnabert_config"):
            if not sa.get(k) and not sa.get("no_snp", False):
                raise ValueError(f"ckpt에 args가 없어 --{k.replace('_', '-')} CLI 인자가 필요합니다.")
    else:
        if override_args:
            for key in [
                "snp_pt_path", "snp_dnabert_dir", "snp_dnabert_config", "snp_from_tf",
                "t1_encoder", "pet_encoder", "t1_img_size", "pet_img_size",
                "t1_patch_size", "pet_patch_size", "hook_layers", "embed_dim",
                "proj_dim", "lora_r", "lora_alpha", "lora_dropout", "lora_target",
                "biomedclip_model_name",
            ]:
                val = getattr(override_args, key, None)
                if val is not None:
                    sa[key] = val

    if "recon_module" not in sa:
        sa["recon_module"] = _infer_config_from_state_dict(sd).get("recon_module", "none")

    no_snp = bool(sa.get("no_snp", False))
    snp_gene_list = [] if no_snp else _resolve_gene_list(sa.get("snp_gene_list", ""), sa.get("snp_pt_path"))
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
            model_name=sa.get("biomedclip_model_name", "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"),
            in_chans=1,
        )
    elif t1_encoder == "dinov2_2d":
        t1_enc = ImageEncoderDINOv2_2D(
            img_size=t1_img_size,
            model_name=sa.get("dinov2_model_name", "facebook/dinov2-base"),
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
            model_name=sa.get("biomedclip_model_name", "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"),
            in_chans=1,
        )
    elif pet_encoder == "dinov2_2d":
        pet_enc = ImageEncoderDINOv2_2D(
            img_size=pet_img_size,
            model_name=sa.get("dinov2_model_name", "facebook/dinov2-base"),
            in_chans=1,
        )
    else:
        pet_enc = ImageEncoderViT3D(
            img_size=pet_img_size,
            patch_size=tuple(sa.get("pet_patch_size", (16, 16, 16))),
            in_chans=1,
        )

    snp_enc = None
    if not no_snp:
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

    lora_r = sa.get("lora_r", 0) or 0
    if lora_r > 0:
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
        if snp_enc is not None:
            freeze_all_params(snp_enc)
            if "snp" not in frozen_encs:
                apply_lora_to_bert_layers(
                    snp_enc.model, layers_1based=lora_layers_1based,
                    r=lora_r, alpha=lora_alpha, dropout=lora_dropout,
                )
    elif snp_enc is not None:
        freeze_all_params(snp_enc)

    no_recon = bool(sa.get("no_recon", False))
    latent_mae = None
    cross_modal_mae = None
    raw_pixel_mae = None
    if not no_recon:
        recon_branch = sa.get("recon_branch", "cls")
        mae_type = sa.get("mae_type", "latent")
        if recon_branch == "raw":
            raw_pixel_mae = RawPixelMAE(
                dim=embed_dim,
                t1_patch_size=_get_2d_patch_size(t1_enc),
                pet_patch_size=_get_2d_patch_size(pet_enc),
                in_chans=1,
            )
        elif mae_type == "crossmodal":
            cross_modal_mae = CrossModalPatchMAE(
                dim=embed_dim,
                enc_depth=sa.get("mae_enc_depth") or sa.get("mae_depth", 4),
                dec_depth=sa.get("mae_dec_depth") or sa.get("mae_depth", 4),
                heads=sa.get("mae_heads", 8),
                num_modalities=2 if no_snp else 3,
                dec_heads=sa.get("mae_dec_heads"),
                dec_mlp_ratio=sa.get("mae_dec_mlp_ratio"),
                shared_decoder=sa.get("shared_decoder", False),
            )
        else:
            latent_mae = LatentMAE(
                dim=embed_dim,
                enc_depth=sa.get("mae_enc_depth") or sa.get("mae_depth", 4),
                dec_depth=sa.get("mae_dec_depth") or sa.get("mae_depth", 4),
                heads=sa.get("mae_heads", 8),
            )

    model = MultiModalStage2Model(
        t1_encoder=t1_enc,
        pet_encoder=pet_enc,
        snp_encoder=snp_enc,
        hook_layers=hook_layers,
        proj_dim=sa.get("proj_dim", 256),
        temperature=sa.get("temperature", 0.07),
        latent_mae=latent_mae,
        raw_pixel_mae=raw_pixel_mae,
        cross_modal_mae=cross_modal_mae,
        embed_dim=embed_dim,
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
        snp_pt_path=sa.get("snp_pt_path"),
        snp_dnabert_dir=sa.get("snp_dnabert_dir"),
        snp_gene_list=snp_gene_list,
        num_genes=num_genes,
        embed_dim=embed_dim,
        no_recon=no_recon,
        no_snp=no_snp,
        recon_branch=sa.get("recon_branch", "cls"),
        mae_type=sa.get("mae_type", "latent"),
        recon_module=sa.get("recon_module", "none"),
        epoch=ckpt.get("epoch", "?"),
        snp_max_gene_len=sa.get("snp_max_gene_len", 128),
        t1_encoder_type=sa.get("t1_encoder", "biomedclip2d"),
        pet_encoder_type=sa.get("pet_encoder", "biomedclip2d"),
        t1_patch_size=tuple(sa.get("t1_patch_size", sa.get("t1_encoder_patch_size", (16, 16, 16)))),
        pet_patch_size=tuple(sa.get("pet_patch_size", (16, 16, 16))),
        ckpt_path=ckpt_path,
    )
    return model, info


@torch.no_grad()
def collect_features_and_tokens(model, loader, device, amp, hook_layers, n_samples):
    all_t1_proj = {L: [] for L in hook_layers}
    all_pet_proj = {L: [] for L in hook_layers}
    all_t1_cls, all_pet_cls = [], []
    all_t1_patches, all_pet_patches = [], []
    all_snp_cls, all_snp_tokens = [], []
    all_valid_t1, all_valid_pet, all_valid_snp = [], [], []
    all_labels = []
    collected = 0

    use_snp = getattr(model, "use_snp", False)
    model.eval()
    for batch in loader:
        for k, v in batch.items():
            if torch.is_tensor(v):
                batch[k] = v.to(device)

        with autocast(enabled=amp):
            t1_out = model.t1_encoder(batch["t1"], return_layers=hook_layers)
            pet_out = model.pet_encoder(batch["pet"], return_layers=hook_layers)
            snp_out = None
            if use_snp:
                snp_out = model.snp_encoder(
                    batch["snp_input_ids"], batch["snp_attention_mask"], return_layers=hook_layers,
                )

        for i, L in enumerate(hook_layers):
            all_t1_proj[L].append(model.proj["t1"](t1_out.cls_feats[i]).cpu())
            all_pet_proj[L].append(model.proj["pet"](pet_out.cls_feats[i]).cpu())

        idx_last = len(hook_layers) - 1
        all_t1_cls.append(t1_out.cls_feats[idx_last].float().cpu())
        all_pet_cls.append(pet_out.cls_feats[idx_last].float().cpu())
        all_t1_patches.append(t1_out.last_hidden[:, 1:, :].float().cpu())
        all_pet_patches.append(pet_out.last_hidden[:, 1:, :].float().cpu())

        if use_snp and snp_out is not None:
            all_snp_cls.append(snp_out.cls_feats[idx_last].float().cpu())
            all_snp_tokens.append(snp_out.last_hidden.float().cpu())
            all_valid_snp.append((~batch["missing_snp"]).cpu())

        all_valid_t1.append((~batch["missing_t1"]).cpu())
        all_valid_pet.append((~batch["missing_pet"]).cpu())
        all_labels.append(batch["label"].cpu())
        collected += batch["label"].size(0)
        if collected >= n_samples:
            break

    if not all_valid_t1:
        return None

    N = min(collected, n_samples)
    features = dict(
        t1_proj={L: torch.cat(all_t1_proj[L], dim=0)[:N] for L in hook_layers},
        pet_proj={L: torch.cat(all_pet_proj[L], dim=0)[:N] for L in hook_layers},
        t1_cls=torch.cat(all_t1_cls, dim=0)[:N],
        pet_cls=torch.cat(all_pet_cls, dim=0)[:N],
        t1_patches=torch.cat(all_t1_patches, dim=0)[:N],
        pet_patches=torch.cat(all_pet_patches, dim=0)[:N],
        valid_t1=torch.cat(all_valid_t1, dim=0)[:N].numpy().astype(bool),
        valid_pet=torch.cat(all_valid_pet, dim=0)[:N].numpy().astype(bool),
        labels=torch.cat(all_labels, dim=0)[:N].numpy(),
        use_snp=use_snp,
    )
    if use_snp and all_snp_cls:
        features["snp_cls"] = torch.cat(all_snp_cls, dim=0)[:N]
        features["snp_tokens"] = torch.cat(all_snp_tokens, dim=0)[:N]
        features["valid_snp"] = torch.cat(all_valid_snp, dim=0)[:N].numpy().astype(bool)
    else:
        features["snp_cls"] = None
        features["snp_tokens"] = None
        features["valid_snp"] = np.zeros(N, dtype=bool)
    return features


def _effective_rank_metrics(x: np.ndarray) -> Tuple[float, float, float, float]:
    if x.ndim != 2 or x.shape[0] < 4:
        return float("nan"), float("nan"), float("nan"), float("nan")
    x = x.astype(np.float64)
    norm = np.linalg.norm(x, axis=1)
    norm_mean = float(norm.mean())
    norm_std = float(norm.std())
    x = x - x.mean(axis=0, keepdims=True)
    cov = (x.T @ x) / max(1, x.shape[0] - 1)
    eig = np.linalg.eigvalsh(cov)
    eig = eig[eig > 1e-12]
    if eig.size == 0:
        return float("nan"), float("nan"), norm_mean, norm_std
    p = eig / eig.sum()
    erank = float(np.exp(-(p * np.log(p + 1e-12)).sum()))
    pr = float((eig.sum() ** 2) / (np.square(eig).sum() + 1e-12))
    return erank, pr, norm_mean, norm_std


def compute_regularization_summary(features: dict, hook_layers: List[int]) -> List[dict]:
    rep = compute_representation_quality(
        features["t1_proj"], features["pet_proj"],
        features["valid_t1"], features["valid_pet"],
        features["labels"], hook_layers,
    )
    rep_by_layer = {r["layer"]: r for r in rep}
    rows = []
    for L in hook_layers:
        row = dict(rep_by_layer[L])
        row["separability_gap"] = row["intra_class_sim"] - row["inter_class_sim"]
        idx_t1 = np.where(features["valid_t1"])[0]
        idx_pet = np.where(features["valid_pet"])[0]
        er_t1, pr_t1, nm_t1, ns_t1 = _effective_rank_metrics(features["t1_proj"][L][idx_t1].numpy())
        er_pet, pr_pet, nm_pet, ns_pet = _effective_rank_metrics(features["pet_proj"][L][idx_pet].numpy())
        row.update({
            "effective_rank_t1": er_t1,
            "effective_rank_pet": er_pet,
            "participation_ratio_t1": pr_t1,
            "participation_ratio_pet": pr_pet,
            "feature_norm_mean_t1": nm_t1,
            "feature_norm_std_t1": ns_t1,
            "feature_norm_mean_pet": nm_pet,
            "feature_norm_std_pet": ns_pet,
        })
        rows.append(row)
    return rows


def _safe_token_metrics(pred_tokens: torch.Tensor, target_tokens: torch.Tensor) -> Tuple[float, float]:
    if pred_tokens is None or target_tokens is None or pred_tokens.numel() < 10:
        return float("nan"), float("nan")
    mse = ((pred_tokens - target_tokens) ** 2).mean().item()
    var = target_tokens.var().item()
    r2 = float("nan") if var <= 1e-10 else float(1.0 - mse / var)
    cos = float(F.cosine_similarity(pred_tokens, target_tokens, dim=-1).mean().item())
    return r2, cos


def _full_modal_indices(features: dict, max_n: int) -> np.ndarray:
    valid = features["valid_t1"] & features["valid_pet"]
    if features.get("use_snp", False):
        valid = valid & features["valid_snp"]
    idx = np.where(valid)[0]
    return idx[:max_n]


def compute_mask_stability(model, features: dict, device, mask_ratios: List[float], n_trials: int, max_n: int) -> List[dict]:
    rows = []
    idx = _full_modal_indices(features, max_n)
    if len(idx) < 4:
        return rows

    use_snp = bool(features.get("use_snp", False))
    t1_cls = features["t1_cls"][idx].to(device)
    pet_cls = features["pet_cls"][idx].to(device)
    snp_cls = features["snp_cls"][idx].to(device) if use_snp and features["snp_cls"] is not None else None
    t1_patch = features["t1_patches"][idx].to(device)
    pet_patch = features["pet_patches"][idx].to(device)
    snp_tokens = features["snp_tokens"][idx].to(device) if use_snp and features["snp_tokens"] is not None else None

    for ratio in mask_ratios:
        cls_r2_vals, cls_cos_vals, cls_pool_vals = [], [], []
        patch_r2_vals, patch_cos_vals, patch_pool_vals = [], [], []
        t1_patch_r2_vals, pet_patch_r2_vals, snp_patch_r2_vals = [], [], []
        cls_context_gain_vals = []
        patch_context_gain_vals = []
        t1_context_gain_vals, pet_context_gain_vals = [], []

        for _ in range(n_trials):
            # ----- CLS stability -----
            if model.latent_mae is not None or model.cross_modal_mae is not None:
                if use_snp and snp_cls is not None:
                    cls_tokens = torch.stack([t1_cls, pet_cls, snp_cls], dim=1)
                else:
                    cls_tokens = torch.stack([t1_cls, pet_cls], dim=1)

                B, M, D = cls_tokens.shape
                token_sel = (torch.rand(B, M, 1, device=device) < ratio)
                token_mask = token_sel.expand(B, M, D)

                if model.cross_modal_mae is not None:
                    t1_tok = cls_tokens[:, :1, :]
                    pet_tok = cls_tokens[:, 1:2, :]
                    t1_sel = token_sel[:, :1, :].expand(B, 1, D)
                    pet_sel = token_sel[:, 1:2, :].expand(B, 1, D)
                    t1_mod = torch.zeros((B, 1), dtype=torch.long, device=device)
                    pet_mod = torch.ones((B, 1), dtype=torch.long, device=device)
                    snp_tok = cls_tokens[:, 2:, :] if use_snp and M > 2 else None
                    snp_mod = torch.full((B, 1), 2, dtype=torch.long, device=device) if snp_tok is not None else None
                    t1_pred, pet_pred = model.cross_modal_mae(
                        t1_tokens=t1_tok,
                        pet_tokens=pet_tok,
                        t1_mask=t1_sel,
                        pet_mask=pet_sel,
                        t1_mod_ids=t1_mod,
                        pet_mod_ids=pet_mod,
                        snp_tokens=snp_tok,
                        snp_mod_ids=snp_mod,
                        cross_modal=True,
                    )
                    t1_pred_intra, pet_pred_intra = model.cross_modal_mae(
                        t1_tokens=t1_tok,
                        pet_tokens=pet_tok,
                        t1_mask=t1_sel,
                        pet_mask=pet_sel,
                        t1_mod_ids=t1_mod,
                        pet_mod_ids=pet_mod,
                        snp_tokens=snp_tok,
                        snp_mod_ids=snp_mod,
                        cross_modal=False,
                    )
                    cls_pred = torch.cat([t1_pred, pet_pred], dim=1)
                    cls_pred_intra = torch.cat([t1_pred_intra, pet_pred_intra], dim=1)
                    cls_target = torch.cat([t1_tok, pet_tok], dim=1)
                    cls_sel2 = token_sel[:, :2, 0]
                    mp = cls_pred[cls_sel2]
                    mt = cls_target[cls_sel2]
                    cls_r2, cls_cos = _safe_token_metrics(mp, mt)
                    cls_r2_intra, _ = _safe_token_metrics(cls_pred_intra[cls_sel2], mt)
                    if not math.isnan(cls_r2):
                        cls_r2_vals.append(cls_r2)
                        cls_cos_vals.append(cls_cos)
                    if not math.isnan(cls_r2) and not math.isnan(cls_r2_intra):
                        cls_context_gain_vals.append(cls_r2 - cls_r2_intra)

                    recon_full = cls_tokens.clone()
                    recon_full[:, :2, :] = torch.where(token_mask[:, :2, :], cls_pred, recon_full[:, :2, :])
                    pooled_cos = F.cosine_similarity(recon_full.mean(dim=1), cls_tokens.mean(dim=1), dim=-1).mean().item()
                    cls_pool_vals.append(float(pooled_cos))
                else:
                    mod_ids = None
                    if M != model.latent_mae.num_modalities:
                        mod_ids = torch.arange(M, device=device).unsqueeze(0).expand(B, M)
                    pred = model.latent_mae(tokens=cls_tokens, mask=token_mask, mod_ids=mod_ids)
                    mp = pred[token_sel[:, :, 0]]
                    mt = cls_tokens[token_sel[:, :, 0]]
                    cls_r2, cls_cos = _safe_token_metrics(mp, mt)
                    if not math.isnan(cls_r2):
                        cls_r2_vals.append(cls_r2)
                        cls_cos_vals.append(cls_cos)

                    recon_full = torch.where(token_mask, pred, cls_tokens)
                    pooled_cos = F.cosine_similarity(recon_full.mean(dim=1), cls_tokens.mean(dim=1), dim=-1).mean().item()
                    cls_pool_vals.append(float(pooled_cos))

            # ----- Patch stability -----
            if model.cross_modal_mae is not None:
                B, n_t1, D = t1_patch.shape
                n_pet = pet_patch.size(1)
                t1_sel = (torch.rand(B, n_t1, 1, device=device) < ratio).expand(B, n_t1, D)
                pet_sel = (torch.rand(B, n_pet, 1, device=device) < ratio).expand(B, n_pet, D)
                t1_mod = torch.zeros((B, n_t1), dtype=torch.long, device=device)
                pet_mod = torch.ones((B, n_pet), dtype=torch.long, device=device)
                snp_mod = None
                if use_snp and snp_tokens is not None:
                    snp_mod = torch.full((B, snp_tokens.size(1)), 2, dtype=torch.long, device=device)

                t1_pred, pet_pred = model.cross_modal_mae(
                    t1_tokens=t1_patch,
                    pet_tokens=pet_patch,
                    t1_mask=t1_sel,
                    pet_mask=pet_sel,
                    t1_mod_ids=t1_mod,
                    pet_mod_ids=pet_mod,
                    snp_tokens=snp_tokens,
                    snp_mod_ids=snp_mod,
                    cross_modal=True,
                )
                t1_pred_intra, pet_pred_intra = model.cross_modal_mae(
                    t1_tokens=t1_patch,
                    pet_tokens=pet_patch,
                    t1_mask=t1_sel,
                    pet_mask=pet_sel,
                    t1_mod_ids=t1_mod,
                    pet_mod_ids=pet_mod,
                    snp_tokens=snp_tokens,
                    snp_mod_ids=snp_mod,
                    cross_modal=False,
                )
                t1_r2, _ = _safe_token_metrics(t1_pred[t1_sel[:, :, 0]], t1_patch[t1_sel[:, :, 0]])
                pet_r2, _ = _safe_token_metrics(pet_pred[pet_sel[:, :, 0]], pet_patch[pet_sel[:, :, 0]])
                t1_r2_intra, _ = _safe_token_metrics(t1_pred_intra[t1_sel[:, :, 0]], t1_patch[t1_sel[:, :, 0]])
                pet_r2_intra, _ = _safe_token_metrics(pet_pred_intra[pet_sel[:, :, 0]], pet_patch[pet_sel[:, :, 0]])
                mp = torch.cat([t1_pred[t1_sel[:, :, 0]], pet_pred[pet_sel[:, :, 0]]], dim=0)
                mt = torch.cat([t1_patch[t1_sel[:, :, 0]], pet_patch[pet_sel[:, :, 0]]], dim=0)
                patch_r2, patch_cos = _safe_token_metrics(mp, mt)
                mp_intra = torch.cat([t1_pred_intra[t1_sel[:, :, 0]], pet_pred_intra[pet_sel[:, :, 0]]], dim=0)
                patch_r2_intra, _ = _safe_token_metrics(mp_intra, mt)
                if not math.isnan(t1_r2):
                    t1_patch_r2_vals.append(t1_r2)
                if not math.isnan(pet_r2):
                    pet_patch_r2_vals.append(pet_r2)
                if not math.isnan(patch_r2):
                    patch_r2_vals.append(patch_r2)
                    patch_cos_vals.append(patch_cos)
                if not math.isnan(patch_r2) and not math.isnan(patch_r2_intra):
                    patch_context_gain_vals.append(patch_r2 - patch_r2_intra)
                if not math.isnan(t1_r2) and not math.isnan(t1_r2_intra):
                    t1_context_gain_vals.append(t1_r2 - t1_r2_intra)
                if not math.isnan(pet_r2) and not math.isnan(pet_r2_intra):
                    pet_context_gain_vals.append(pet_r2 - pet_r2_intra)

                recon_t1 = torch.where(t1_sel, t1_pred, t1_patch)
                recon_pet = torch.where(pet_sel, pet_pred, pet_patch)
                orig_img = torch.cat([t1_patch, pet_patch], dim=1).mean(dim=1)
                recon_img = torch.cat([recon_t1, recon_pet], dim=1).mean(dim=1)
                patch_pool_vals.append(float(F.cosine_similarity(recon_img, orig_img, dim=-1).mean().item()))

            elif model.latent_mae is not None:
                tok_list = [t1_patch, pet_patch]
                id_list = [
                    torch.zeros((t1_patch.size(0), t1_patch.size(1)), dtype=torch.long, device=device),
                    torch.ones((pet_patch.size(0), pet_patch.size(1)), dtype=torch.long, device=device),
                ]
                if use_snp and snp_tokens is not None:
                    tok_list.append(snp_tokens)
                    id_list.append(torch.full((snp_tokens.size(0), snp_tokens.size(1)), 2, dtype=torch.long, device=device))
                patch_tokens = torch.cat(tok_list, dim=1)
                mod_ids = torch.cat(id_list, dim=1)

                B, T, D = patch_tokens.shape
                token_sel = (torch.rand(B, T, 1, device=device) < ratio)
                token_mask = token_sel.expand(B, T, D)
                pred = model.latent_mae(tokens=patch_tokens, mask=token_mask, mod_ids=mod_ids)

                mp = pred[token_sel[:, :, 0]]
                mt = patch_tokens[token_sel[:, :, 0]]
                patch_r2, patch_cos = _safe_token_metrics(mp, mt)
                if not math.isnan(patch_r2):
                    patch_r2_vals.append(patch_r2)
                    patch_cos_vals.append(patch_cos)

                n_t1 = t1_patch.size(1)
                n_pet = pet_patch.size(1)
                sel_t1 = token_sel[:, :n_t1, 0]
                sel_pet = token_sel[:, n_t1:n_t1 + n_pet, 0]
                t1_r2, _ = _safe_token_metrics(pred[:, :n_t1, :][sel_t1], t1_patch[sel_t1])
                pet_r2, _ = _safe_token_metrics(pred[:, n_t1:n_t1 + n_pet, :][sel_pet], pet_patch[sel_pet])
                if not math.isnan(t1_r2):
                    t1_patch_r2_vals.append(t1_r2)
                if not math.isnan(pet_r2):
                    pet_patch_r2_vals.append(pet_r2)
                if use_snp and snp_tokens is not None:
                    sel_snp = token_sel[:, n_t1 + n_pet:, 0]
                    snp_r2, _ = _safe_token_metrics(pred[:, n_t1 + n_pet:, :][sel_snp], snp_tokens[sel_snp])
                    if not math.isnan(snp_r2):
                        snp_patch_r2_vals.append(snp_r2)

                recon_full = torch.where(token_mask, pred, patch_tokens)
                patch_pool_vals.append(float(F.cosine_similarity(recon_full.mean(dim=1), patch_tokens.mean(dim=1), dim=-1).mean().item()))

        rows.append({
            "scope": "cls",
            "mask_ratio": ratio,
            "recon_r2": float(np.mean(cls_r2_vals)) if cls_r2_vals else float("nan"),
            "recon_cos": float(np.mean(cls_cos_vals)) if cls_cos_vals else float("nan"),
            "pooled_cos": float(np.mean(cls_pool_vals)) if cls_pool_vals else float("nan"),
            "t1_recon_r2": float("nan"),
            "pet_recon_r2": float("nan"),
            "snp_recon_r2": float("nan"),
            "context_gain_r2": float(np.mean(cls_context_gain_vals)) if cls_context_gain_vals else float("nan"),
            "t1_context_gain_r2": float("nan"),
            "pet_context_gain_r2": float("nan"),
            "n_samples": int(len(idx)),
            "n_trials": n_trials,
        })
        rows.append({
            "scope": "patch",
            "mask_ratio": ratio,
            "recon_r2": float(np.mean(patch_r2_vals)) if patch_r2_vals else float("nan"),
            "recon_cos": float(np.mean(patch_cos_vals)) if patch_cos_vals else float("nan"),
            "pooled_cos": float(np.mean(patch_pool_vals)) if patch_pool_vals else float("nan"),
            "t1_recon_r2": float(np.mean(t1_patch_r2_vals)) if t1_patch_r2_vals else float("nan"),
            "pet_recon_r2": float(np.mean(pet_patch_r2_vals)) if pet_patch_r2_vals else float("nan"),
            "snp_recon_r2": float(np.mean(snp_patch_r2_vals)) if snp_patch_r2_vals else float("nan"),
            "context_gain_r2": float(np.mean(patch_context_gain_vals)) if patch_context_gain_vals else float("nan"),
            "t1_context_gain_r2": float(np.mean(t1_context_gain_vals)) if t1_context_gain_vals else float("nan"),
            "pet_context_gain_r2": float(np.mean(pet_context_gain_vals)) if pet_context_gain_vals else float("nan"),
            "n_samples": int(len(idx)),
            "n_trials": n_trials,
        })
    return rows


def _pick_ratio(rows: List[dict], scope: str, target: float = 0.5) -> Optional[dict]:
    cand = [r for r in rows if r.get("scope") == scope]
    if not cand:
        return None
    cand.sort(key=lambda r: abs(r["mask_ratio"] - target))
    return cand[0]


def write_markdown_report(info: dict, reg_rows: List[dict], local_rows: List[dict], stability_rows: List[dict], out_path: str):
    last = reg_rows[-1] if reg_rows else None
    cls_mid = _pick_ratio(stability_rows, "cls", 0.5)
    patch_mid = _pick_ratio(stability_rows, "patch", 0.5)
    t1_local = next((r for r in local_rows if r["modality"] == "T1"), None)
    pet_local = next((r for r in local_rows if r["modality"] == "PET"), None)

    lines = []
    lines.append(f"# Reconstruction Evidence Report (epoch {info['epoch']})")
    lines.append("")
    lines.append("## Checkpoint")
    lines.append(f"- checkpoint: `{info['ckpt_path']}`")
    lines.append(f"- mae_type: `{info.get('mae_type', 'latent')}`")
    lines.append(f"- recon_module: `{info.get('recon_module', 'none')}`")
    lines.append(f"- recon_branch: `{info.get('recon_branch', 'cls')}`")
    lines.append(f"- no_recon: `{info.get('no_recon', False)}`")
    lines.append(f"- no_snp: `{info.get('no_snp', False)}`")
    lines.append("")

    lines.append("## 1. Regularization Evidence")
    if last is not None:
        lines.append(f"- Last hook layer L{last['layer']} silhouette: `{last['silhouette']:.4f}`")
        lines.append(f"- Last hook layer separability gap (intra - inter): `{last['separability_gap']:.4f}`")
        lines.append(f"- Effective rank (T1/PET): `{last['effective_rank_t1']:.2f}` / `{last['effective_rank_pet']:.2f}`")
        lines.append(f"- Participation ratio (T1/PET): `{last['participation_ratio_t1']:.2f}` / `{last['participation_ratio_pet']:.2f}`")
    if cls_mid is not None:
        lines.append(f"- Masked CLS reconstruction @ mask={cls_mid['mask_ratio']:.2f}: `R2={cls_mid['recon_r2']:.4f}`, `cos={cls_mid['recon_cos']:.4f}`, `pooled_cos={cls_mid['pooled_cos']:.4f}`")
        if not math.isnan(cls_mid.get("context_gain_r2", float("nan"))):
            lines.append(f"- CLS cross-modal context gain @ mask={cls_mid['mask_ratio']:.2f}: `ΔR2={cls_mid['context_gain_r2']:.4f}`")
    else:
        lines.append("- Masked CLS reconstruction stability: `N/A` (현재 checkpoint 타입에서 직접 계산하지 못했거나 샘플 수가 부족함)")
    lines.append("")

    lines.append("## 2. Spatial Detail Evidence")
    if t1_local is not None:
        lines.append(f"- T1 locality gap (adj - non_adj): `{t1_local['locality_gap']:.4f}` ; patch variance: `{t1_local['patch_variance']:.6f}`")
    if pet_local is not None:
        lines.append(f"- PET locality gap (adj - non_adj): `{pet_local['locality_gap']:.4f}` ; patch variance: `{pet_local['patch_variance']:.6f}`")
    if patch_mid is not None:
        lines.append(f"- Masked patch reconstruction @ mask={patch_mid['mask_ratio']:.2f}: `R2={patch_mid['recon_r2']:.4f}`, `cos={patch_mid['recon_cos']:.4f}`, `pooled_cos={patch_mid['pooled_cos']:.4f}`")
        lines.append(f"- Modality-specific patch R2 (T1/PET/SNP): `{patch_mid['t1_recon_r2']:.4f}` / `{patch_mid['pet_recon_r2']:.4f}` / `{patch_mid['snp_recon_r2']:.4f}`")
        if not math.isnan(patch_mid.get("context_gain_r2", float("nan"))):
            lines.append(f"- Patch cross-modal context gain @ mask={patch_mid['mask_ratio']:.2f}: `ΔR2={patch_mid['context_gain_r2']:.4f}` (T1 `{patch_mid['t1_context_gain_r2']:.4f}`, PET `{patch_mid['pet_context_gain_r2']:.4f}`)")
    else:
        lines.append("- Masked patch reconstruction stability: `N/A` (현재 checkpoint 타입에서 직접 계산하지 못했거나 샘플 수가 부족함)")
    lines.append("")

    lines.append("## 3. Suggested Narrative")
    lines.append("- 정규화: representation이 class-separable하면서도 effective rank가 유지되면, 복원 모듈이 collapse를 막고 distributed latent를 유지했다고 해석할 수 있다.")
    lines.append("- 공간 디테일: adjacent patch similarity가 non-adjacent보다 높고 locality gap이 양수면, encoder가 지역적 구조를 보존한 채 token을 배치하고 있음을 보여준다.")
    lines.append("- 복원 가능성: masked CLS/patch reconstruction의 R2와 cosine이 유지되면, 모델이 단순 정렬만이 아니라 context에서 가려진 정보를 복원 가능한 형태로 latent를 조직했다고 주장할 수 있다.")
    lines.append("- 이 리포트는 단일 checkpoint 기반 mechanistic evidence이며, causal claim은 `--no-recon` 통제 실험과 함께 제시할 때 가장 강해진다.")
    lines.append("")

    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved -> {out_path}")


def main():
    args = parse_args()

    torch.cuda.set_device(args.gpu)
    device = torch.device("cuda", args.gpu)

    print(f"Loading checkpoint: {args.ckpt}")
    model, info = build_model_from_stage2_ckpt(args.ckpt, device, override_args=args)
    print(
        f"  epoch={info['epoch']}, hook_layers={info['hook_layers']}, "
        f"no_recon={info['no_recon']}, mae_type={info['mae_type']}, "
        f"recon_module={info['recon_module']}, recon_branch={info['recon_branch']}"
    )

    xform = build_monai_transforms(
        t1_img_size=info["t1_img_size"],
        pet_img_size=info["pet_img_size"],
        apply_t1_transform=False,
        apply_pet_transform=False,
    )
    tokenizer = None if info.get("no_snp", False) else AutoTokenizer.from_pretrained(info["snp_dnabert_dir"])
    collate_fn = build_collate_fn(
        tokenizer,
        max_gene_len=info["snp_max_gene_len"],
        t1_img_size=info["t1_img_size"],
        pet_img_size=info["pet_img_size"],
        num_genes=info["num_genes"],
    )
    ds = MultiModalCSVDataset(
        csv_path=args.csv,
        snp_pt_path=None if info.get("no_snp", False) else info["snp_pt_path"],
        snp_gene_list=info["snp_gene_list"],
        transform=xform,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    print(f"Collecting features from {len(ds)} samples (max {args.n_samples})...")
    features = collect_features_and_tokens(
        model,
        loader,
        device,
        args.amp,
        hook_layers=info["hook_layers"],
        n_samples=args.n_samples,
    )
    if features is None:
        print("Feature collection failed")
        return

    n_total = len(features["labels"])
    n_ad = int((features["labels"] == 1).sum())
    n_cn = int((features["labels"] == 0).sum())
    print(f"  Collected: {n_total} samples (AD={n_ad}, CN={n_cn})")

    out_dir = args.out_dir or os.path.join(os.path.dirname(args.ckpt), "recon_evidence")
    os.makedirs(out_dir, exist_ok=True)

    eval_layers = args.layers if args.layers else info["hook_layers"]
    eval_layers = [L for L in eval_layers if L in info["hook_layers"]]

    print("\n" + "=" * 70)
    print("  1. Regularization Summary")
    print("=" * 70)
    reg_rows = compute_regularization_summary(features, eval_layers)
    for r in reg_rows:
        print(
            f"  Layer {r['layer']:>2d} | sil={r['silhouette']:.4f}  gap={r['separability_gap']:.4f}  "
            f"erank(T1/PET)={r['effective_rank_t1']:.2f}/{r['effective_rank_pet']:.2f}"
        )
    reg_path = os.path.join(out_dir, f"regularization_summary_ep{info['epoch']}.csv")
    save_csv(reg_rows, reg_path)

    print("\n" + "=" * 70)
    print("  2. Local Consistency")
    print("=" * 70)
    local_rows = compute_local_consistency(
        model,
        features,
        info,
        device,
        out_dir=out_dir,
        mask_ratio=0.5,
        n_trials=args.mask_trials,
        dpi=args.dpi,
    )
    for r in local_rows:
        print(
            f"  {r['modality']:>3s} | adj={r['adjacent_sim']:.4f}  non-adj={r['non_adjacent_sim']:.4f}  "
            f"gap={r['locality_gap']:.4f}  var={r['patch_variance']:.6f}  recon_r2={r['reconstruction_r2']:.4f}"
        )
    local_path = os.path.join(out_dir, f"local_consistency_summary_ep{info['epoch']}.csv")
    save_csv(local_rows, local_path)

    print("\n" + "=" * 70)
    print("  3. Mask Stability")
    print("=" * 70)
    stability_rows = compute_mask_stability(
        model,
        features,
        device,
        mask_ratios=args.mask_ratios,
        n_trials=args.mask_trials,
        max_n=args.stability_samples,
    )
    if not stability_rows and info.get("recon_module") == "raw":
        print("  [note] raw_pixel_mae checkpoint에서는 현재 mask_stability가 feature-space 기준으로 구현되지 않아 비어 있을 수 있습니다.")
    for r in stability_rows:
        print(
            f"  {r['scope']:>5s} | mask={r['mask_ratio']:.2f}  R2={r['recon_r2']:.4f}  "
            f"cos={r['recon_cos']:.4f}  pooled_cos={r['pooled_cos']:.4f}"
        )
    stability_path = os.path.join(out_dir, f"mask_stability_ep{info['epoch']}.csv")
    save_csv(stability_rows, stability_path)

    report_path = os.path.join(out_dir, f"reconstruction_evidence_ep{info['epoch']}.md")
    write_markdown_report(info, reg_rows, local_rows, stability_rows, report_path)

    print("\n" + "=" * 70)
    print("  Output files")
    print("=" * 70)
    print(f"  {reg_path}")
    print(f"  {local_path}")
    print(f"  {stability_path}")
    print(f"  {report_path}")
    for r in local_rows:
        hm = os.path.join(out_dir, f"sim_heatmap_{r['modality']}_ep{info['epoch']}.png")
        print(f"  {hm}")


if __name__ == "__main__":
    main()
