# ramp/models/fusion_backbone.py
# -*- coding: utf-8 -*-
"""
Multimodal Fusion Backbone
==========================

Shared frontend that reuses the **same** pretrained encoders
(BioMedCLIP2D T1/PET + DNABERT-LSTM SNP) used at init time for stage2 fusion
training, feeding per-modality tokens/CLS/validity to any fusion head
(mmFormer / ShaSpec / Flex-MoE, etc.).

Design
------
* Reproduces the encoder setup / ckpt loading / LoRA insertion logic exactly as
  in `train_stage2_fusion.py`.
* `encode(batch)` returns every representation a fusion head needs in one dict:
    t1_tokens  (B, N_t1, D)   t1_cls  (B, D)   valid_t1  (B,)
    pet_tokens (B, N_pet, D)  pet_cls (B, D)   valid_pet (B,)
    snp_tokens (B, G,    D)   snp_cls (B, D)   valid_snp (B,)
* Modality order (index) is always fixed to ["t1", "pet", "snp"].
"""

from typing import Dict, List, Optional

import torch
import torch.nn as nn

from .encoders import (
    ImageEncoderViT3D,
    ImageEncoderDistanceLoss3D,
    ImageEncoderBioMedCLIP2D,
    ImageEncoderDINOv2_2D,
    TextEncoderDNABERTLSTM,
)
from .checkpoints import load_pretrained
from ..utils.lora import (
    replace_linear_with_lora,
    apply_lora_to_bert_layers,
    freeze_all_params,
)

MODALITIES: List[str] = ["t1", "pet", "snp"]
NUM_MODALITIES: int = len(MODALITIES)


# ═══════════════════════════════════════════════════════════════════
# Encoder builders (same behavior as train_stage2_fusion.py)
# ═══════════════════════════════════════════════════════════════════

def build_image_encoder(kind, img_size, patch_size, ckpt_path, ckpt_which,
                        biomedclip_name, dinov2_name):
    if kind == "distanceloss3d":
        return ImageEncoderDistanceLoss3D(
            img_size=img_size, patch_size=patch_size,
            ckpt_path=ckpt_path, ckpt_which=ckpt_which,
        )
    if kind == "biomedclip2d":
        return ImageEncoderBioMedCLIP2D(
            img_size=img_size, model_name=biomedclip_name,
            ckpt_path=ckpt_path, in_chans=1,
        )
    if kind == "dinov2_2d":
        return ImageEncoderDINOv2_2D(
            img_size=img_size, model_name=dinov2_name,
            ckpt_path=ckpt_path, in_chans=1,
        )
    return ImageEncoderViT3D(img_size=img_size, patch_size=patch_size, in_chans=1)


def _lora_all_blocks(encoder, r, alpha, dropout):
    """Insert LoRA into every ViT block (same as stage2)."""
    n_blocks = len(encoder.vit.blocks)
    for idx in range(n_blocks):
        replace_linear_with_lora(
            encoder.vit.blocks[idx], r=r, alpha=alpha, dropout=dropout,
        )
    return n_blocks


def build_backbone(args, num_genes: int, logger=None):
    """
    Build the t1/pet/snp encoders from args, including ckpt loading + LoRA insertion.
    Reproduces the encoder setup block of `train_stage2_fusion.py` main() exactly.

    Returns: MultiModalBackbone
    """
    def _log(msg):
        if logger is not None:
            logger.info(msg)

    # ─── Image encoders ──────────────────────────────────────────────
    t1_enc = build_image_encoder(
        args.t1_encoder, args.t1_img_size, args.t1_patch_size,
        args.t1_ckpt, args.t1_ckpt_which,
        args.biomedclip_model_name, args.dinov2_model_name,
    )
    pet_enc = build_image_encoder(
        args.pet_encoder, args.pet_img_size, args.pet_patch_size,
        args.pet_ckpt, args.t1_ckpt_which,
        args.biomedclip_model_name, args.dinov2_model_name,
    )

    # biomedclip2d/dinov2_2d load ckpt inside their constructor; load others explicitly.
    if args.t1_encoder not in ("distanceloss3d", "biomedclip2d", "dinov2_2d"):
        load_pretrained(t1_enc, args.t1_ckpt, strict=False, key=None)
    if args.pet_encoder not in ("biomedclip2d", "dinov2_2d"):
        load_pretrained(pet_enc, args.pet_ckpt, strict=False, key=None)

    if args.grad_ckp:
        t1_enc.enable_grad_checkpointing()
        pet_enc.enable_grad_checkpointing()
        _log("Gradient checkpointing enabled")

    frozen_encs = set(args.freeze_encoder)
    freeze_all_params(t1_enc)
    freeze_all_params(pet_enc)

    if "t1" not in frozen_encs:
        n = _lora_all_blocks(t1_enc, args.lora_r, args.lora_alpha, args.lora_dropout)
        _log(f"T1 encoder LoRA inserted → {n} blocks (all)")
    else:
        _log("T1 encoder fully frozen")
    if "pet" not in frozen_encs:
        n = _lora_all_blocks(pet_enc, args.lora_r, args.lora_alpha, args.lora_dropout)
        _log(f"PET encoder LoRA inserted → {n} blocks (all)")
    else:
        _log("PET encoder fully frozen")

    # ─── SNP encoder ─────────────────────────────────────────────────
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
    freeze_all_params(snp_enc)
    if ("snp" not in frozen_encs) and args.snp_lora and not args.snp_freeze_bert:
        n_bert = len(snp_enc.model.encoder.layer)
        apply_lora_to_bert_layers(
            snp_enc.model, layers_1based=list(range(1, n_bert + 1)),
            r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout,
        )
        _log(f"SNP BERT LoRA inserted → {n_bert} blocks (all)")
    else:
        _log("SNP encoder BERT fully frozen (no LoRA)")
    # LSTM / projection always trainable (same as stage2)
    if "snp" not in frozen_encs:
        for name, p in snp_enc.named_parameters():
            if name.startswith("lstm.") or name.startswith("gene_proj") or name.startswith("concat_proj"):
                p.requires_grad = True

    return MultiModalBackbone(
        t1_encoder=t1_enc, pet_encoder=pet_enc, snp_encoder=snp_enc,
        cls_layer=args.cls_layer,
    )


# ═══════════════════════════════════════════════════════════════════
# Backbone module
# ═══════════════════════════════════════════════════════════════════

class MultiModalBackbone(nn.Module):
    def __init__(self, t1_encoder, pet_encoder, snp_encoder, cls_layer: int):
        super().__init__()
        self.t1_encoder = t1_encoder
        self.pet_encoder = pet_encoder
        self.snp_encoder = snp_encoder
        self.cls_layer = cls_layer

    def token_counts(self) -> Dict[str, int]:
        n_t1 = int(self.t1_encoder.vit.pos_embed.size(1) - 1)
        n_pet = int(self.pet_encoder.vit.pos_embed.size(1) - 1)
        return {"t1": n_t1, "pet": n_pet}

    def encode(self, batch) -> Dict[str, torch.Tensor]:
        """
        Returns dict with per-modality tokens / CLS / validity.

        tokens:  patch/gene tokens excluding CLS (B, N, D)
        cls:     CLS from the last hook layer (B, D)
        valid:   (B,) bool — True = modality present
        """
        t1_out = self.t1_encoder(batch["t1"], return_layers=[self.cls_layer])
        pet_out = self.pet_encoder(batch["pet"], return_layers=[self.cls_layer])
        snp_out = self.snp_encoder(
            batch["snp_input_ids"], batch["snp_attention_mask"],
            return_layers=[self.cls_layer],
        )

        valid_t1 = ~batch["missing_t1"]
        valid_pet = ~batch["missing_pet"]
        valid_snp = ~batch["missing_snp"]

        return {
            "t1_tokens": t1_out.last_hidden[:, 1:, :],
            "t1_cls": t1_out.cls_feats[0],
            "valid_t1": valid_t1,
            "pet_tokens": pet_out.last_hidden[:, 1:, :],
            "pet_cls": pet_out.cls_feats[0],
            "valid_pet": valid_pet,
            "snp_tokens": snp_out.last_hidden,
            "snp_cls": snp_out.cls_feats[0],
            "valid_snp": valid_snp,
        }
