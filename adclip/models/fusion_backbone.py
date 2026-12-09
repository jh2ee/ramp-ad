# adclip/models/fusion_backbone.py
# -*- coding: utf-8 -*-
"""
Multimodal Fusion Backbone
==========================

Stage2 fusion 학습 시 init 에 쓰는 것과 **동일한** pretrained encoder
(BioMedCLIP2D T1/PET + DNABERT-LSTM SNP) 를 그대로 재사용해서,
mmFormer / ShaSpec / Flex-MoE 등 임의의 fusion head 에 per-modality
토큰/CLS/validity 를 공급하는 공용 프론트엔드.

핵심 설계
--------
* 인코더 구성/ckpt 로딩/LoRA 삽입 로직을 `train_stage2_fusion.py` 와 동일하게 재현.
* `encode(batch)` 는 fusion head 가 필요로 하는 모든 표현을 한 dict 로 반환:
    t1_tokens  (B, N_t1, D)   t1_cls  (B, D)   valid_t1  (B,)
    pet_tokens (B, N_pet, D)  pet_cls (B, D)   valid_pet (B,)
    snp_tokens (B, G,    D)   snp_cls (B, D)   valid_snp (B,)
* 모달리티 순서(index)는 항상 ["t1", "pet", "snp"] 로 고정.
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
# Encoder builders (train_stage2_fusion.py 와 동일 동작)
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
    """ViT 의 모든 block 에 LoRA 삽입 (stage2 와 동일)."""
    n_blocks = len(encoder.vit.blocks)
    for idx in range(n_blocks):
        replace_linear_with_lora(
            encoder.vit.blocks[idx], r=r, alpha=alpha, dropout=dropout,
        )
    return n_blocks


def build_backbone(args, num_genes: int, logger=None):
    """
    args 로부터 t1/pet/snp 인코더를 구성하고 ckpt 로딩 + LoRA 삽입까지 수행.
    `train_stage2_fusion.py` main() 의 인코더 구성 블록을 그대로 재현한다.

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

    # biomedclip2d/dinov2_2d 는 constructor 안에서 ckpt 로딩됨. 그 외만 명시 로드.
    if args.t1_encoder not in ("distanceloss3d", "biomedclip2d", "dinov2_2d"):
        load_pretrained(t1_enc, args.t1_ckpt, strict=False, key=None)
    if args.pet_encoder not in ("biomedclip2d", "dinov2_2d"):
        load_pretrained(pet_enc, args.pet_ckpt, strict=False, key=None)

    if args.grad_ckp:
        t1_enc.enable_grad_checkpointing()
        pet_enc.enable_grad_checkpointing()
        _log("Gradient checkpointing 활성화")

    frozen_encs = set(args.freeze_encoder)
    freeze_all_params(t1_enc)
    freeze_all_params(pet_enc)

    if "t1" not in frozen_encs:
        n = _lora_all_blocks(t1_enc, args.lora_r, args.lora_alpha, args.lora_dropout)
        _log(f"T1 encoder LoRA 삽입 → {n} blocks (all)")
    else:
        _log("T1 encoder 완전 freeze")
    if "pet" not in frozen_encs:
        n = _lora_all_blocks(pet_enc, args.lora_r, args.lora_alpha, args.lora_dropout)
        _log(f"PET encoder LoRA 삽입 → {n} blocks (all)")
    else:
        _log("PET encoder 완전 freeze")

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
        _log(f"SNP BERT LoRA 삽입 → {n_bert} blocks (all)")
    else:
        _log("SNP encoder BERT 완전 freeze (LoRA 미삽입)")
    # LSTM / projection 은 항상 학습 가능하게 (stage2 와 동일)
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

        tokens:  CLS 제외 patch/gene 토큰 (B, N, D)
        cls:     마지막 hook layer CLS (B, D)
        valid:   (B,) bool — True=모달리티 존재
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
