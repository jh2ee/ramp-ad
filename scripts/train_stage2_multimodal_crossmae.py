# scripts/train_stage2_multimodal_crossmae.py
# -*- coding: utf-8 -*-
"""
Stage 2 Cross-Modal MAE Training
==================================

LatentMAE의 shared encoder + PatchFeatureMAE의 separate decoder 결합.

구조:
  Backbone Encoder (별도) → [T1; PET; SNP] concat
    → Shared Fusion Encoder (cross-modal self-attention)
    → Split → T1 Decoder / PET Decoder / SNP Linear
    → 복원

Warmup 전략:
  - warmup 동안: shared encoder에 block-diagonal attention mask 적용
    → 각 모달리티는 자기 자신의 토큰에만 attend (intra-modal only)
    → decoder가 자체 reconstruction 능력 확보
  - warmup 이후: attention mask 제거 → 전체 cross-modal attention
    → missing T1을 PET+SNP attention으로 복원 가능

기존 LatentMAE 스크립트(train_stage2_multimodal.py)와 동일 옵션.
--mae-dec-heads, --mae-dec-mlp-ratio, --shared-decoder 옵션 추가.

Usage:
  python train_stage2_multimodal_crossmae.py \\
    --csv train.csv --recon-branch patch \\
    --snp-pt-path snp.pt --snp-lstm-ckpt lstm.pt \\
    --snp-dnabert-dir dnabert/ --snp-dnabert-config config/ \\
    --t1-encoder biomedclip2d --pet-encoder biomedclip2d \\
    --mae-enc-depth 4 --mae-dec-depth 2 \\
    ...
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
    TextEncoderDNABERTLSTM,
    ImageEncoderBioMedCLIP2D,
    ImageEncoderDINOv2_2D,
)
from adclip.models.cross_modal_mae import CrossModalPatchMAE
from adclip.models.multimodal import MultiModalStage2Model
from adclip.models.checkpoints import load_pretrained
from adclip.utils.lora import replace_linear_with_lora, apply_lora_to_bert_layers, freeze_all_params
from adclip.train.stage2_trainer import Stage2Trainer, dimwise_recon_loss, patch_feature_recon_loss
from adclip.utils.losses import asymmetric_info_nce_loss


def parse_args():
    p = argparse.ArgumentParser(
        "Stage2 Cross-Modal MAE Training",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ---------- 데이터/CSV ----------
    p.add_argument("--csv", type=str, required=True)
    p.add_argument("--val-csv", type=str, default=None, help="검증 CSV")
    p.add_argument("--test-csv", type=str, default=None, help="테스트 CSV")
    p.add_argument("--t1-col", type=str, default="t1_path")
    p.add_argument("--pet-col", type=str, default="pet_path")
    p.add_argument("--snp-col", type=str, default="snp")
    p.add_argument("--label-col", type=str, default="label")
    p.add_argument("--snp-pt-path", type=str, default=None)
    p.add_argument("--snp-gene-list", type=str, default="")

    p.add_argument("--img-size", type=int, nargs=3, default=None)
    p.add_argument("--t1-img-size", type=int, nargs=3, default=None)
    p.add_argument("--pet-img-size", type=int, nargs=3, default=None)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--num-workers", type=int, default=8)

    # ---------- 런타임 ----------
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--out-dir", type=str, default="./outputs_stage2_crossmae")
    p.add_argument("--log-dir", type=str, default="./runs_stage2_crossmae")

    # ---------- 학습 ----------
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--grad-clip", type=float, default=1.0)

    # ---------- 모델/SSL ----------
    p.add_argument("--hook-layers", type=int, nargs="+", default=[6, 9, 12])
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--proj-dim", type=int, default=256)
    p.add_argument("--embed-dim", type=int, default=768)

    # CrossModalPatchMAE — shared encoder
    p.add_argument("--mae-depth", type=int, default=4,
                   help="[fallback] enc/dec depth 미지정 시 사용")
    p.add_argument("--mae-enc-depth", type=int, default=None,
                   help="Shared encoder depth")
    p.add_argument("--mae-dec-depth", type=int, default=None,
                   help="Per-modality decoder depth (기본: mae-depth)")
    p.add_argument("--mae-heads", type=int, default=8,
                   help="Shared encoder attention heads")
    p.add_argument("--mae-dec-heads", type=int, default=None,
                   help="Decoder attention heads (미지정 시 mae-heads)")
    p.add_argument("--mae-dec-mlp-ratio", type=float, default=None,
                   help="Decoder FFN expansion ratio (미지정 시 4.0)")
    p.add_argument("--shared-decoder", action="store_true",
                   help="T1/PET 동일 decoder 사용 (ablation)")

    # masking / synth missing
    p.add_argument("--latent-mask-ratio", type=float, default=0.3)
    p.add_argument("--synth-missing-prob", type=float, default=0.3)
    p.add_argument("--synth-missing-warmup-epochs", type=int, default=None)

    # LoRA
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--lora-dropout", type=float, default=0.1)
    p.add_argument("--lora-target", type=str, default="hook", choices=["hook", "all"])
    p.add_argument("--freeze-encoder", type=str, nargs="+", default=[], choices=["t1", "pet", "snp"])
    p.add_argument("--snp-contrastive", action="store_true")

    p.add_argument("--contrastive-weights", type=float, nargs="+", default=[0.01, 0.05, 0.1])
    p.add_argument("--recon-weight", type=float, default=1.0)
    p.add_argument("--no-recon", action="store_true")
    p.add_argument("--no-snp", action="store_true",
                   help="SNP modality 완전 제거. 2-modality(T1+PET) 모델로 학습.")

    # SupCon (optional)
    p.add_argument("--supcon-weight", type=float, default=0.0,
                   help="SupCon loss 가중치. 0이면 비활성화.")
    p.add_argument("--supcon-mode", type=str, default="add", choices=["add", "replace"])
    p.add_argument("--supcon-temperature", type=float, default=None,
                   help="SupCon 전용 temperature. 미지정 시 --temperature 사용")

    # Loss weighting
    p.add_argument("--loss-weighting", type=str, default="fixed",
                   choices=["fixed", "kendall", "softplus"])
    p.add_argument("--softplus-reg", type=float, default=0.01)
    p.add_argument("--patience", type=int, default=10,
                   help="Early stopping patience (val-csv 미지정 시 비활성)")

    # Encoder / Checkpoint
    p.add_argument("--t1-ckpt", type=str, default=None)
    p.add_argument("--pet-ckpt", type=str, default=None)
    p.add_argument("--t1-encoder", type=str, default="distanceloss3d",
                   choices=["vit3d", "distanceloss3d", "biomedclip2d", "dinov2_2d"])
    p.add_argument("--t1-patch-size", "--t1-encoder-patch-size", dest="t1_patch_size",
                   type=int, nargs=3, default=[14, 14, 14])
    p.add_argument("--t1-apply-transform", action="store_true")
    p.add_argument("--t1-ckpt-which", type=str, default="auto", choices=["auto", "model_T", "model_S"])
    p.add_argument("--pet-encoder", type=str, default="biomedclip2d",
                   choices=["vit3d", "biomedclip2d", "dinov2_2d"])
    p.add_argument("--pet-patch-size", type=int, nargs=3, default=[16, 16, 16])
    p.add_argument("--pet-apply-transform", action="store_true")
    p.add_argument("--biomedclip-model-name", type=str,
                   default="hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
    p.add_argument("--dinov2-model-name", type=str, default="facebook/dinov2-base")

    # SNP
    p.add_argument("--snp-max-gene-len", type=int, default=128)
    p.add_argument("--snp-gene-chunk", type=int, default=32)
    p.add_argument("--snp-lstm-hidden-dim", type=int, default=120)
    p.add_argument("--snp-lstm-num-layers", type=int, default=1)
    p.add_argument("--snp-lstm-dropout", type=float, default=0.5)
    p.add_argument("--snp-lstm-ckpt", type=str, default=None)
    p.add_argument("--snp-dnabert-dir", type=str, default=None)
    p.add_argument("--snp-dnabert-config", type=str, default=None)
    p.add_argument("--snp-from-tf", action="store_true")
    p.add_argument("--snp-freeze-bert", action="store_true")

    # mask schedule
    p.add_argument("--mask-start", type=float, default=0.50)
    p.add_argument("--mask-mid", type=float, default=0.75)
    p.add_argument("--mask-end", type=float, default=0.90)
    p.add_argument("--warmup-epochs", type=int, default=5)

    # recon branch
    p.add_argument("--recon-branch", type=str, default="patch",
                   choices=["cls", "patch", "slice", "raw"],
                   help="cls: CLS dim-wise. patch: averaged patch token-wise. "
                        "slice: per-slice token-wise. raw: per-slice raw pixel 복원.")

    # checkpoint / vis
    p.add_argument("--checkpoint-interval", type=int, default=50)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--vis-interval", type=int, default=10)
    p.add_argument("--grad-ckp", action="store_true")

    args = p.parse_args()

    args.t1_img_size = tuple(args.t1_img_size) if args.t1_img_size else (126, 126, 126)
    args.pet_img_size = tuple(args.pet_img_size) if args.pet_img_size else (128, 128, 128)
    args.t1_patch_size = tuple(args.t1_patch_size)
    args.pet_patch_size = tuple(args.pet_patch_size)

    if len(args.contrastive_weights) != len(args.hook_layers):
        raise ValueError(
            f"--contrastive-weights 길이({len(args.contrastive_weights)})가 "
            f"--hook-layers 길이({len(args.hook_layers)})와 다릅니다."
        )

    if not args.no_snp:
        for arg_name in ("snp_pt_path", "snp_lstm_ckpt", "snp_dnabert_dir", "snp_dnabert_config"):
            if getattr(args, arg_name) is None:
                raise ValueError(f"--{arg_name.replace('_', '-')} is required (or use --no-snp)")

    return args


def _parse_gene_list(arg):
    if arg is None:
        return []
    return [g.strip() for g in str(arg).split(",") if g.strip()]


def _resolve_gene_list(snp_gene_list_arg, snp_pt_path):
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


def _log_config(logger, args):
    cfg = vars(args).copy()
    for k, v in cfg.items():
        if isinstance(v, tuple):
            cfg[k] = list(v)
    lines = ["=" * 60, "  Stage2 Cross-Modal MAE Configuration", "=" * 60]
    for k, v in sorted(cfg.items()):
        lines.append(f"  {k:<35s} = {v}")
    lines.append("=" * 60)
    logger.info("\n" + "\n".join(lines))


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    logger = setup_logger(args.log_dir, name="stage2_crossmae")

    seed_everything(args.seed)
    _log_config(logger, args)

    if args.device == "cuda":
        torch.cuda.set_device(args.gpu)
        device = torch.device("cuda", args.gpu)
    else:
        device = torch.device("cpu")

    logger.info(f"T1 config | img_size={args.t1_img_size}, encoder={args.t1_encoder}")
    logger.info(f"PET config | img_size={args.pet_img_size}, encoder={args.pet_encoder}")

    # --------- 데이터 로더 ----------
    xform = build_monai_transforms(
        t1_img_size=args.t1_img_size,
        pet_img_size=args.pet_img_size,
        apply_t1_transform=args.t1_apply_transform,
        apply_pet_transform=args.pet_apply_transform,
    )

    snp_gene_list = [] if args.no_snp else _resolve_gene_list(args.snp_gene_list, args.snp_pt_path)

    ds = MultiModalCSVDataset(
        csv_path=args.csv,
        t1_col=args.t1_col, pet_col=args.pet_col,
        snp_col=None if args.no_snp else args.snp_col,
        label_col=args.label_col,
        snp_pt_path=None if args.no_snp else args.snp_pt_path,
        snp_gene_list=snp_gene_list,
        transform=xform,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.snp_dnabert_dir) if not args.no_snp else None
    collate_fn = build_collate_fn(
        tokenizer,
        max_gene_len=args.snp_max_gene_len,
        t1_img_size=args.t1_img_size,
        pet_img_size=args.pet_img_size,
        num_genes=len(snp_gene_list),
    )

    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
        num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn,
    )

    full_modal_indices = ds.get_imaging_full_indices() if args.no_snp else ds.get_full_modal_indices()
    logger.info(
        f"Full-modal samples: {len(full_modal_indices)}/{len(ds)} "
        f"({100 * len(full_modal_indices) / len(ds):.1f}%)"
    )
    warmup_loader = DataLoader(
        ds, batch_size=args.batch_size,
        sampler=SubsetRandomSampler(full_modal_indices), drop_last=True,
        num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn,
    )

    # --------- 모델 구성 ----------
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
            num_genes=len(snp_gene_list),
        )

    if args.t1_encoder not in ("distanceloss3d", "biomedclip2d", "dinov2_2d"):
        load_pretrained(t1_enc, args.t1_ckpt, strict=False, key=None)
    if args.pet_encoder not in ("biomedclip2d", "dinov2_2d"):
        load_pretrained(pet_enc, args.pet_ckpt, strict=False, key=None)

    if args.grad_ckp:
        t1_enc.enable_grad_checkpointing()
        pet_enc.enable_grad_checkpointing()
        logger.info("Gradient checkpointing 활성화")

    # --------- LoRA ----------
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
            replace_linear_with_lora(t1_enc.vit.blocks[idx], r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)
        if "pet" not in frozen_encs:
            replace_linear_with_lora(pet_enc.vit.blocks[idx], r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)

    if snp_enc is not None:
        freeze_all_params(snp_enc)
        if "snp" not in frozen_encs:
            apply_lora_to_bert_layers(
                snp_enc.model, layers_1based=lora_layers_1based,
                r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout,
            )

    # --------- CrossModalPatchMAE / RawPixelMAE ----------
    cross_mae = None
    raw_pixel_mae = None
    if not args.no_recon:
        if args.recon_branch == "raw":
            from adclip.models.raw_pixel_mae import RawPixelMAE
            def _get_2d_ps(enc):
                if hasattr(enc, 'vit') and hasattr(enc.vit, 'patch_embed'):
                    ps = enc.vit.patch_embed.patch_size
                    return ps[0] if isinstance(ps, (tuple, list)) else int(ps)
                if hasattr(enc, 'patch_size_2d'):
                    return int(enc.patch_size_2d)
                raise ValueError(f"Cannot determine 2D patch size from {type(enc).__name__}")
            raw_pixel_mae = RawPixelMAE(
                dim=args.embed_dim, t1_patch_size=_get_2d_ps(t1_enc),
                pet_patch_size=_get_2d_ps(pet_enc), in_chans=1,
            )
            logger.info("RawPixelMAE 생성 (raw pixel reconstruction)")
        else:
            cross_mae = CrossModalPatchMAE(
                dim=args.embed_dim,
                enc_depth=args.mae_enc_depth or args.mae_depth,
                dec_depth=args.mae_dec_depth or args.mae_depth,
                heads=args.mae_heads,
                num_modalities=2 if args.no_snp else 3,
                dec_heads=args.mae_dec_heads,
                dec_mlp_ratio=args.mae_dec_mlp_ratio,
                shared_decoder=args.shared_decoder,
            )
            logger.info(
                f"CrossModalPatchMAE | enc_depth={args.mae_enc_depth or args.mae_depth}  "
                f"dec_depth={args.mae_dec_depth or args.mae_depth}  "
                f"heads={args.mae_heads}  shared_dec={args.shared_decoder}"
            )
    else:
        logger.info("--no-recon 모드: contrastive만 학습")

    model = MultiModalStage2Model(
        t1_encoder=t1_enc, pet_encoder=pet_enc, snp_encoder=snp_enc,
        hook_layers=args.hook_layers, proj_dim=args.proj_dim,
        temperature=args.temperature,
        cross_modal_mae=cross_mae,
        raw_pixel_mae=raw_pixel_mae,
        snp_contrastive=args.snp_contrastive,
    ).to(device)

    # --------- Optimizer ----------
    params = [p for p in model.parameters() if p.requires_grad]
    logger.info(f"학습 파라미터 수: {sum(p.numel() for p in params):,}")

    optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    tb_dir = os.path.join(args.log_dir, "tb")
    writer = SummaryWriter(log_dir=tb_dir)
    logger.info(f"TensorBoard → {tb_dir}")

    trainer = Stage2Trainer(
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
        use_recon=not args.no_recon,
        vis_interval=args.vis_interval,
        writer=writer,
    )
    trainer.use_snp = not args.no_snp

    # --------- Resume ----------
    start_epoch = 0
    best_loss = float("inf")
    if args.resume:
        if not os.path.isfile(args.resume):
            raise FileNotFoundError(f"--resume 파일 없음: {args.resume}")
        ckpt = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        optim.load_state_dict(ckpt["optim"])
        if "scaler" in ckpt:
            trainer.scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        best_loss = ckpt.get("best_loss", float("inf"))
        trainer.global_step = ckpt.get("global_step", start_epoch * len(loader))
        logger.info(
            f"[resume] epoch {ckpt['epoch']} → start_epoch={start_epoch}, "
            f"best_loss={best_loss:.4f}"
        )
        del ckpt; gc.collect(); torch.cuda.empty_cache()

    def _build_ckpt(epoch):
        return {
            "epoch": epoch, "model": model.state_dict(),
            "optim": optim.state_dict(), "scaler": trainer.scaler.state_dict(),
            "best_loss": best_loss, "global_step": trainer.global_step,
            "args": vars(args),
        }

    best_ckpt_path = os.path.join(args.out_dir, "best_stage2_crossmae.pt")
    latest_ckpt_path = os.path.join(args.out_dir, "latest_stage2_crossmae.pt")

    # --------- 학습 루프 ----------
    for epoch in range(start_epoch, args.epochs):
        current_loader = warmup_loader if epoch < args.warmup_epochs else loader

        # ★ 핵심: warmup 동안 cross-modal attention 차단
        trainer.cross_modal = (epoch >= args.warmup_epochs)
        if epoch == args.warmup_epochs:
            logger.info("★ Cross-modal attention 활성화 (warmup 종료)")

        loss = trainer.train_one_epoch(model, current_loader, optim, epoch)
        logger.info(
            f"{'─' * 60}\n"
            f"  Epoch {epoch:>3d}/{args.epochs}  avg_loss={loss:.4f}  "
            f"cross_modal={'ON' if trainer.cross_modal else 'OFF'}\n"
            f"{'─' * 60}"
        )

        if writer is not None:
            writer.add_scalar("epoch/cross_modal", float(trainer.cross_modal), epoch)

        if loss < best_loss:
            best_loss = loss
            torch.save(_build_ckpt(epoch), best_ckpt_path)
            logger.info(f"  [best] loss={best_loss:.4f} → {best_ckpt_path}")
            if writer is not None:
                writer.add_scalar("epoch/best_loss", best_loss, epoch)

        is_last = (epoch == args.epochs - 1)
        if args.checkpoint_interval > 0 and ((epoch + 1) % args.checkpoint_interval == 0 or is_last):
            ckpt_path = os.path.join(args.out_dir, f"stage2_crossmae_epoch{epoch:03d}.pt")
            torch.save(_build_ckpt(epoch), ckpt_path)
            logger.info(f"  ckpt → {ckpt_path}")

        torch.save(_build_ckpt(epoch), latest_ckpt_path)

        if args.vis_interval > 0 and (epoch % args.vis_interval == 0 or is_last):
            trainer.visualize_epoch(model, loader, epoch, out_dir=args.out_dir)
            gc.collect(); torch.cuda.empty_cache()

        gc.collect(); torch.cuda.empty_cache()
        writer.flush()

    writer.close()


if __name__ == "__main__":
    main()
