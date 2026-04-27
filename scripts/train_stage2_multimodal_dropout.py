# scripts/train_stage2_multimodal_dropout.py
# -*- coding: utf-8 -*-
"""
Stage2 CL + Feature Dropout 학습 스크립트.

MAE reconstruction 대신 encoder CLS features에 dropout을 적용하여
representation을 정규화하는 baseline.

CL+latent MAE와 비교하기 위한 ablation 실험용.

Usage:
  python train_stage2_multimodal_dropout.py \
    --csv data.csv \
    --cls-dropout 0.3 \
    --t1-encoder biomedclip2d \
    --pet-encoder biomedclip2d \
    --snp-pt-path 10gene.pt \
    --snp-dnabert-dir checkpoint-230000 \
    --snp-dnabert-config config.json \
    --snp-lstm-ckpt lstm.pt \
    --epochs 410 --lr 3e-4 --amp --gpu 0
"""

import gc
import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, SubsetRandomSampler
from torch.utils.tensorboard import SummaryWriter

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
from adclip.models.multimodal import MultiModalStage2Model
from adclip.models.checkpoints import load_pretrained
from adclip.utils.lora import replace_linear_with_lora, apply_lora_to_bert_layers, freeze_all_params
from adclip.train.stage2_trainer import Stage2Trainer


# ═══════════════════════════════════════════════════════════════════
# CL + Dropout Model
# ═══════════════════════════════════════════════════════════════════

class DropoutMultiModalModel(MultiModalStage2Model):
    """
    CL + Feature Dropout baseline.

    Encoder CLS features에 dropout을 적용한 후 projection head로 전달.
    MAE reconstruction 없이 dropout만으로 representation을 정규화.

    - Training: CLS(B,D) → Dropout(p) → ProjectionHead → contrastive loss
    - Eval:     CLS(B,D) → ProjectionHead (dropout 비활성)
    """

    def __init__(self, cls_dropout_rate: float = 0.3, **kwargs):
        kwargs["latent_mae"] = None  # no MAE
        super().__init__(**kwargs)
        self.feat_dropout = nn.Dropout(cls_dropout_rate)
        self.cls_dropout_rate = cls_dropout_rate

    def forward(self, batch, **kwargs):
        t1_out = self.t1_encoder(batch["t1"], return_layers=self.hook_layers)
        pet_out = self.pet_encoder(batch["pet"], return_layers=self.hook_layers)
        snp_out = None
        if self.use_snp:
            snp_out = self.snp_encoder(
                batch["snp_input_ids"], batch["snp_attention_mask"],
                return_layers=self.hook_layers,
            )

        feats = {}
        for i, L in enumerate(self.hook_layers):
            feats[f"t1_L{L}"] = self.proj["t1"](self.feat_dropout(t1_out.cls_feats[i]))
            feats[f"pet_L{L}"] = self.proj["pet"](self.feat_dropout(pet_out.cls_feats[i]))
            if self.snp_contrastive and snp_out is not None:
                feats[f"snp_L{L}"] = self.proj["snp"](self.feat_dropout(snp_out.cls_feats[i]))

        # CLS tokens (dropout 미적용 — 평가/시각화용)
        idx_last = len(self.hook_layers) - 1
        cls_list = [t1_out.cls_feats[idx_last], pet_out.cls_feats[idx_last]]
        if self.use_snp and snp_out is not None:
            cls_list.append(snp_out.cls_feats[idx_last])
        cls_tokens = torch.stack(cls_list, dim=1)

        return feats, cls_tokens, None


# ═══════════════════════════════════════════════════════════════════
# Args
# ═══════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        "Stage2 CL + Feature Dropout",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ---------- 데이터/CSV ----------
    p.add_argument("--csv", type=str, required=True)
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
    p.add_argument("--out-dir", type=str, default="./outputs_stage2_dropout")
    p.add_argument("--log-dir", type=str, default="./runs_stage2_dropout")

    # ---------- 모델/학습 ----------
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--grad-clip", type=float, default=1.0)

    p.add_argument("--hook-layers", type=int, nargs="+", default=[6, 9, 12])
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--proj-dim", type=int, default=256)
    p.add_argument("--embed-dim", type=int, default=768)

    # ---------- Feature Dropout (핵심) ----------
    p.add_argument("--cls-dropout", type=float, default=0.3,
                   help="CLS feature dropout rate (projection 전에 적용)")

    # ---------- LoRA ----------
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--lora-dropout", type=float, default=0.1)
    p.add_argument("--lora-target", type=str, default="hook", choices=["hook", "all"])
    p.add_argument("--freeze-encoder", type=str, nargs="+", default=[],
                   choices=["t1", "pet", "snp"])
    p.add_argument("--snp-contrastive", action="store_true")
    p.add_argument("--contrastive-weights", type=float, nargs="+", default=[0.01, 0.05, 0.1])

    # ---------- Encoder spec ----------
    p.add_argument("--t1-encoder", type=str, default="distanceloss3d",
                   choices=["vit3d", "distanceloss3d", "biomedclip2d", "dinov2_2d"])
    p.add_argument("--t1-patch-size", "--t1-encoder-patch-size", dest="t1_patch_size",
                   type=int, nargs=3, default=[14, 14, 14])
    p.add_argument("--t1-apply-transform", action="store_true")
    p.add_argument("--t1-ckpt-which", type=str, default="auto",
                   choices=["auto", "model_T", "model_S"])
    p.add_argument("--pet-encoder", type=str, default="biomedclip2d",
                   choices=["vit3d", "biomedclip2d", "dinov2_2d"])
    p.add_argument("--pet-patch-size", type=int, nargs=3, default=[16, 16, 16])
    p.add_argument("--pet-apply-transform", action="store_true")
    p.add_argument("--biomedclip-model-name", type=str,
                   default="hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
    p.add_argument("--dinov2-model-name", type=str, default="facebook/dinov2-base")
    p.add_argument("--t1-ckpt", type=str, default=None)
    p.add_argument("--pet-ckpt", type=str, default=None)
    p.add_argument("--no-snp", action="store_true")

    # ---------- SNP ----------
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

    # ---------- Warmup / schedule ----------
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--synth-missing-prob", type=float, default=0.3)
    p.add_argument("--synth-missing-warmup-epochs", type=int, default=None)

    # ---------- Visualization / checkpoint ----------
    p.add_argument("--vis-interval", type=int, default=10)
    p.add_argument("--checkpoint-interval", type=int, default=50)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--grad-ckp", action="store_true")

    args = p.parse_args()

    # img size fallback
    args.t1_img_size = tuple(args.t1_img_size) if args.t1_img_size is not None else (126, 126, 126)
    args.pet_img_size = tuple(args.pet_img_size) if args.pet_img_size is not None else (128, 128, 128)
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
        raise ValueError("pt 파일에 gene_order가 없습니다.")
    return [str(g) for g in gene_order]


def _log_config(logger, args):
    import json
    cfg = vars(args).copy()
    for k, v in cfg.items():
        if isinstance(v, tuple):
            cfg[k] = list(v)
    lines = ["=" * 60, "  Stage2 CL+Dropout Configuration", "=" * 60]
    for k, v in sorted(cfg.items()):
        lines.append(f"  {k:<35s} = {v}")
    lines.append("=" * 60)
    logger.info("\n" + "\n".join(lines))


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    logger = setup_logger(args.log_dir, name="stage2_dropout")

    seed_everything(args.seed)
    _log_config(logger, args)

    if args.device == "cuda":
        torch.cuda.set_device(args.gpu)
        device = torch.device("cuda", args.gpu)
    else:
        device = torch.device("cpu")

    logger.info(f"CLS feature dropout rate: {args.cls_dropout}")
    logger.info(
        f"T1 config | img_size={args.t1_img_size}, patch_size={args.t1_patch_size}, "
        f"encoder={args.t1_encoder}"
    )
    logger.info(
        f"PET config | img_size={args.pet_img_size}, patch_size={args.pet_patch_size}, "
        f"encoder={args.pet_encoder}"
    )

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
        t1_col=args.t1_col,
        pet_col=args.pet_col,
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
        ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn,
    )

    full_modal_indices = ds.get_full_modal_indices()
    logger.info(
        f"Full-modal samples: {len(full_modal_indices)}/{len(ds)} "
        f"({100*len(full_modal_indices)/len(ds):.1f}%)"
    )
    warmup_loader = DataLoader(
        ds, batch_size=args.batch_size,
        sampler=SubsetRandomSampler(full_modal_indices),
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
        t1_enc = ImageEncoderViT3D(
            img_size=args.t1_img_size, patch_size=args.t1_patch_size,
        )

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

    # pretrained 로드
    if args.t1_encoder not in ("distanceloss3d", "biomedclip2d", "dinov2_2d"):
        load_pretrained(t1_enc, args.t1_ckpt, strict=False, key=None)
    if args.pet_encoder not in ("biomedclip2d", "dinov2_2d"):
        load_pretrained(pet_enc, args.pet_ckpt, strict=False, key=None)

    if args.grad_ckp:
        t1_enc.enable_grad_checkpointing()
        pet_enc.enable_grad_checkpointing()
        logger.info("Gradient checkpointing 활성화")

    # --------- LoRA 삽입 ----------
    frozen_encs = set(args.freeze_encoder)
    logger.info(f"완전 freeze encoder: {sorted(frozen_encs) if frozen_encs else '없음'}")

    freeze_all_params(t1_enc)
    freeze_all_params(pet_enc)

    if args.lora_target == "all":
        n_blocks = len(t1_enc.vit.blocks)
        lora_layers_1based = list(range(1, n_blocks + 1))
    else:
        lora_layers_1based = list(args.hook_layers)
    lora_indices = [L - 1 for L in lora_layers_1based]
    logger.info(f"LoRA target={args.lora_target} → layers(1-based): {lora_layers_1based}")

    for idx in lora_indices:
        if "t1" not in frozen_encs:
            replace_linear_with_lora(t1_enc.vit.blocks[idx],
                                     r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)
        if "pet" not in frozen_encs:
            replace_linear_with_lora(pet_enc.vit.blocks[idx],
                                     r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)

    if snp_enc is not None:
        freeze_all_params(snp_enc)
        if "snp" not in frozen_encs:
            apply_lora_to_bert_layers(
                snp_enc.model, layers_1based=lora_layers_1based,
                r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout,
            )

    # --------- DropoutMultiModalModel ----------
    model = DropoutMultiModalModel(
        cls_dropout_rate=args.cls_dropout,
        t1_encoder=t1_enc,
        pet_encoder=pet_enc,
        snp_encoder=snp_enc,
        hook_layers=args.hook_layers,
        proj_dim=args.proj_dim,
        temperature=args.temperature,
        snp_contrastive=args.snp_contrastive,
    ).to(device)

    # --------- Optimizer ----------
    params = [p for p in model.parameters() if p.requires_grad]
    logger.info(f"학습 파라미터 수: {sum(p.numel() for p in params):,}")
    optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    tb_dir = os.path.join(args.log_dir, "tb")
    writer = SummaryWriter(log_dir=tb_dir)
    logger.info(f"TensorBoard → {tb_dir}")

    # --------- Trainer (contrastive only) ----------
    trainer = Stage2Trainer(
        logger=logger,
        device=device,
        amp=args.amp,
        grad_clip_norm=args.grad_clip,
        hook_layers=args.hook_layers,
        temperature=args.temperature,
        mask_start=0.50,
        mask_mid=0.75,
        mask_end=0.90,
        warmup_epochs=args.warmup_epochs,
        max_epochs=args.epochs,
        synth_missing_prob=args.synth_missing_prob,
        synth_missing_warmup_epochs=args.synth_missing_warmup_epochs,
        snp_contrastive=args.snp_contrastive,
        contrastive_weights=args.contrastive_weights,
        recon_weight=0.0,
        use_recon=False,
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
        model.load_state_dict(ckpt["model"], strict=False)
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
        save_args = vars(args).copy()
        save_args["no_recon"] = True  # 평가 코드 호환
        save_args["cls_dropout"] = args.cls_dropout
        return {
            "epoch": epoch, "model": model.state_dict(),
            "optim": optim.state_dict(), "scaler": trainer.scaler.state_dict(),
            "best_loss": best_loss, "global_step": trainer.global_step,
            "args": save_args,
        }

    best_ckpt_path = os.path.join(args.out_dir, "best_stage2_dropout.pt")
    latest_ckpt_path = os.path.join(args.out_dir, "latest_stage2_dropout.pt")

    # --------- 학습 루프 ----------
    for epoch in range(start_epoch, args.epochs):
        current_loader = warmup_loader if epoch < args.warmup_epochs else loader
        loss = trainer.train_one_epoch(model, current_loader, optim, epoch)
        logger.info(
            f"{'─'*60}\n"
            f"  Epoch {epoch:>3d}/{args.epochs}  avg_loss={loss:.4f}  "
            f"(CL+Dropout, p={args.cls_dropout})\n"
            f"{'─'*60}"
        )

        if loss < best_loss:
            best_loss = loss
            torch.save(_build_ckpt(epoch), best_ckpt_path)
            logger.info(f"  [best] loss={best_loss:.4f} → {best_ckpt_path}")
            if writer is not None:
                writer.add_scalar("epoch/best_loss", best_loss, epoch)

        is_last = (epoch == args.epochs - 1)
        if args.checkpoint_interval > 0 and ((epoch + 1) % args.checkpoint_interval == 0 or is_last):
            ckpt_path = os.path.join(args.out_dir, f"stage2_dropout_epoch{epoch:03d}.pt")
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
