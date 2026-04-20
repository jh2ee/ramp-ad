# scripts/train_stage1_pretrain.py
# -*- coding: utf-8 -*-
"""
Stage 1 SSL Pretrain 진입점.
- Image: MIM (Masked Image Modeling) — 3D-ViT
- Text: MLM (Masked Language Modeling) — BERT base
- SSL 방식으로 라벨 없이 학습.
"""

import os
import argparse
import torch
from torch.utils.data import DataLoader

from transformers import AutoTokenizer

from adclip.utils.seed import seed_everything
from adclip.utils.logger import setup_logger
from adclip.data.csv_dataset import MultiModalCSVDataset
from adclip.data.transforms import build_monai_transforms
from adclip.data.collate import build_collate_fn

from adclip.models.vit3d import ViT3D
from adclip.models.pretrain_stage1 import MIM3D, MLMWrapper, Stage1PretrainModel
from adclip.models.checkpoints import load_pretrained
from adclip.train.stage1_trainer import Stage1Trainer


def parse_args():
    p = argparse.ArgumentParser(description="Stage 1 SSL Pretrain: MIM (image) + MLM (text)")

    # ---------- 데이터/CSV ----------
    p.add_argument("--csv", type=str, required=True, help="멀티모달 CSV (t1_path, pet_path, snp_path 등)")
    p.add_argument("--t1-col", type=str, default="t1_path")
    p.add_argument("--pet-col", type=str, default="pet_path")
    p.add_argument("--snp-col", type=str, default="snp_path")
    p.add_argument("--label-col", type=str, default="label")

    p.add_argument("--img-size", type=int, nargs=3, default=[96, 96, 96])
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=8)

    # ---------- 런타임 ----------
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--amp", action="store_true", help="mixed precision")
    p.add_argument("--out-dir", type=str, default="./outputs_stage1")
    p.add_argument("--log-dir", type=str, default="./runs_stage1")
    p.add_argument("--save-every", type=int, default=1, help="체크포인트 저장 주기(epoch)")

    # ---------- 학습 ----------
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--grad-clip", type=float, default=1.0)

    # ---------- MIM (image) ----------
    p.add_argument("--mask-ratio", type=float, default=0.75, help="MIM 패치 마스킹 비율")
    p.add_argument("--mim-pet", action="store_true", help="PET에도 MIM 적용 (동일 3D-ViT)")
    p.add_argument("--w-mim", type=float, default=1.0, help="MIM loss 가중치")

    # ---------- MLM (text) ----------
    p.add_argument("--mlm-prob", type=float, default=0.15, help="MLM 마스킹 확률 (BERT 표준)")
    p.add_argument("--w-mlm", type=float, default=1.0, help="MLM loss 가중치")

    # ---------- 모델 (3D-ViT / BERT base) ----------
    p.add_argument("--in-chans", type=int, default=1, help="T1 채널 수")
    p.add_argument("--patch-size", type=int, nargs=3, default=[16, 16, 16])
    p.add_argument("--embed-dim", type=int, default=768)
    p.add_argument("--depth", type=int, default=12)
    p.add_argument("--num-heads", type=int, default=12)
    p.add_argument("--mlp-ratio", type=float, default=4.0)

    p.add_argument("--bert-name", type=str, default="bert-base-uncased")
    p.add_argument("--max-text-len", type=int, default=256)

    # ---------- pretrained 체크포인트 (선택) ----------
    p.add_argument("--t1-ckpt", type=str, default=None)
    p.add_argument("--pet-ckpt", type=str, default=None)
    p.add_argument("--bert-ckpt", type=str, default=None, help="BERT MLM 초기화용 (선택)")

    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    logger = setup_logger(args.log_dir, name="stage1")

    seed_everything(args.seed)

    if args.device == "cuda":
        torch.cuda.set_device(args.gpu)
        device = torch.device("cuda", args.gpu)
    else:
        device = torch.device("cpu")

    # --------- 데이터 ----------
    img_size = tuple(args.img_size)
    xform = build_monai_transforms(img_size)

    ds = MultiModalCSVDataset(
        csv_path=args.csv,
        t1_col=args.t1_col,
        pet_col=args.pet_col,
        snp_col=args.snp_col,
        label_col=args.label_col,
        transform=xform,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.bert_name)
    collate_fn = build_collate_fn(
        tokenizer,
        max_len=args.max_text_len,
        img_size=img_size,
    )

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    # --------- 모델: 3D-ViT + MIM, BERT + MLM ----------
    vit_t1 = ViT3D(
        in_chans=args.in_chans,
        img_size=img_size,
        patch_size=tuple(args.patch_size),
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        mlp_ratio=args.mlp_ratio,
    )
    mim_t1 = MIM3D(vit_t1, embed_dim=args.embed_dim, mask_ratio=args.mask_ratio)

    load_pretrained(vit_t1, args.t1_ckpt, strict=False, key=None)

    mim_pet = None
    if args.mim_pet:
        vit_pet = ViT3D(
            in_chans=1,
            img_size=img_size,
            patch_size=tuple(args.patch_size),
            embed_dim=args.embed_dim,
            depth=args.depth,
            num_heads=args.num_heads,
            mlp_ratio=args.mlp_ratio,
        )
        load_pretrained(vit_pet, args.pet_ckpt, strict=False, key=None)
        mim_pet = MIM3D(vit_pet, embed_dim=args.embed_dim, mask_ratio=args.mask_ratio)

    mlm = MLMWrapper(bert_name=args.bert_name)
    if args.bert_ckpt:
        load_pretrained(mlm.model, args.bert_ckpt, strict=False, key=None)

    model = Stage1PretrainModel(
        mim_t1=mim_t1,
        mim_pet=mim_pet,
        mlm=mlm,
        w_mim=args.w_mim,
        w_mlm=args.w_mlm,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Stage1 모델 파라미터 수: {n_params}")

    optim = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    trainer = Stage1Trainer(
        logger=logger,
        device=device,
        amp=args.amp,
        grad_clip_norm=args.grad_clip,
        mask_ratio=args.mask_ratio,
        mlm_prob=args.mlm_prob,
    )

    # --------- 학습 루프 ----------
    for epoch in range(args.epochs):
        avg_loss = trainer.train_one_epoch(model, loader, optim, epoch)
        logger.info(f"[Stage1][Epoch {epoch}] avg_loss={avg_loss:.4f}")

        if (epoch + 1) % args.save_every == 0 or epoch == 0:
            ckpt = {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optim.state_dict(),
            }
            path = os.path.join(args.out_dir, f"stage1_epoch{epoch + 1:03d}.pt")
            torch.save(ckpt, path)
            logger.info(f"저장: {path}")

    logger.info("Stage 1 pretrain 완료.")


if __name__ == "__main__":
    main()
