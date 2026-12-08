# scripts/train_stage2_multimodal.py
# -*- coding: utf-8 -*-

import gc
import os
import argparse
import torch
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
from adclip.models.latent_mae import LatentMAE
from adclip.models.multimodal import MultiModalStage2Model
from adclip.models.checkpoints import load_pretrained
from adclip.utils.lora import replace_linear_with_lora, apply_lora_to_bert_layers, freeze_all_params
from adclip.train.stage2_trainer import Stage2Trainer

def parse_args():
    p = argparse.ArgumentParser()

    # ---------- 데이터/CSV ----------
    p.add_argument("--csv", type=str, required=True)
    p.add_argument("--t1-col", type=str, default="t1_path")
    p.add_argument("--pet-col", type=str, default="pet_path")
    p.add_argument("--snp-col", type=str, default="snp")
    p.add_argument("--label-col", type=str, default="label")
    p.add_argument("--snp-pt-path", type=str, default=None,
                   help="subject id 기반 SNP 정보를 담은 .pt 파일 경로 (--no-snp 시 불필요)")
    p.add_argument("--snp-gene-list", type=str, default="",
                   help="임베딩할 gene 이름 목록(콤마 구분). 비우면 pt의 gene_order 전체 사용")

    # legacy 공통 size (미지정 시 modality별 기본값/개별값 사용)
    p.add_argument("--img-size", type=int, nargs=3, default=None,
                   help="[deprecated] T1/PET 공통 img size. --t1-img-size, --pet-img-size 미지정 시 fallback")
    p.add_argument("--t1-img-size", type=int, nargs=3, default=None,
                   help="T1 encoder 입력 img size")
    p.add_argument("--pet-img-size", type=int, nargs=3, default=None,
                   help="PET encoder 입력 img size")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--num-workers", type=int, default=8)

    # ---------- 런타임 ----------
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--out-dir", type=str, default="./outputs_stage2")
    p.add_argument("--log-dir", type=str, default="./runs_stage2")

    # ---------- 모델/학습 ----------
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--grad-clip", type=float, default=1.0)

    p.add_argument("--hook-layers", type=int, nargs="+", default=[6,9,12])
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--proj-dim", type=int, default=256)
    p.add_argument("--embed-dim", type=int, default=768,
                   help="Encoder output embedding dimension (ViT hidden size)")
    p.add_argument("--mae-depth", type=int, default=4,
                   help="[deprecated → --mae-enc-depth/--mae-dec-depth] 미지정 시 fallback")
    p.add_argument("--mae-enc-depth", type=int, default=None,
                   help="LatentMAE encoder depth. 미지정 시 --mae-depth 사용")
    p.add_argument("--mae-dec-depth", type=int, default=None,
                   help="LatentMAE decoder depth. 미지정 시 --mae-depth 사용")
    p.add_argument("--mae-heads", type=int, default=8, help="LatentMAE attention heads")

    # latent-MAE 마스킹 / synth missing
    p.add_argument("--latent-mask-ratio", type=float, default=0.3)
    p.add_argument("--synth-missing-prob", type=float, default=0.3)
    p.add_argument("--synth-missing-warmup-epochs", type=int, default=None,
                   help="synth missing 시작 epoch. None이면 warmup-epochs와 동일.")

    # LoRA
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--lora-dropout", type=float, default=0.1)
    p.add_argument("--lora-target", type=str, default="hook", choices=["hook", "all"],
                   help="LoRA 삽입 범위: 'hook'=hook-layers만 (기본), 'all'=전체 12개 블록")

    # Encoder freeze (LoRA 삽입도 생략)
    p.add_argument("--freeze-encoder", type=str, nargs="+", default=[],
                   metavar="ENCODER",
                   choices=["t1", "pet", "snp"],
                   help="완전 freeze할 encoder (LoRA 삽입 생략). 예: --freeze-encoder t1 snp")

    # SNP contrastive
    p.add_argument("--snp-contrastive", action="store_true",
                   help="SNP encoder에 projection head + LoRA를 붙여 contrastive pair(T1-SNP, PET-SNP)에 포함")

    # 레이어별 contrastive loss 가중치 (hook-layers 순서에 대응)
    p.add_argument("--contrastive-weights", type=float, nargs="+", default=[0.01, 0.05, 0.1],
                   help="hook-layers 순서에 대응하는 contrastive loss 가중치 (기본: 0.01 0.05 0.1)")

    # reconstruction loss 가중치: total = c_loss + recon_weight * r_loss
    # r_loss(MSE, ~1-3) >> c_loss(InfoNCE weighted, ~0.2) 스케일 불균형 보정용
    p.add_argument("--recon-weight", type=float, default=1.0,
                   help="recon loss 가중치. r_loss 스케일이 c_loss보다 크면 0.1~0.5로 낮출 것 (기본: 1.0)")
    p.add_argument("--no-recon", action="store_true",
                   help="LatentMAE reconstruction 모듈을 생성하지 않고 contrastive loss만 사용")
    p.add_argument("--detach-recon-target", action="store_true",
                   help="LatentMAE / CrossModalPatchMAE에서 reconstruction target에 stop-gradient 적용. "
                        "encoder gradient는 decoder input 경로로 유지되며, representation collapse 방지. "
                        "RawPixelMAE / PatchFeatureMAE는 이미 detach되어 있어 영향 없음. 기본 False(기존 동작).")
    p.add_argument("--no-snp", action="store_true",
                   help="SNP modality 완전 제거. 2-modality(T1+PET) 모델로 학습. SNP 관련 인자 불필요.")

    # pretrained ckpt / encoder spec
    p.add_argument("--t1-ckpt", type=str, default=None)
    p.add_argument("--pet-ckpt", type=str, default=None)
    p.add_argument("--t1-encoder", type=str, default="distanceloss3d", choices=["vit3d", "distanceloss3d", "biomedclip2d", "dinov2_2d"])
    p.add_argument(
        "--t1-patch-size", "--t1-encoder-patch-size",
        dest="t1_patch_size",
        type=int,
        nargs=3,
        default=[14, 14, 14],
        help="T1 encoder patch size. distanceloss3d 사용 시 pretrain과 동일하게 맞추는 것을 권장",
    )
    p.add_argument(
        "--t1-apply-transform",
        action="store_true",
        help="T1 modality에 orientation/resize/intensity transform 적용",
    )
    p.add_argument(
        "--t1-ckpt-which",
        type=str,
        default="auto",
        choices=["auto", "model_T", "model_S"],
        help="distanceloss.py ckpt에 model_T/model_S가 있을 때 어느 쪽 backbone을 쓸지 선택",
    )
    p.add_argument("--pet-encoder", type=str, default="biomedclip2d", choices=["vit3d", "biomedclip2d", "dinov2_2d"])
    p.add_argument(
        "--pet-patch-size",
        type=int,
        nargs=3,
        default=[16, 16, 16],
        help="PET encoder patch size. vit3d일 때 사용",
    )
    p.add_argument(
        "--pet-apply-transform",
        action="store_true",
        help="PET modality에 orientation/resize/intensity transform 적용",
    )
    p.add_argument("--biomedclip-model-name", type=str, default="hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
    p.add_argument("--dinov2-model-name", type=str, default="facebook/dinov2-base",
                   help="DINOv2 HuggingFace model name (dinov2_2d encoder 사용 시)")

    # SNP(DNABERT+LSTM): ipynb 원본 로딩 방식만 사용
    p.add_argument("--snp-max-gene-len", type=int, default=128,
                   help="gene 하나당 최대 token 길이 (per-gene tokenization)")
    p.add_argument("--snp-gene-chunk", type=int, default=32,
                   help="BERT 청크 처리 단위 (gene 수). OOM 발생 시 줄일 것.")
    p.add_argument("--snp-lstm-hidden-dim", type=int, default=120)
    p.add_argument("--snp-lstm-num-layers", type=int, default=1)
    p.add_argument("--snp-lstm-dropout", type=float, default=0.5)
    p.add_argument("--snp-lstm-ckpt", type=str, default=None,
                   help="노트북 SentimentNet LSTM state_dict(.pt) 경로 (--no-snp 시 불필요)")
    p.add_argument("--snp-dnabert-dir", type=str, default=None,
                   help="ipynb의 dir_to_pretrained_model(checkpoint-230000) 경로 (--no-snp 시 불필요)")
    p.add_argument("--snp-dnabert-config", type=str, default=None,
                   help="ipynb의 BertConfig.from_pretrained 경로 (--no-snp 시 불필요)")
    p.add_argument("--snp-from-tf", action="store_true",
                   help="DNABERT 체크포인트가 TF 형식일 때 사용")
    p.add_argument("--snp-freeze-bert", action="store_true",
                   help="dnabert_lstm 사용 시 BERT trunk를 고정")

    # mask schedule
    p.add_argument("--mask-start", type=float, default=0.50)   # 초기 dim-wise masking
    p.add_argument("--mask-mid", type=float, default=0.75)     # warmup 끝날 때
    p.add_argument("--mask-end", type=float, default=0.90)     # 이후 최종
    p.add_argument("--warmup-epochs", type=int, default=5)     # warmup 끝나면 synth full masking 포함

    # visualization 주기 (0이면 비활성화)
    p.add_argument("--vis-interval", type=int, default=10,
                   help="visualize_epoch 호출 주기 (epoch). 0이면 비활성화.")

    # 체크포인트 저장 주기 / 이어 학습
    p.add_argument("--checkpoint-interval", type=int, default=50,
                   help="체크포인트 저장 주기 (epoch). 마지막 epoch은 항상 저장됨.")
    p.add_argument("--resume", type=str, default=None,
                   help="이어 학습할 stage2 체크포인트 경로. epoch/model/optim 상태를 복원한 뒤 다음 epoch부터 재개.")

    # Gradient checkpointing (메모리 절약, 속도 ~20-30% 저하)
    p.add_argument("--grad-ckp", action="store_true",
                   help="T1/PET encoder block에 gradient checkpointing 적용. OOM 발생 시 사용.")

    # reconstruction branch: CLS → dimension-wise masking, patch → token-wise masking (자동 결정)
    p.add_argument(
        "--recon-branch",
        type=str,
        default="patch",
        choices=["cls", "patch", "slice", "raw"],
        help="cls: CLS 3개 dimension-wise 복원. patch: averaged patch+SNP token-wise 복원. "
             "slice: per-slice(B*D) patch token-wise 복원. "
             "raw: per-slice raw pixel patch 복원 (2D encoder 전용).",
    )

    args = p.parse_args()

    # legacy/common img size fallback
    common_img_size = tuple(args.img_size) if args.img_size is not None else (96, 96, 96)
    args.t1_img_size = tuple(args.t1_img_size) if args.t1_img_size is not None else (126, 126, 126)
    args.pet_img_size = tuple(args.pet_img_size) if args.pet_img_size is not None else (128, 128, 128)
    args.t1_patch_size = tuple(args.t1_patch_size)
    args.pet_patch_size = tuple(args.pet_patch_size)

    if len(args.contrastive_weights) != len(args.hook_layers):
        raise ValueError(
            f"--contrastive-weights 길이({len(args.contrastive_weights)})가 --hook-layers 길이({len(args.hook_layers)})와 다릅니다."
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
    """snp_gene_list_arg가 비어 있으면 snp_pt_path의 gene_order에서 읽어 반환."""
    gene_list = _parse_gene_list(snp_gene_list_arg)
    if gene_list:
        return gene_list
    if not snp_pt_path or not os.path.isfile(snp_pt_path):
        raise ValueError(
            "--snp-gene-list가 비어 있고 --snp-pt-path도 없습니다. 둘 중 하나는 반드시 지정하세요."
        )
    obj = torch.load(snp_pt_path, map_location="cpu")
    gene_order = obj.get("gene_order", [])
    if not gene_order:
        raise ValueError(
            "--snp-gene-list가 비어 있고 pt 파일에 gene_order도 없습니다."
        )
    return [str(g) for g in gene_order]

def _log_config(logger, args):
    """학습 시작 시 모든 설정을 로그에 기록."""
    import json
    cfg = vars(args).copy()
    # tuple을 list로 변환 (json 직렬화)
    for k, v in cfg.items():
        if isinstance(v, tuple):
            cfg[k] = list(v)
    lines = ["=" * 60, "  Stage2 Training Configuration", "=" * 60]
    for k, v in sorted(cfg.items()):
        lines.append(f"  {k:<35s} = {v}")
    lines.append("=" * 60)
    logger.info("\n" + "\n".join(lines))


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    logger = setup_logger(args.log_dir, name="stage2")

    seed_everything(args.seed)

    # --------- Config 로깅 ----------
    _log_config(logger, args)

    if args.device == "cuda":
        torch.cuda.set_device(args.gpu)
        device = torch.device("cuda", args.gpu)
    else:
        device = torch.device("cpu")

    logger.info(
        f"T1 config | img_size={args.t1_img_size}, patch_size={args.t1_patch_size}, apply_transform={args.t1_apply_transform}, encoder={args.t1_encoder}"
    )
    logger.info(
        f"PET config | img_size={args.pet_img_size}, patch_size={args.pet_patch_size}, apply_transform={args.pet_apply_transform}, encoder={args.pet_encoder}"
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
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    # warmup 전용 DataLoader: full-modal 샘플만 포함 (batch 내 missing 없음 보장)
    full_modal_indices = ds.get_imaging_full_indices() if args.no_snp else ds.get_full_modal_indices()
    logger.info(
        f"Full-modal samples: {len(full_modal_indices)}/{len(ds)} "
        f"({100*len(full_modal_indices)/len(ds):.1f}%)  "
        f"→ warmup loader steps/epoch ≈ {len(full_modal_indices)//args.batch_size}"
    )
    warmup_loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        sampler=SubsetRandomSampler(full_modal_indices),
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    # --------- 모델 구성 ----------
    if args.t1_encoder == "distanceloss3d":
        t1_enc = ImageEncoderDistanceLoss3D(
            img_size=args.t1_img_size,
            patch_size=args.t1_patch_size,
            ckpt_path=args.t1_ckpt,
            ckpt_which=args.t1_ckpt_which,
        )
    elif args.t1_encoder == "biomedclip2d":
        t1_enc = ImageEncoderBioMedCLIP2D(
            img_size=args.t1_img_size,
            model_name=args.biomedclip_model_name,
            ckpt_path=args.t1_ckpt,
            in_chans=1,
        )
    elif args.t1_encoder == "dinov2_2d":
        t1_enc = ImageEncoderDINOv2_2D(
            img_size=args.t1_img_size,
            model_name=args.dinov2_model_name,
            ckpt_path=args.t1_ckpt,
            in_chans=1,
        )
    else:
        t1_enc = ImageEncoderViT3D(
            img_size=args.t1_img_size,
            patch_size=args.t1_patch_size,
        )

    if args.pet_encoder == "biomedclip2d":
        pet_enc = ImageEncoderBioMedCLIP2D(
            img_size=args.pet_img_size,
            model_name=args.biomedclip_model_name,
            ckpt_path=args.pet_ckpt,
            in_chans=1,
        )
    elif args.pet_encoder == "dinov2_2d":
        pet_enc = ImageEncoderDINOv2_2D(
            img_size=args.pet_img_size,
            model_name=args.dinov2_model_name,
            ckpt_path=args.pet_ckpt,
            in_chans=1,
        )
    else:
        pet_enc = ImageEncoderViT3D(
            img_size=args.pet_img_size,
            patch_size=args.pet_patch_size,
            in_chans=1,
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

    # pretrained 로드 (biomedclip2d/dinov2_2d는 ctor에서 ckpt를 로드하므로 건너뜀)
    if args.t1_encoder not in ("distanceloss3d", "biomedclip2d", "dinov2_2d"):
        load_pretrained(t1_enc, args.t1_ckpt, strict=False, key=None)
    if args.pet_encoder not in ("biomedclip2d", "dinov2_2d"):
        load_pretrained(pet_enc, args.pet_ckpt, strict=False, key=None)

    # Gradient checkpointing (OOM 방지용)
    if args.grad_ckp:
        t1_enc.enable_grad_checkpointing()
        pet_enc.enable_grad_checkpointing()
        logger.info("Gradient checkpointing 활성화 (T1, PET encoder blocks)")

    # --------- Stage2: LoRA 삽입 ----------
    frozen_encs = set(args.freeze_encoder)
    logger.info(f"완전 freeze encoder: {sorted(frozen_encs) if frozen_encs else '없음'}")

    freeze_all_params(t1_enc)
    freeze_all_params(pet_enc)

    # LoRA 삽입 대상 결정: hook-layers만 or 전체 블록
    if args.lora_target == "all":
        n_blocks = len(t1_enc.vit.blocks)
        lora_layers_1based = list(range(1, n_blocks + 1))
    else:
        lora_layers_1based = list(args.hook_layers)
    lora_indices = [L - 1 for L in lora_layers_1based]  # 0-based
    logger.info(f"LoRA target={args.lora_target} → 삽입 레이어(1-based): {lora_layers_1based}")

    for idx in lora_indices:
        if "t1" not in frozen_encs:
            replace_linear_with_lora(t1_enc.vit.blocks[idx], r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)
        if "pet" not in frozen_encs:
            replace_linear_with_lora(pet_enc.vit.blocks[idx], r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)

    # SNP(DNABERT): backbone freeze 후 LoRA 삽입 (--no-snp or --freeze-encoder snp 이면 생략)
    if snp_enc is not None:
        freeze_all_params(snp_enc)
        if "snp" not in frozen_encs:
            apply_lora_to_bert_layers(
                snp_enc.model,
                layers_1based=lora_layers_1based,
                r=args.lora_r,
                alpha=args.lora_alpha,
                dropout=args.lora_dropout,
            )

    latent_mae = None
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
                dim=args.embed_dim,
                t1_patch_size=_get_2d_ps(t1_enc),
                pet_patch_size=_get_2d_ps(pet_enc),
                in_chans=1,
            )
            logger.info(f"RawPixelMAE 생성 (raw pixel reconstruction)")
        else:
            latent_mae = LatentMAE(
                dim=args.embed_dim,
                enc_depth=args.mae_enc_depth or args.mae_depth,
                dec_depth=args.mae_dec_depth or args.mae_depth,
                heads=args.mae_heads,
            )
    else:
        logger.info("--no-recon 모드: reconstruction 없이 contrastive loss만 사용")

    model = MultiModalStage2Model(
        t1_encoder=t1_enc,
        pet_encoder=pet_enc,
        snp_encoder=snp_enc,
        hook_layers=args.hook_layers,
        proj_dim=args.proj_dim,
        temperature=args.temperature,
        latent_mae=latent_mae,
        raw_pixel_mae=raw_pixel_mae,
        snp_contrastive=args.snp_contrastive,
        detach_recon_target=args.detach_recon_target,
    ).to(device)

    # --------- optimizer: LoRA + latent-MAE + projection만 업데이트되도록 ----------
    # 원칙:
    # - stage2에서는 base encoder는 동결, LoRA 파라미터만 학습
    # - 이 초안에서는 LoRA로 치환된 Linear만 requires_grad=True이고 base는 False이므로 그대로 사용 가능
    params = [p for p in model.parameters() if p.requires_grad]
    logger.info(f"학습 파라미터 수: {sum(p.numel() for p in params)}")

    optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    tb_dir = os.path.join(args.log_dir, "tb")
    writer = SummaryWriter(log_dir=tb_dir)
    logger.info(f"TensorBoard → {tb_dir}  (tensorboard --logdir {tb_dir})")

    trainer = Stage2Trainer(
        logger=logger,
        device=device,
        amp=args.amp,
        grad_clip_norm=args.grad_clip,
        hook_layers=args.hook_layers,
        temperature=args.temperature,

        mask_start=args.mask_start,
        mask_mid=args.mask_mid,
        mask_end=args.mask_end,
        warmup_epochs=args.warmup_epochs,
        max_epochs=args.epochs,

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
            raise FileNotFoundError(f"--resume 파일을 찾을 수 없습니다: {args.resume}")
        ckpt = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        optim.load_state_dict(ckpt["optim"])
        if "scaler" in ckpt:
            trainer.scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        best_loss = ckpt.get("best_loss", float("inf"))
        trainer.global_step = ckpt.get("global_step", start_epoch * len(loader))
        logger.info(
            f"[resume] epoch {ckpt['epoch']} 체크포인트 로드 완료 → "
            f"start_epoch={start_epoch}, best_loss={best_loss:.4f}, global_step={trainer.global_step}"
        )
        del ckpt
        import gc as _gc; _gc.collect()
        torch.cuda.empty_cache()

    def _build_ckpt(epoch):
        return {
            "epoch": epoch, "model": model.state_dict(),
            "optim": optim.state_dict(), "scaler": trainer.scaler.state_dict(),
            "best_loss": best_loss, "global_step": trainer.global_step,
            "args": vars(args),
        }

    best_ckpt_path = os.path.join(args.out_dir, "best_stage2.pt")
    latest_ckpt_path = os.path.join(args.out_dir, "latest_stage2.pt")

    # --------- 학습 루프 ----------
    for epoch in range(start_epoch, args.epochs):
        current_loader = warmup_loader if epoch < args.warmup_epochs else loader
        loss = trainer.train_one_epoch(model, current_loader, optim, epoch)
        logger.info(
            f"{'─'*60}\n"
            f"  Epoch {epoch:>3d}/{args.epochs}  avg_loss={loss:.4f}\n"
            f"{'─'*60}"
        )

        # best loss 기반 저장
        if loss < best_loss:
            best_loss = loss
            torch.save(_build_ckpt(epoch), best_ckpt_path)
            logger.info(f"  [best] loss={best_loss:.4f} → {best_ckpt_path}")
            if writer is not None:
                writer.add_scalar("epoch/best_loss", best_loss, epoch)

        # interval 기반 저장
        is_last = (epoch == args.epochs - 1)
        if args.checkpoint_interval > 0 and ((epoch + 1) % args.checkpoint_interval == 0 or is_last):
            ckpt_path = os.path.join(args.out_dir, f"stage2_epoch{epoch:03d}.pt")
            torch.save(_build_ckpt(epoch), ckpt_path)
            logger.info(f"  ckpt → {ckpt_path}")

        # latest checkpoint (매 epoch 덮어쓰기)
        torch.save(_build_ckpt(epoch), latest_ckpt_path)

        # --------- Visualization ----------
        if args.vis_interval > 0 and (epoch % args.vis_interval == 0 or is_last):
            trainer.visualize_epoch(model, loader, epoch, out_dir=args.out_dir)
            gc.collect()
            torch.cuda.empty_cache()

        gc.collect()
        torch.cuda.empty_cache()
        writer.flush()

    writer.close()

if __name__ == "__main__":
    main()
