# scripts/inference_unimodal.py
# -*- coding: utf-8 -*-
"""
단일 modality encoder 추출 & inference.

사용법 예시:
  # stage2 ckpt에서 PET encoder 추출 (LoRA 포함)
  python scripts/inference_unimodal.py \
      --modality pet \
      --csv data/test.csv \
      --stage2-ckpt outputs_stage2/stage2_epoch049.pt \
      --pet-apply-transform \
      --out-dir results/pet_stage2

  # pretrain ckpt 직접 로드 (LoRA 없음, base encoder 단독)
  python scripts/inference_unimodal.py \
      --modality t1 \
      --csv data/test.csv \
      --pretrain-ckpt /path/to/distanceloss.pth \
      --t1-apply-transform \
      --out-dir results/t1_pretrain

출력:
  <out-dir>/feats.pt  → {"feats": (N,D), "labels": (N,), "subjects": [str,...]}
"""

import argparse
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from adclip.data.csv_dataset import MultiModalCSVDataset
from adclip.data.transforms import build_monai_transforms
from adclip.models.encoders import (
    ImageEncoderBioMedCLIP2D,
    ImageEncoderDistanceLoss3D,
    ImageEncoderViT3D,
    TextEncoderDNABERTLSTM,
)
from adclip.utils.lora import apply_lora_to_bert_layers, replace_linear_with_lora
from adclip.utils.seed import seed_everything


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _resolve_gene_list(snp_gene_list_arg, snp_pt_path):
    """snp_gene_list_arg가 비어 있으면 snp_pt_path의 gene_order에서 읽어 반환."""
    if snp_gene_list_arg:
        gene_list = [g.strip() for g in snp_gene_list_arg.split(",") if g.strip()]
        if gene_list:
            return gene_list
    if not snp_pt_path or not os.path.isfile(snp_pt_path):
        return []
    obj = torch.load(snp_pt_path, map_location="cpu")
    gene_order = obj.get("gene_order", [])
    return [str(g) for g in gene_order]


# ---------------------------------------------------------------------------
# argparse
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="단일 modality encoder 추출 & inference")

    # 필수
    p.add_argument("--modality", type=str, required=True, choices=["t1", "pet", "snp"],
                   help="inference할 modality")
    p.add_argument("--csv", type=str, required=True,
                   help="대상 CSV 파일 경로")

    # 체크포인트 (둘 중 하나 필수)
    p.add_argument("--stage2-ckpt", type=str, default=None,
                   help="stage2 학습 체크포인트 (.pt). 해당 encoder를 추출해 로드.")
    p.add_argument("--pretrain-ckpt", type=str, default=None,
                   help="단독 pretrain 체크포인트 (distanceloss.pth / biomedclip .pt / lstm .pt). "
                        "--stage2-ckpt 없이 base encoder 단독 inference 시 사용.")

    # 런타임
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=str, default="./inference_results")

    # hook layers (stage2와 동일하게 맞춰야 함)
    p.add_argument("--hook-layers", type=int, nargs="+", default=[6, 9, 12],
                   help="CLS를 뽑을 encoder block (1-based). 마지막 값의 CLS가 feats로 저장됨.")

    # LoRA 설정 (stage2-ckpt 사용 시 학습 때와 동일하게)
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--lora-dropout", type=float, default=0.0)
    p.add_argument("--no-lora", action="store_true",
                   help="stage2-ckpt에서 LoRA 없이 로드 (--freeze-encoder로 frozen된 encoder였던 경우)")

    # ---------- T1 encoder ----------
    p.add_argument("--t1-encoder", type=str, default="distanceloss3d",
                   choices=["vit3d", "distanceloss3d"])
    p.add_argument("--t1-img-size", type=int, nargs=3, default=[126, 126, 126])
    p.add_argument("--t1-patch-size", type=int, nargs=3, default=[14, 14, 14])
    p.add_argument("--t1-ckpt-which", type=str, default="auto",
                   choices=["auto", "model_T", "model_S"])
    p.add_argument("--t1-col", type=str, default="t1_path")
    p.add_argument("--t1-apply-transform", action="store_true")

    # ---------- PET encoder ----------
    p.add_argument("--pet-encoder", type=str, default="biomedclip2d",
                   choices=["vit3d", "biomedclip2d"])
    p.add_argument("--pet-img-size", type=int, nargs=3, default=[128, 128, 128])
    p.add_argument("--pet-patch-size", type=int, nargs=3, default=[16, 16, 16])
    p.add_argument("--biomedclip-model-name", type=str,
                   default="hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
    p.add_argument("--pet-col", type=str, default="pet_path")
    p.add_argument("--pet-apply-transform", action="store_true")

    # ---------- SNP encoder ----------
    p.add_argument("--snp-dnabert-dir", type=str, default=None)
    p.add_argument("--snp-dnabert-config", type=str, default=None)
    p.add_argument("--snp-from-tf", action="store_true")
    p.add_argument("--snp-lstm-hidden-dim", type=int, default=120)
    p.add_argument("--snp-lstm-num-layers", type=int, default=1)
    p.add_argument("--snp-lstm-dropout", type=float, default=0.5)
    p.add_argument("--snp-lstm-ckpt", type=str, default="")
    p.add_argument("--snp-col", type=str, default="snp")
    p.add_argument("--snp-pt-path", type=str, default=None)
    p.add_argument("--snp-gene-list", type=str, default="")
    p.add_argument("--snp-max-gene-len", type=int, default=128,
                   help="gene 하나당 최대 token 길이")
    p.add_argument("--snp-gene-chunk", type=int, default=32)

    # 기타
    p.add_argument("--label-col", type=str, default="label")
    p.add_argument("--subject-col", type=str, default=None,
                   help="CSV에서 subject ID로 사용할 컬럼명 (미지정 시 행 인덱스 사용)")

    return p.parse_args()


# ---------------------------------------------------------------------------
# encoder 빌드
# ---------------------------------------------------------------------------
def build_encoder(args) -> nn.Module:
    mod = args.modality

    if mod == "t1":
        if args.t1_encoder == "distanceloss3d":
            enc = ImageEncoderDistanceLoss3D(
                img_size=tuple(args.t1_img_size),
                patch_size=tuple(args.t1_patch_size),
                ckpt_path=args.pretrain_ckpt if args.stage2_ckpt is None else None,
                ckpt_which=args.t1_ckpt_which,
            )
        else:
            enc = ImageEncoderViT3D(
                img_size=tuple(args.t1_img_size),
                patch_size=tuple(args.t1_patch_size),
            )

    elif mod == "pet":
        if args.pet_encoder == "biomedclip2d":
            enc = ImageEncoderBioMedCLIP2D(
                img_size=tuple(args.pet_img_size),
                model_name=args.biomedclip_model_name,
                ckpt_path=args.pretrain_ckpt if args.stage2_ckpt is None else None,
                in_chans=1,
            )
        else:
            enc = ImageEncoderViT3D(
                img_size=tuple(args.pet_img_size),
                patch_size=tuple(args.pet_patch_size),
                in_chans=1,
            )

    else:  # snp
        if args.snp_dnabert_dir is None or args.snp_dnabert_config is None:
            raise ValueError("--snp-dnabert-dir 와 --snp-dnabert-config 를 지정해주세요.")
        enc = TextEncoderDNABERTLSTM(
            bert_ckpt_dir=args.snp_dnabert_dir,
            bert_config_path=args.snp_dnabert_config,
            bert_from_tf=args.snp_from_tf,
            hidden_dim=args.snp_lstm_hidden_dim,
            n_layers=args.snp_lstm_num_layers,
            drop_prob=args.snp_lstm_dropout,
            out_dim=768,
            lstm_ckpt_path=args.snp_lstm_ckpt if args.stage2_ckpt is None else "",
            freeze_bert=True,
            gene_chunk_size=args.snp_gene_chunk,
            num_genes=len(_resolve_gene_list(args.snp_gene_list, args.snp_pt_path)) or 10,
        )

    return enc


# ---------------------------------------------------------------------------
# stage2 ckpt에서 encoder state_dict 추출 후 로드
# ---------------------------------------------------------------------------
def load_from_stage2(enc: nn.Module, ckpt_path: str, modality: str, args):
    print(f"[inference] stage2 ckpt 로드: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if "model" not in ckpt:
        raise KeyError("stage2 ckpt에 'model' 키가 없습니다. train_stage2_multimodal.py로 저장된 ckpt인지 확인하세요.")

    full_sd = ckpt["model"]
    prefix = f"{modality}_encoder."
    enc_sd = {k[len(prefix):]: v for k, v in full_sd.items() if k.startswith(prefix)}

    if len(enc_sd) == 0:
        raise KeyError(f"stage2 ckpt에서 '{prefix}*' 키를 찾을 수 없습니다.")

    print(f"  추출된 키 수: {len(enc_sd)}")

    # LoRA 키가 있으면 먼저 LoRA 구조 재구성
    has_lora = any(".A.weight" in k or ".B.weight" in k for k in enc_sd)
    if has_lora and not args.no_lora:
        print("  LoRA 키 감지 → LoRA 구조 재구성 후 로드")
        _apply_lora_structure(enc, modality, args)
    elif args.no_lora:
        print("  --no-lora: LoRA 없이 base weights만 로드")

    missing, unexpected = enc.load_state_dict(enc_sd, strict=False)
    print(f"  missing keys  : {len(missing)}")
    if missing:
        print(f"    (first 5) {list(missing)[:5]}")
    print(f"  unexpected keys: {len(unexpected)}")
    if unexpected:
        print(f"    (first 5) {list(unexpected)[:5]}")


def _apply_lora_structure(enc: nn.Module, modality: str, args):
    """stage2와 동일한 LoRA 구조를 encoder에 재구성."""
    # 먼저 전체 파라미터 freeze (stage2와 동일한 순서)
    for p in enc.parameters():
        p.requires_grad = False

    if modality in ("t1", "pet"):
        for idx in [L - 1 for L in args.hook_layers]:
            replace_linear_with_lora(
                enc.vit.blocks[idx],
                r=args.lora_r,
                alpha=args.lora_alpha,
                dropout=args.lora_dropout,
            )
    elif modality == "snp":
        apply_lora_to_bert_layers(
            enc.model,
            layers_1based=args.hook_layers,
            r=args.lora_r,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
        )


# ---------------------------------------------------------------------------
# 데이터 로더 빌드 (단일 modality)
# ---------------------------------------------------------------------------
def build_loader(args, tokenizer=None):
    xform = build_monai_transforms(
        t1_img_size=tuple(args.t1_img_size),
        pet_img_size=tuple(args.pet_img_size),
        apply_t1_transform=args.t1_apply_transform,
        apply_pet_transform=args.pet_apply_transform,
    )

    snp_gene_list = _resolve_gene_list(args.snp_gene_list, args.snp_pt_path)

    ds = MultiModalCSVDataset(
        csv_path=args.csv,
        t1_col=args.t1_col,
        pet_col=args.pet_col,
        snp_col=args.snp_col,
        label_col=args.label_col,
        snp_pt_path=args.snp_pt_path,
        snp_gene_list=snp_gene_list,
        transform=xform,
    )

    def collate_fn(batch):
        import torch
        B = len(batch)
        out = {}
        out["label"] = torch.tensor([int(b["label"]) for b in batch], dtype=torch.long)
        out["index"] = [b.get("__index__", i) for i, b in enumerate(batch)]

        # T1
        if args.modality == "t1":
            ref = next((b["t1"] for b in batch if not b.get("missing_t1", False) and "t1" in b), None)
            imgs = []
            for b in batch:
                if b.get("missing_t1", False) or "t1" not in b:
                    dummy = torch.zeros(1, *args.t1_img_size, dtype=torch.float32) if ref is None else torch.zeros_like(ref)
                    imgs.append(dummy)
                else:
                    imgs.append(b["t1"])
            out["t1"] = torch.stack(imgs, dim=0)
            out["missing_t1"] = torch.tensor([b.get("missing_t1", False) for b in batch], dtype=torch.bool)

        # PET
        elif args.modality == "pet":
            ref = next((b["pet"] for b in batch if not b.get("missing_pet", False) and "pet" in b), None)
            imgs = []
            for b in batch:
                if b.get("missing_pet", False) or "pet" not in b:
                    dummy = torch.zeros(1, *args.pet_img_size, dtype=torch.float32) if ref is None else torch.zeros_like(ref)
                    imgs.append(dummy)
                else:
                    imgs.append(b["pet"])
            out["pet"] = torch.stack(imgs, dim=0)
            out["missing_pet"] = torch.tensor([b.get("missing_pet", False) for b in batch], dtype=torch.bool)

        # SNP per-gene → (B, G, L)
        elif args.modality == "snp":
            snp_seqs_batch = [b.get("snp_sequences", []) for b in batch]
            G = max((len(seqs) for seqs in snp_seqs_batch), default=0)
            if G == 0:
                out["snp_input_ids"] = torch.zeros(B, 1, args.snp_max_gene_len, dtype=torch.long)
                out["snp_attention_mask"] = torch.zeros(B, 1, args.snp_max_gene_len, dtype=torch.long)
            else:
                padded = [seqs + [""] * (G - len(seqs)) for seqs in snp_seqs_batch]
                all_ids, all_mask = [], []
                for g in range(G):
                    gene_texts = [padded[b][g] for b in range(B)]
                    tok = tokenizer(
                        gene_texts,
                        padding="max_length",
                        truncation=True,
                        max_length=args.snp_max_gene_len,
                        return_tensors="pt",
                    )
                    all_ids.append(tok["input_ids"])
                    all_mask.append(tok["attention_mask"])
                out["snp_input_ids"] = torch.stack(all_ids, dim=1)
                out["snp_attention_mask"] = torch.stack(all_mask, dim=1)
            out["missing_snp"] = torch.tensor([b.get("missing_snp", False) for b in batch], dtype=torch.bool)

        return out

    # subject 컬럼을 dataset에서 뽑기 위해 __index__ 주입
    original_getitem = ds.__getitem__
    subject_col = args.subject_col

    def getitem_with_index(idx):
        sample = original_getitem(idx)
        if subject_col and subject_col in ds.df.columns:
            sample["__index__"] = str(ds.df.iloc[idx][subject_col])
        else:
            sample["__index__"] = str(idx)
        return sample

    ds.__getitem__ = getitem_with_index

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )
    return loader


# ---------------------------------------------------------------------------
# inference 루프
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_inference(enc: nn.Module, loader, args, device: torch.device):
    enc.eval()
    enc.to(device)

    all_feats = []
    all_labels = []
    all_subjects = []
    all_missing = []

    last_layer = args.hook_layers[-1]

    for batch_idx, batch in enumerate(loader):
        labels = batch["label"]
        subjects = batch["index"]

        if args.modality == "t1":
            x = batch["t1"].to(device)
            missing = batch["missing_t1"]
            out = enc(x, return_layers=args.hook_layers)

        elif args.modality == "pet":
            x = batch["pet"].to(device)
            missing = batch["missing_pet"]
            out = enc(x, return_layers=args.hook_layers)

        else:  # snp
            input_ids = batch["snp_input_ids"].to(device)
            attn_mask = batch["snp_attention_mask"].to(device)
            missing = batch["missing_snp"]
            out = enc(input_ids, attn_mask, return_layers=args.hook_layers)

        # cls_feats: (K, B, D) → 마지막 hook layer 선택 → (B, D)
        layer_idx = args.hook_layers.index(last_layer)
        feats = out.cls_feats[layer_idx]  # (B, D)

        all_feats.append(feats.cpu())
        all_labels.append(labels)
        all_subjects.extend(subjects)
        all_missing.extend(missing.tolist())

        if (batch_idx + 1) % 10 == 0:
            print(f"  [{batch_idx + 1}/{len(loader)}] 배치 처리 중...")

    feats_cat = torch.cat(all_feats, dim=0)   # (N, D)
    labels_cat = torch.cat(all_labels, dim=0) # (N,)

    return feats_cat, labels_cat, all_subjects, all_missing


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()

    if args.stage2_ckpt is None and args.pretrain_ckpt is None:
        raise ValueError("--stage2-ckpt 또는 --pretrain-ckpt 중 하나는 반드시 지정해야 합니다.")

    os.makedirs(args.out_dir, exist_ok=True)
    seed_everything(args.seed)

    if args.device == "cuda":
        torch.cuda.set_device(args.gpu)
        device = torch.device("cuda", args.gpu)
    else:
        device = torch.device("cpu")

    # ---- encoder 빌드 ----
    print(f"[inference] encoder 빌드: modality={args.modality}")
    enc = build_encoder(args)

    # ---- 가중치 로드 ----
    if args.stage2_ckpt is not None:
        load_from_stage2(enc, args.stage2_ckpt, args.modality, args)
    else:
        # pretrain_ckpt는 build_encoder 내부에서 이미 로드됨 (t1: distanceloss, pet: biomedclip)
        # snp는 lstm_ckpt_path로 로드됨
        print(f"[inference] pretrain ckpt 사용 (build_encoder 내부 로드 완료)")

    # ---- 데이터 로더 ----
    tokenizer = None
    if args.modality == "snp":
        if args.snp_dnabert_dir is None:
            raise ValueError("SNP inference에는 --snp-dnabert-dir 가 필요합니다.")
        tokenizer = AutoTokenizer.from_pretrained(args.snp_dnabert_dir)

    print(f"[inference] 데이터 로드: {args.csv}")
    loader = build_loader(args, tokenizer=tokenizer)
    print(f"  샘플 수: {len(loader.dataset)}, 배치 수: {len(loader)}")

    # ---- inference ----
    print(f"[inference] 시작 (hook_layers={args.hook_layers}, feat_layer={args.hook_layers[-1]})")
    feats, labels, subjects, missing_flags = run_inference(enc, loader, args, device)

    # ---- 저장 ----
    out_path = os.path.join(args.out_dir, "feats.pt")
    torch.save(
        {
            "feats": feats,           # (N, D)
            "labels": labels,         # (N,)
            "subjects": subjects,     # List[str]
            "missing": missing_flags, # List[bool]
            "modality": args.modality,
            "hook_layers": args.hook_layers,
            "feat_layer": args.hook_layers[-1],
            "stage2_ckpt": args.stage2_ckpt,
            "pretrain_ckpt": args.pretrain_ckpt,
        },
        out_path,
    )
    print(f"\n[inference] 완료")
    print(f"  저장 경로  : {out_path}")
    print(f"  feats shape: {feats.shape}")
    print(f"  유효 샘플  : {sum(not m for m in missing_flags)} / {len(missing_flags)}")

    # 간단한 label 분포 출력
    unique, counts = labels.unique(return_counts=True)
    for u, c in zip(unique.tolist(), counts.tolist()):
        print(f"  label={u}: {c}개")


if __name__ == "__main__":
    main()
