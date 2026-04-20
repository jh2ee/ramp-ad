#!/usr/bin/env python3
# scripts/train_classification_unimodal.py
# -*- coding: utf-8 -*-
"""
단일 modality encoder + linear head downstream classification.
5-fold stratified CV 지원. fold split을 CSV로 저장하여 stage3에서도 재사용.

사용 예:
  # T1 pretrain encoder, 5-fold CV 전체 실행
  python scripts/train_classification_unimodal.py \
      --modality t1 \
      --csv data/dataset.csv \
      --pretrain-ckpt /path/to/distanceloss.pth \
      --t1-apply-transform \
      --run-all-folds \
      --out-dir results/t1_cv

  # PET, stage2 ckpt 사용, fold 0만 실행
  python scripts/train_classification_unimodal.py \
      --modality pet \
      --csv data/dataset.csv \
      --stage2-ckpt outputs_stage2/stage2_epoch049.pt \
      --fold 0 \
      --out-dir results/pet_cv

  # SNP, pretrain 단독, lora fine-tuning
  python scripts/train_classification_unimodal.py \
      --modality snp \
      --csv data/dataset.csv \
      --snp-dnabert-dir /path/to/dnabert \
      --snp-dnabert-config /path/to/dnabert/config.json \
      --snp-lstm-ckpt /path/to/lstm.pt \
      --snp-pt-path data/snp.pt \
      --lora-tuning \
      --run-all-folds \
      --out-dir results/snp_cv

출력:
  <out-dir>/fold{K}/
    splits/train.csv, val.csv, test.csv   ← stage3에서 동일 split 재사용
    best_model.pt
    metrics_test.json
  <out-dir>/kfold_summary.csv
"""

import argparse
import csv
import json
import logging
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch.amp import GradScaler
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer

from adclip.data.collate import build_collate_fn
from adclip.data.csv_dataset import MultiModalCSVDataset
from adclip.data.transforms import build_monai_transforms
from adclip.models.encoders import (
    ImageEncoderBioMedCLIP2D,
    ImageEncoderDistanceLoss3D,
    ImageEncoderViT3D,
    TextEncoderDNABERTLSTM,
)
from torch.utils.tensorboard import SummaryWriter

from adclip.utils.lora import apply_lora_to_bert_layers, replace_linear_with_lora
from adclip.utils.seed import seed_everything


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _resolve_gene_list(snp_gene_list_arg: str, snp_pt_path: str) -> List[str]:
    if snp_gene_list_arg:
        gene_list = [g.strip() for g in snp_gene_list_arg.split(",") if g.strip()]
        if gene_list:
            return gene_list
    if not snp_pt_path or not os.path.isfile(snp_pt_path):
        return []
    obj = torch.load(snp_pt_path, map_location="cpu")
    return [str(g) for g in obj.get("gene_order", [])]


def _ensure_dataset_csv(path: str, modality: str, label_col: str = "label") -> str:
    """
    split 파일이 CSV(헤더 있음)인지 txt(path,label 헤더 없음)인지 판별 후
    MultiModalCSVDataset이 읽을 수 있는 CSV로 변환/반환.
    """
    try:
        df_head = pd.read_csv(path, nrows=2)
        if label_col in df_head.columns:
            return path  # 이미 올바른 CSV
    except Exception:
        pass

    # txt 형식 (헤더 없음): path,label
    path_col = {"t1": "t1_path", "pet": "pet_path", "snp": "snp"}[modality]
    label_map = {0: "NC", 1: "AD"}  # 숫자 → 문자열 라벨 복원

    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.rsplit(",", 1)
            if len(parts) == 2:
                lbl = label_map.get(int(parts[1]), parts[1])
                rows.append({path_col: parts[0], label_col: lbl})

    df = pd.DataFrame(rows)
    csv_path = path + ".converted.csv"
    df.to_csv(csv_path, index=False)
    print(f"  [convert] {path} → {csv_path} ({len(df)} samples)")
    return csv_path


def _label_to_int(v) -> int:
    """MultiModalCSVDataset._parse_label과 동일한 변환 (fold 분할용)."""
    if pd.isna(v):
        return 0
    s = str(v).strip()
    m = {"AD": 1, "pMCI": 1, "CN": 0, "NC": 0, "sMCI": 0}
    if s in m:
        return m[s]
    return int(float(s))


# ---------------------------------------------------------------------------
# scheduler
# ---------------------------------------------------------------------------
def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_type: str,
    total_epochs: int,
    warmup_epochs: int,
    restart_period: int,
    restart_mult: int,
) -> torch.optim.lr_scheduler._LRScheduler:
    if scheduler_type == "cosine_restart":
        cosine = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=restart_period, T_mult=restart_mult
        )
        if warmup_epochs > 0:
            warmup = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=1e-2, end_factor=1.0, total_iters=warmup_epochs
            )
            return torch.optim.lr_scheduler.SequentialLR(
                optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
            )
        return cosine
    elif scheduler_type == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs)
    else:  # linear
        return torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1.0, end_factor=0.0, total_iters=total_epochs
        )


# ---------------------------------------------------------------------------
# fold split
# ---------------------------------------------------------------------------
def _split_kfold_stratified(
    df: pd.DataFrame,
    label_col: str,
    num_folds: int,
    fold: int,
    val_ratio: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Stratified K-fold split.
      test  : fold K (held-out)
      val   : remaining에서 val_ratio 비율만큼 stratified split
      train : 나머지
    """
    labels = df[label_col].apply(_label_to_int).tolist()
    idx = list(range(len(df)))

    skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=seed)
    splits = list(skf.split(idx, labels))
    trainval_idx, test_idx = splits[fold]
    trainval_idx = list(trainval_idx)
    test_idx = list(test_idx)

    y_trainval = [labels[i] for i in trainval_idx]
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed + 17)
    tr_rel, va_rel = next(sss.split(trainval_idx, y_trainval))
    train_idx = [trainval_idx[i] for i in tr_rel]
    val_idx = [trainval_idx[i] for i in va_rel]

    return (
        df.iloc[train_idx].reset_index(drop=True),
        df.iloc[val_idx].reset_index(drop=True),
        df.iloc[test_idx].reset_index(drop=True),
    )


def _save_fold_csvs(
    fold_dir: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Tuple[str, str, str]:
    split_dir = os.path.join(fold_dir, "splits")
    os.makedirs(split_dir, exist_ok=True)
    paths = (
        os.path.join(split_dir, "train.csv"),
        os.path.join(split_dir, "val.csv"),
        os.path.join(split_dir, "test.csv"),
    )
    train_df.to_csv(paths[0], index=False)
    val_df.to_csv(paths[1], index=False)
    test_df.to_csv(paths[2], index=False)
    return paths


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------
class UnimodalClassifier(nn.Module):
    """
    단일 modality encoder + linear classification head.
    encoder의 마지막 hook layer CLS feature → linear → logits.
    """

    def __init__(
        self,
        encoder: nn.Module,
        embed_dim: int,
        num_classes: int,
        hook_layers: List[int],
        modality: str,
    ):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(embed_dim, num_classes)
        self.hook_layers = hook_layers
        self.modality = modality

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        if self.modality == "t1":
            out = self.encoder(batch["t1"], return_layers=self.hook_layers)
        elif self.modality == "pet":
            out = self.encoder(batch["pet"], return_layers=self.hook_layers)
        else:  # snp
            out = self.encoder(
                batch["snp_input_ids"],
                batch["snp_attention_mask"],
                return_layers=self.hook_layers,
            )
        feat = out.cls_feats[-1]  # (B, D) — 마지막 hook layer CLS
        return self.head(feat)


# ---------------------------------------------------------------------------
# encoder build / weight load
# ---------------------------------------------------------------------------
def build_encoder(args) -> nn.Module:
    mod = args.modality
    if mod == "t1":
        if args.t1_encoder == "distanceloss3d":
            return ImageEncoderDistanceLoss3D(
                img_size=tuple(args.t1_img_size),
                patch_size=tuple(args.t1_patch_size),
                ckpt_path=args.pretrain_ckpt if args.stage2_ckpt is None else None,
                ckpt_which=args.t1_ckpt_which,
            )
        return ImageEncoderViT3D(
            img_size=tuple(args.t1_img_size),
            patch_size=tuple(args.t1_patch_size),
        )

    if mod == "pet":
        if args.pet_encoder == "biomedclip2d":
            return ImageEncoderBioMedCLIP2D(
                img_size=tuple(args.pet_img_size),
                model_name=args.biomedclip_model_name,
                ckpt_path=args.pretrain_ckpt if args.stage2_ckpt is None else None,
                in_chans=1,
            )
        return ImageEncoderViT3D(
            img_size=tuple(args.pet_img_size),
            patch_size=tuple(args.pet_patch_size),
            in_chans=1,
        )

    # snp
    if args.snp_dnabert_dir is None or args.snp_dnabert_config is None:
        raise ValueError("--snp-dnabert-dir 와 --snp-dnabert-config 를 지정해주세요.")
    gene_list = _resolve_gene_list(args.snp_gene_list, args.snp_pt_path)
    return TextEncoderDNABERTLSTM(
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
        num_genes=len(gene_list) or 10,
    )


def _apply_lora_structure(enc: nn.Module, modality: str, args):
    """encoder 파라미터를 전부 freeze 후 hook_layers 위치에 LoRA 삽입."""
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


def load_stage2_weights(enc: nn.Module, ckpt_path: str, modality: str, args):
    print(f"[load] stage2 ckpt: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if "model" not in ckpt:
        raise KeyError("stage2 ckpt에 'model' 키가 없습니다.")
    prefix = f"{modality}_encoder."
    enc_sd = {k[len(prefix):]: v for k, v in ckpt["model"].items() if k.startswith(prefix)}
    if not enc_sd:
        raise KeyError(f"stage2 ckpt에서 '{prefix}*' 키를 찾을 수 없습니다.")

    has_lora = any(".A.weight" in k or ".B.weight" in k for k in enc_sd)
    if has_lora and not args.no_lora:
        print("  LoRA 키 감지 → LoRA 구조 재구성 후 로드")
        _apply_lora_structure(enc, modality, args)

    missing, unexpected = enc.load_state_dict(enc_sd, strict=False)
    print(f"  missing={len(missing)}, unexpected={len(unexpected)}")


# ---------------------------------------------------------------------------
# data loader
# ---------------------------------------------------------------------------
def _build_loader(
    csv_path: str,
    args,
    tokenizer,
    gene_list: List[str],
    shuffle: bool,
) -> DataLoader:
    xform = None
    if args.modality in ("t1", "pet"):
        xform = build_monai_transforms(
            t1_img_size=tuple(args.t1_img_size),
            pet_img_size=tuple(args.pet_img_size),
            apply_t1_transform=args.t1_apply_transform,
            apply_pet_transform=args.pet_apply_transform,
        )

    ds = MultiModalCSVDataset(
        csv_path=csv_path,
        t1_col=args.t1_col,
        pet_col=args.pet_col,
        snp_col=args.snp_col,
        label_col=args.label_col,
        snp_pt_path=args.snp_pt_path if args.modality == "snp" else None,
        snp_gene_list=gene_list if args.modality == "snp" else [],
        transform=xform,
    )

    collate_fn = build_collate_fn(
        tokenizer=tokenizer,
        max_gene_len=args.snp_max_gene_len,
        t1_img_size=tuple(args.t1_img_size),
        pet_img_size=tuple(args.pet_img_size),
        num_genes=len(gene_list) if gene_list else 1,
    )

    return DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )


# ---------------------------------------------------------------------------
# train / evaluate
# ---------------------------------------------------------------------------
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scaler: GradScaler,
    device: torch.device,
    modality: str,
    amp: bool,
) -> Tuple[float, float]:
    """returns (avg_loss, accuracy)"""
    model.train()
    total_loss = 0.0
    n_steps = 0
    n_correct = 0
    n_total = 0
    missing_key = f"missing_{modality}"

    train_bar = tqdm(loader, desc="  train", leave=False)
    for batch in train_bar:
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        valid = ~batch.get(missing_key, torch.zeros(batch["label"].size(0), dtype=torch.bool, device=device))
        if not valid.any():
            continue

        with torch.amp.autocast("cuda", enabled=amp):
            logits = model(batch)[valid]           # (B_valid, C)
            loss = criterion(logits, batch["label"][valid])

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        n_steps += 1
        n_correct += (logits.argmax(dim=-1) == batch["label"][valid]).sum().item()
        n_total += valid.sum().item()

        train_bar.set_postfix(loss=f"{loss.item():.4f}")

    avg_loss = total_loss / max(1, n_steps)
    acc = n_correct / max(1, n_total)
    return avg_loss, acc


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    modality: str,
) -> Dict[str, float]:
    model.eval()
    all_probs, all_preds, all_labels = [], [], []
    missing_key = f"missing_{modality}"

    for batch in loader:
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        valid = ~batch.get(missing_key, torch.zeros(batch["label"].size(0), dtype=torch.bool, device=device))
        if not valid.any():
            continue

        logits = model(batch)[valid]                        # (B_valid, C)
        probs = torch.softmax(logits, dim=-1)[:, 1].cpu()  # prob of class 1
        preds = logits.argmax(dim=-1).cpu()
        labels = batch["label"][valid].cpu()

        all_probs.append(probs)
        all_preds.append(preds)
        all_labels.append(labels)

    if not all_labels:
        return {"acc": 0.0, "auc": float("nan"), "sen": float("nan"), "spe": float("nan"), "f1": float("nan")}

    probs = torch.cat(all_probs).numpy()
    preds = torch.cat(all_preds).numpy()
    labels = torch.cat(all_labels).numpy()

    acc = float(accuracy_score(labels, preds))
    try:
        auc = float(roc_auc_score(labels, probs))
    except Exception:
        auc = float("nan")

    cm = confusion_matrix(labels, preds, labels=[0, 1])
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        sen = tp / max(1, tp + fn)
        spe = tn / max(1, tn + fp)
    else:
        sen = spe = float("nan")

    f1 = float(f1_score(labels, preds, zero_division=0))
    return {"acc": acc, "auc": auc, "sen": float(sen), "spe": float(spe), "f1": f1}


# ---------------------------------------------------------------------------
# one fold
# ---------------------------------------------------------------------------
def _run_one_fold(args, fold: int, base_save_dir: str) -> Dict[str, float]:
    fold_dir = os.path.join(base_save_dir, f"fold{fold}") if args.run_all_folds else base_save_dir
    os.makedirs(fold_dir, exist_ok=True)

    if args.device == "cuda":
        torch.cuda.set_device(args.gpu)
        device = torch.device("cuda", args.gpu)
    else:
        device = torch.device("cpu")

    # ---- fold split ----
    if args.pre_split_train is not None:
        # 기존 split 파일 재사용 ({fold} → 실제 fold 번호)
        train_csv = args.pre_split_train.format(fold=fold)
        val_csv = args.pre_split_val.format(fold=fold)
        test_csv = args.pre_split_test.format(fold=fold) if args.pre_split_test else None
        for p_path, name in [(train_csv, "train"), (val_csv, "val")]:
            if not os.path.isfile(p_path):
                raise FileNotFoundError(f"[fold {fold}] {name} split 파일이 없습니다: {p_path}")
        if test_csv and not os.path.isfile(test_csv):
            print(f"[fold {fold}] WARNING: test split 파일 없음, 건너뜀: {test_csv}")
            test_csv = None
        # txt → CSV 자동 변환 (biomedclip 형식 대응)
        train_csv = _ensure_dataset_csv(train_csv, args.modality, args.label_col)
        val_csv = _ensure_dataset_csv(val_csv, args.modality, args.label_col)
        if test_csv:
            test_csv = _ensure_dataset_csv(test_csv, args.modality, args.label_col)
        n_train = sum(1 for _ in open(train_csv)) - 1
        n_val = sum(1 for _ in open(val_csv)) - 1
        n_test = (sum(1 for _ in open(test_csv)) - 1) if test_csv else 0
        print(f"[fold {fold}] pre-split: train={n_train}  val={n_val}  test={n_test}")
    else:
        # CSV에서 자동 split
        df = pd.read_csv(args.csv)
        train_df, val_df, test_df = _split_kfold_stratified(
            df, args.label_col, args.num_folds, fold, args.val_ratio, args.seed
        )
        train_csv, val_csv, test_csv = _save_fold_csvs(fold_dir, train_df, val_df, test_df)
        print(
            f"[fold {fold}] train={len(train_df)}  val={len(val_df)}  test={len(test_df)}"
        )

    # ---- data loaders ----
    tokenizer = None
    gene_list: List[str] = []
    if args.modality == "snp":
        tokenizer = AutoTokenizer.from_pretrained(args.snp_dnabert_dir)
        gene_list = _resolve_gene_list(args.snp_gene_list, args.snp_pt_path)

    train_loader = _build_loader(train_csv, args, tokenizer, gene_list, shuffle=True)
    val_loader   = _build_loader(val_csv,   args, tokenizer, gene_list, shuffle=False)
    test_loader  = _build_loader(test_csv,  args, tokenizer, gene_list, shuffle=False) if test_csv else None

    # ---- encoder ----
    enc = build_encoder(args)

    if args.stage2_ckpt is not None:
        load_stage2_weights(enc, args.stage2_ckpt, args.modality, args)
    elif args.lora_tuning:
        # pretrain ckpt 위에 fresh LoRA 적용
        _apply_lora_structure(enc, args.modality, args)

    if args.linear_probing:
        for p in enc.parameters():
            p.requires_grad = False

    # ---- classifier ----
    model = UnimodalClassifier(
        encoder=enc,
        embed_dim=768,
        num_classes=args.num_classes,
        hook_layers=args.hook_layers,
        modality=args.modality,
    ).to(device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"[fold {fold}] trainable params: {sum(p.numel() for p in trainable):,}")

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = _build_scheduler(
        optimizer,
        scheduler_type=args.scheduler_type,
        total_epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        restart_period=args.restart_period,
        restart_mult=args.restart_mult,
    )
    criterion = nn.CrossEntropyLoss()
    scaler = GradScaler("cuda", enabled=args.amp)

    best_auc = -1.0
    best_ckpt_path = os.path.join(fold_dir, "best_model.pt")

    # TensorBoard
    log_base = args.log_dir if args.log_dir else os.path.join(args.out_dir, "tb_logs")
    tb_dir = os.path.join(log_base, f"fold{fold}") if args.run_all_folds else log_base
    writer = SummaryWriter(log_dir=tb_dir) if not args.no_tensorboard else None

    # Logger (file + console, biomedclip 방식)
    logger = logging.getLogger(f"unimodal.fold{fold}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        fh = logging.FileHandler(os.path.join(fold_dir, "train.log"))
        fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
        logger.addHandler(fh)

    # Metrics CSV
    metrics_csv = os.path.join(fold_dir, "metrics.csv")
    _csv_fields = ["epoch", "lr", "train_loss", "train_acc", "val_acc", "val_auc", "val_sen", "val_spe", "val_f1"]
    if not os.path.exists(metrics_csv):
        with open(metrics_csv, "w", newline="") as _f:
            csv.DictWriter(_f, fieldnames=_csv_fields).writeheader()

    epoch_bar = tqdm(range(args.epochs), desc=f"Fold {fold}", unit="ep")
    for epoch in epoch_bar:
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, scaler, device, args.modality, args.amp
        )
        val_m = evaluate(model, val_loader, device, args.modality)
        scheduler.step()
        elapsed = time.time() - t0
        cur_lr = optimizer.param_groups[0]["lr"]

        if writer is not None:
            writer.add_scalar("train/loss", train_loss, epoch + 1)
            writer.add_scalar("train/acc",  train_acc,  epoch + 1)
            writer.add_scalar("val/acc",  val_m["acc"],  epoch + 1)
            writer.add_scalar("val/auc",  val_m["auc"],  epoch + 1)
            writer.add_scalar("val/sen",  val_m["sen"],  epoch + 1)
            writer.add_scalar("val/spe",  val_m["spe"],  epoch + 1)
            writer.add_scalar("val/f1",   val_m["f1"],   epoch + 1)
            writer.add_scalar("train/lr", cur_lr,        epoch + 1)

        epoch_bar.set_postfix(
            loss=f"{train_loss:.4f}",
            tr_acc=f"{train_acc:.2%}",
            val_acc=f"{val_m['acc']:.4f}",
            auc=f"{val_m['auc']:.4f}",
            lr=f"{cur_lr:.2e}",
        )

        msg = (
            f"Epoch {epoch+1}/{args.epochs} - "
            f"Train: {train_loss:.4f}/{train_acc:.2%} - "
            f"Val: acc={val_m['acc']:.4f}/auc={val_m['auc']:.4f}/"
            f"sen={val_m['sen']:.4f}/spe={val_m['spe']:.4f} - "
            f"LR: {cur_lr:.2e} - Time: {elapsed:.1f}s"
        )
        tqdm.write(msg)
        logger.info(msg)

        with open(metrics_csv, "a", newline="") as _f:
            csv.DictWriter(_f, fieldnames=_csv_fields).writerow({
                "epoch": epoch + 1, "lr": cur_lr,
                "train_loss": train_loss, "train_acc": train_acc,
                "val_acc": val_m["acc"], "val_auc": val_m["auc"],
                "val_sen": val_m["sen"], "val_spe": val_m["spe"], "val_f1": val_m["f1"],
            })

        val_auc = val_m["auc"] if not np.isnan(val_m["auc"]) else -1.0
        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(
                {"model": model.state_dict(), "epoch": epoch, "val_metrics": val_m},
                best_ckpt_path,
            )
            tqdm.write(f"  → New best! AUC={best_auc:.4f}  ({best_ckpt_path})")
            logger.info(f"New best model: AUC={best_auc:.4f} at epoch {epoch+1}")

    # ---- test evaluation (best model) ----
    test_m: Dict[str, float] = {}
    if test_loader is not None and os.path.exists(best_ckpt_path):
        best_ckpt = torch.load(best_ckpt_path, map_location=device)
        model.load_state_dict(best_ckpt["model"])
        test_m = evaluate(model, test_loader, device, args.modality)

        if writer is not None:
            writer.add_scalar("test/acc", test_m["acc"], 0)
            writer.add_scalar("test/auc", test_m["auc"], 0)
            writer.add_scalar("test/sen", test_m["sen"], 0)
            writer.add_scalar("test/spe", test_m["spe"], 0)
            writer.add_scalar("test/f1",  test_m["f1"],  0)

        test_msg = (
            f"[fold {fold}] TEST | "
            f"acc={test_m['acc']:.4f}  auc={test_m['auc']:.4f}  "
            f"sen={test_m['sen']:.4f}  spe={test_m['spe']:.4f}  f1={test_m['f1']:.4f}"
        )
        tqdm.write(test_msg)
        logger.info(test_msg)

        with open(os.path.join(fold_dir, "metrics_test.json"), "w") as f:
            json.dump(test_m, f, indent=2)
    else:
        # test 없으면 val 기준 best metrics 반환
        if os.path.exists(best_ckpt_path):
            best_ckpt = torch.load(best_ckpt_path, map_location=device)
            test_m = best_ckpt.get("val_metrics", {})
        tqdm.write(f"[fold {fold}] test split 없음 — val best metrics 사용")

    if writer is not None:
        writer.close()

    return test_m


# ---------------------------------------------------------------------------
# argparse
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Unimodal downstream classification with K-fold CV")

    # 데이터
    p.add_argument("--csv", type=str, default=None,
                   help="원본 CSV (자동 split). --pre-split-train 지정 시 불필요")

    # 기존 split 재사용 ({fold}를 fold 번호로 치환)
    p.add_argument("--pre-split-train", type=str, default=None,
                   help="기존 train split 경로 템플릿. 예: path/fold{fold}_train.csv 또는 path/fold{fold}/splits/train.txt")
    p.add_argument("--pre-split-val", type=str, default=None,
                   help="기존 val split 경로 템플릿")
    p.add_argument("--pre-split-test", type=str, default=None,
                   help="기존 test split 경로 템플릿 (선택)")
    p.add_argument("--t1-col",    type=str, default="t1_path")
    p.add_argument("--pet-col",   type=str, default="pet_path")
    p.add_argument("--snp-col",   type=str, default="snp")
    p.add_argument("--label-col", type=str, default="label")

    # 런타임
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--gpu",    type=int, default=0)
    p.add_argument("--seed",   type=int, default=42)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--out-dir", type=str, default="./results_classification")

    # TensorBoard
    p.add_argument("--log-dir", type=str, default=None,
                   help="TensorBoard 로그 디렉토리 (기본: <out-dir>/tb_logs)")
    p.add_argument("--no-tensorboard", action="store_true",
                   help="TensorBoard 로깅 비활성화")

    # K-fold
    p.add_argument("--num-folds",    type=int,   default=5)
    p.add_argument("--fold",         type=int,   default=0, help="실행할 fold 인덱스 (0-based)")
    p.add_argument("--val-ratio",    type=float, default=0.1, help="trainval 중 val 비율")
    p.add_argument("--run-all-folds", action="store_true", help="모든 fold를 순차 실행")

    # 학습
    p.add_argument("--epochs",       type=int,   default=100)
    p.add_argument("--batch-size",   type=int,   default=16)
    p.add_argument("--num-workers",  type=int,   default=4)
    p.add_argument("--lr",           type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--num-classes",  type=int,   default=2)

    # 스케줄러
    p.add_argument("--scheduler-type", type=str, default="cosine",
                   choices=["cosine", "cosine_restart", "linear"],
                   help="cosine: CosineAnnealingLR, cosine_restart: warmup+WarmRestarts, linear: LinearLR")
    p.add_argument("--warmup-epochs",  type=int, default=5,
                   help="cosine_restart 사용 시 warmup epoch 수")
    p.add_argument("--restart-period", type=int, default=10,
                   help="CosineAnnealingWarmRestarts T_0")
    p.add_argument("--restart-mult",   type=int, default=1,
                   help="CosineAnnealingWarmRestarts T_mult")

    # 체크포인트
    p.add_argument("--stage2-ckpt",  type=str, default=None,
                   help="stage2 학습 ckpt. encoder를 추출해 로드.")
    p.add_argument("--pretrain-ckpt", type=str, default=None,
                   help="단독 pretrain ckpt (distanceloss / biomedclip / lstm).")

    # fine-tuning 방식
    p.add_argument("--linear-probing", action="store_true",
                   help="encoder 전체 freeze, head만 학습")
    p.add_argument("--lora-tuning", action="store_true",
                   help="encoder에 fresh LoRA 삽입 후 fine-tuning (--stage2-ckpt 없을 때)")
    p.add_argument("--no-lora", action="store_true",
                   help="stage2-ckpt에 LoRA 키 있어도 base weights만 로드")

    # hook layers
    p.add_argument("--hook-layers", type=int, nargs="+", default=[6, 9, 12])

    # LoRA 파라미터
    p.add_argument("--lora-r",       type=int,   default=8)
    p.add_argument("--lora-alpha",   type=int,   default=16)
    p.add_argument("--lora-dropout", type=float, default=0.0)

    # T1
    p.add_argument("--modality", type=str, required=True, choices=["t1", "pet", "snp"])
    p.add_argument("--t1-encoder", type=str, default="distanceloss3d",
                   choices=["vit3d", "distanceloss3d"])
    p.add_argument("--t1-img-size",   type=int, nargs=3, default=[126, 126, 126])
    p.add_argument("--t1-patch-size", type=int, nargs=3, default=[14, 14, 14])
    p.add_argument("--t1-ckpt-which", type=str, default="auto",
                   choices=["auto", "model_T", "model_S"])
    p.add_argument("--t1-apply-transform", action="store_true")

    # PET
    p.add_argument("--pet-encoder", type=str, default="biomedclip2d",
                   choices=["vit3d", "biomedclip2d"])
    p.add_argument("--pet-img-size",   type=int, nargs=3, default=[128, 128, 128])
    p.add_argument("--pet-patch-size", type=int, nargs=3, default=[16, 16, 16])
    p.add_argument("--biomedclip-model-name", type=str,
                   default="hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
    p.add_argument("--pet-apply-transform", action="store_true")

    # SNP
    p.add_argument("--snp-dnabert-dir",    type=str, default=None)
    p.add_argument("--snp-dnabert-config", type=str, default=None)
    p.add_argument("--snp-from-tf",        action="store_true")
    p.add_argument("--snp-lstm-hidden-dim", type=int, default=120)
    p.add_argument("--snp-lstm-num-layers", type=int, default=1)
    p.add_argument("--snp-lstm-dropout",    type=float, default=0.5)
    p.add_argument("--snp-lstm-ckpt",       type=str, default="")
    p.add_argument("--snp-pt-path",         type=str, default=None)
    p.add_argument("--snp-gene-list",       type=str, default="")
    p.add_argument("--snp-max-gene-len",    type=int, default=128)
    p.add_argument("--snp-gene-chunk",      type=int, default=32)

    args = p.parse_args()

    if args.linear_probing and args.lora_tuning:
        p.error("--linear-probing 과 --lora-tuning 은 함께 사용할 수 없습니다.")
    if args.stage2_ckpt is None and args.pretrain_ckpt is None and args.modality != "snp":
        p.error("--stage2-ckpt 또는 --pretrain-ckpt 중 하나는 반드시 지정해야 합니다.")
    if args.pre_split_train is not None and args.pre_split_val is None:
        p.error("--pre-split-train 사용 시 --pre-split-val 도 지정해야 합니다.")
    if args.pre_split_train is None and args.csv is None:
        p.error("--csv 또는 --pre-split-train 중 하나는 반드시 지정해야 합니다.")

    return args


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    seed_everything(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    folds = list(range(args.num_folds)) if args.run_all_folds else [args.fold]
    all_results = []

    for f in folds:
        m = _run_one_fold(args, fold=f, base_save_dir=args.out_dir)
        all_results.append({"fold": f, **m})

    # ---- summary ----
    summary_path = os.path.join(args.out_dir, "kfold_summary.csv")
    metrics_cols = ["acc", "auc", "sen", "spe", "f1"]
    fieldnames = ["fold"] + metrics_cols

    mean_row: Dict[str, object] = {"fold": "mean"}
    std_row:  Dict[str, object] = {"fold": "std"}
    for metric in metrics_cols:
        vals = [r[metric] for r in all_results if not np.isnan(r.get(metric, float("nan")))]
        mean_row[metric] = f"{np.mean(vals):.4f}" if vals else ""
        std_row[metric]  = f"{np.std(vals):.4f}"  if vals else ""

    with open(summary_path, "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=fieldnames)
        w.writeheader()
        for row in all_results:
            w.writerow({k: row.get(k, "") for k in fieldnames})
        if len(all_results) > 1:
            w.writerow(mean_row)
            w.writerow(std_row)

    if len(all_results) > 1:
        print("\n===== K-Fold Summary =====")
        for metric in metrics_cols:
            print(f"  {metric}: {mean_row[metric]} ± {std_row[metric]}")
        print(f"  저장: {summary_path}")


if __name__ == "__main__":
    main()
