"""
MADDi Training Script — 3-modality (T1 MRI + PET + SNP), fair-comparison variant.

The paper's MADDi trains three shallow Dense/Conv encoders + SA+BA fusion
end-to-end.  This script keeps the fusion faithful but swaps the encoders for
our shared pretrained trunks — the same ones used by `3MT.train_multi.py`.

Encoders (all fully fine-tuned, matching 3MT):
    T1  : adclip.ImageEncoderBioMedCLIP2D  (loads SSL ckpt)
    PET : adclip.ImageEncoderBioMedCLIP2D  (loads SSL ckpt)
    SNP : adclip.TextEncoderDNABERTLSTM    (loads DNABERT dir + LSTM ckpt)

Full-modality training only (T1 + PET + SNP all present).

Usage (mirrors 3MT/train_multi.py):
    CUDA_VISIBLE_DEVICES=5 python train_multi.py \
        --csv      /path/to/train.csv \
        --val-csv  /path/to/val.csv  \
        --test-csv /path/to/test.csv \
        --snp-pt-path        /nasdata2/jh2ee/data/dataset/10gene.pt \
        --t1-ckpt            /nasdata4/rsw/7_Progressive/checkpoints/ssl/biomedclip/2D/lienar_1011/ssl_checkpoint_epoch_50.pth \
        --pet-ckpt           /nasdata4/jh2ee/Multimodal/biomedclip/ckp/0305/trial-1/ssl_checkpoint_epoch_350.pth \
        --snp-dnabert-dir    /nasdata4/0_kkh/8_gene/6_final/0_code/0_final_DNA_BERT/DNABERT/examples/ADNI_623_gene_SNP_windowsize_0k_after_4-mer/checkpoint-230000 \
        --snp-dnabert-config /nasdata4/0_kkh/8_gene/1_DNA_BERT/DNABERT/src/transformers/diploid-config/bert-config-4/config.json \
        --snp-lstm-ckpt      /nasdata4/0_kkh/8_gene/6_final/0_code/1_LSTM_representation/1_final_lstm_result/windowsize_0k_after_4-mer/windowsize_0k_after_4-mer_checkpoint-230000_state_dict_loss_mean_4.pt \
        --batch-size 4 --epochs 100 --lr 1e-4 \
        --save-dir result/maddi_multimodal --gpu 0
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
from typing import Dict

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from data.dataset_multimodal import (
    build_full_modality_dataset, build_collate_fn, resolve_gene_order,
)
from models.model_maddi_multi import MADDiMultiModal, build_adclip_maddi
from utils.metrics import compute_metrics


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Logger:
    def __init__(self, path: str, fieldnames):
        self.file = open(path, "w", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=fieldnames)
        self.writer.writeheader()
        self.file.flush()

    def log(self, row):
        self.writer.writerow(row); self.file.flush()

    def close(self):
        self.file.close()


def _batch_to_model_inputs(batch: dict, device: torch.device):
    """
    Map the adclip collate output → MADDi `inputs` dict + `missing_mask` dict
    (identical layout to 3MT so the model wrappers are interchangeable).
    """
    inputs = {
        "T1":  batch["t1"].to(device),
        "PET": batch["pet"].to(device),
        "SNP": {
            "input_ids":      batch["snp_input_ids"].to(device),
            "attention_mask": batch["snp_attention_mask"].to(device),
        },
    }
    missing = {
        "T1":  batch["missing_t1"].to(device),
        "PET": batch["missing_pet"].to(device),
        "SNP": batch["missing_snp"].to(device),
    }
    return inputs, missing


# ─────────────────────────────────────────────────────────────────────────────
# One epoch
# ─────────────────────────────────────────────────────────────────────────────

def run_epoch(
    model: MADDiMultiModal,
    loader: DataLoader,
    optimizer,
    device: torch.device,
    training: bool,
    grad_clip: float = 0.0,
) -> dict:
    model.train(training)
    total_loss = 0.0
    all_labels, all_probs = [], []
    n_seen = 0

    with torch.set_grad_enabled(training):
        for batch in loader:
            labels = batch["label"].to(device)
            inputs, missing = _batch_to_model_inputs(batch, device)

            # Full-modality only → all-False missing at both train / eval.
            # We still pass the mask at eval for correctness / forced-missing
            # scenarios that may be added later.
            outputs = model(
                inputs, missing_mask=None if training else missing,
            )
            loss = MADDiMultiModal.compute_loss(outputs, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                if grad_clip and grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            total_loss += loss.item() * labels.size(0)
            n_seen += labels.size(0)
            probs = torch.softmax(outputs["logits"], dim=-1)[:, 1]
            all_labels.append(labels.cpu().numpy())
            all_probs.append(probs.detach().cpu().numpy())

    labels = np.concatenate(all_labels)
    probs = np.concatenate(all_probs)
    metrics = compute_metrics(labels, probs)
    metrics["loss"] = total_loss / max(n_seen, 1)
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    os.makedirs(args.save_dir, exist_ok=True)
    with open(os.path.join(args.save_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    # ── SNP gene order (from .pt) & tokenizer ─────────────────────────────
    gene_list, num_genes = resolve_gene_order(args.snp_pt_path, args.snp_gene_list)
    print(f"SNP genes ({num_genes}): {gene_list}")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.snp_dnabert_dir)

    t1_size = tuple(args.t1_img_size)
    pet_size = tuple(args.pet_img_size)

    # ── Datasets & loaders ────────────────────────────────────────────────
    # Train can include missing-modal samples (--train-filter-mode);
    # val/test kept full-modal by default to preserve a clean evaluation set.
    train_ds = build_full_modality_dataset(
        args.csv, args.snp_pt_path, t1_size, pet_size,
        apply_t1_transform=True, apply_pet_transform=True,
        snp_gene_list=gene_list, adclip_repo=args.adclip_repo,
        filter_mode=args.train_filter_mode,
    )
    val_ds = build_full_modality_dataset(
        args.val_csv, args.snp_pt_path, t1_size, pet_size,
        apply_t1_transform=True, apply_pet_transform=True,
        snp_gene_list=gene_list, adclip_repo=args.adclip_repo,
        filter_mode=args.val_filter_mode,
    )

    collate = build_collate_fn(
        tokenizer=tokenizer, max_gene_len=args.snp_max_gene_len,
        t1_img_size=t1_size, pet_img_size=pet_size, num_genes=num_genes,
        adclip_repo=args.adclip_repo,
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, collate_fn=collate,
        pin_memory=True, drop_last=(len(train_ds) >= args.batch_size),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate,
        pin_memory=True,
    )

    # ── Model ──────────────────────────────────────────────────────────────
    model = build_adclip_maddi(
        dim=args.dim, num_heads=args.nhead, key_dim=args.key_dim,
        num_classes=2, dropout=args.dropout, mode=args.mode, p_mdrop=args.p_mdrop,
        t1_ckpt=args.t1_ckpt, pet_ckpt=args.pet_ckpt,
        t1_img_size=t1_size, pet_img_size=pet_size,
        biomedclip_model_name=args.biomedclip_model_name,
        hook_layer=args.hook_layer,
        snp_dnabert_dir=args.snp_dnabert_dir,
        snp_dnabert_config=args.snp_dnabert_config,
        snp_lstm_ckpt=args.snp_lstm_ckpt,
        snp_from_tf=args.snp_from_tf,
        snp_hidden_dim=args.snp_lstm_hidden_dim,
        snp_n_layers=args.snp_lstm_num_layers,
        snp_dropout=args.snp_lstm_dropout,
        snp_num_genes=num_genes,
        snp_gene_chunk=args.snp_gene_chunk,
        snp_freeze_bert=False,          # full fine-tune — matches 3MT
        adclip_repo=args.adclip_repo,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params:,}")

    # Gradient checkpointing on image encoders — MADDi runs all 3 encoders in
    # parallel (vs 3MT's cascade), so activation memory is the dominant cost.
    if args.grad_ckp:
        for mod_name in ("T1", "PET"):
            if mod_name not in model.embeddings:
                continue
            enc = model.embeddings[mod_name]
            if hasattr(enc, "enable_grad_checkpointing"):
                enc.enable_grad_checkpointing()
                print(f"  [grad-ckp] enabled on {mod_name} encoder")

    # ── Optional pretrained checkpoint ─────────────────────────────────────
    if args.pretrained_ckpt:
        ckpt = torch.load(args.pretrained_ckpt, map_location=device, weights_only=False)
        state = ckpt.get("model_state", ckpt)
        missing_k, unexpected_k = model.load_state_dict(state, strict=False)
        print(f"Loaded MADDi ckpt from {args.pretrained_ckpt}")
        if missing_k:    print(f"  missing keys: {len(missing_k)}")
        if unexpected_k: print(f"  unexpected keys: {len(unexpected_k)}")

    # ── Optimizer ──────────────────────────────────────────────────────────
    optimizer = optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
    )

    log_fields = ["epoch", "train_loss", "train_acc", "train_auc",
                  "val_loss",   "val_acc",   "val_auc",   "best"]
    logger = Logger(os.path.join(args.save_dir, "train_log.csv"), log_fields)

    # ── Training loop ──────────────────────────────────────────────────────
    best_val_auc = 0.0

    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, optimizer, device,
                       training=True, grad_clip=args.grad_clip)
        va = run_epoch(model, val_loader, optimizer=None, device=device,
                       training=False)

        is_best = va["auc"] > best_val_auc
        if is_best:
            best_val_auc = va["auc"]
            torch.save(
                {"epoch": epoch,
                 "model_state": model.state_dict(),
                 "optimizer_state": optimizer.state_dict(),
                 "val_metrics": va},
                os.path.join(args.save_dir, "best_model.pth"),
            )

        print(
            f"Epoch [{epoch:3d}/{args.epochs}] "
            f"Train loss={tr['loss']:.4f} acc={tr['accuracy']:.4f} auc={tr['auc']:.4f} | "
            f"Val   loss={va['loss']:.4f} acc={va['accuracy']:.4f} auc={va['auc']:.4f}"
            + (" *" if is_best else "")
        )
        logger.log(dict(
            epoch=epoch,
            train_loss=f"{tr['loss']:.4f}", train_acc=f"{tr['accuracy']:.4f}",
            train_auc=f"{tr['auc']:.4f}",
            val_loss=f"{va['loss']:.4f}",   val_acc=f"{va['accuracy']:.4f}",
            val_auc=f"{va['auc']:.4f}",
            best="*" if is_best else "",
        ))

        if epoch % args.ckpt_every == 0:
            torch.save(
                {"epoch": epoch, "model_state": model.state_dict()},
                os.path.join(args.save_dir, f"checkpoint_epoch{epoch}.pth"),
            )

    print(f"\nBest val AUC: {best_val_auc:.4f}")

    # ── Test evaluation ────────────────────────────────────────────────────
    if args.test_csv:
        _test_eval(model, args, device, tokenizer, gene_list, num_genes,
                   t1_size, pet_size, collate)

    logger.close()


def _test_eval(model, args, device, tokenizer, gene_list, num_genes,
               t1_size, pet_size, collate):
    print(f"\n{'='*50}\nTest Evaluation (best checkpoint)\n{'='*50}")

    ckpt = torch.load(os.path.join(args.save_dir, "best_model.pth"),
                      map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    test_ds = build_full_modality_dataset(
        args.test_csv, args.snp_pt_path, t1_size, pet_size,
        apply_t1_transform=True, apply_pet_transform=True,
        snp_gene_list=gene_list, adclip_repo=args.adclip_repo,
        filter_mode=args.test_filter_mode,
    )
    if len(test_ds) == 0:
        print("No full-modality test samples found."); return

    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate, pin_memory=True,
    )

    m = run_epoch(model, test_loader, optimizer=None, device=device,
                  training=False)

    print(f"Test  AUC : {m['auc']:.4f}")
    print(f"Test  ACC : {m['accuracy']:.4f}")
    print(f"Test  SEN : {m['sensitivity']:.4f}")
    print(f"Test  SPE : {m['specificity']:.4f}")

    results = {k: float(f"{v:.4f}") for k, v in m.items()}
    out_path = os.path.join(args.save_dir, "test_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved → {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="MADDi (T1+PET+SNP) training")

    # Data
    p.add_argument("--csv",      required=True)
    p.add_argument("--val-csv",  required=True)
    p.add_argument("--test-csv", default=None)
    p.add_argument("--snp-pt-path", required=True)
    p.add_argument("--snp-gene-list", nargs="*", default=None)

    # Encoders / ckpts
    p.add_argument("--t1-ckpt",  default=None)
    p.add_argument("--pet-ckpt", default=None)
    p.add_argument("--t1-img-size",  type=int, nargs=3, default=[128, 128, 128])
    p.add_argument("--pet-img-size", type=int, nargs=3, default=[128, 128, 128])
    p.add_argument("--biomedclip-model-name",
                   default="hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
    p.add_argument("--hook-layer", type=int, default=12)

    # SNP encoder
    p.add_argument("--snp-dnabert-dir",    required=True)
    p.add_argument("--snp-dnabert-config", required=True)
    p.add_argument("--snp-lstm-ckpt",      required=True)
    p.add_argument("--snp-from-tf", action="store_true")
    p.add_argument("--snp-lstm-hidden-dim", type=int, default=120)
    p.add_argument("--snp-lstm-num-layers", type=int, default=1)
    p.add_argument("--snp-lstm-dropout",    type=float, default=0.5)
    p.add_argument("--snp-gene-chunk",      type=int, default=32)
    p.add_argument("--snp-max-gene-len",    type=int, default=512)

    # MADDi fusion hyperparameters
    p.add_argument("--dim",      type=int, default=50,
                   help="MADDi fusion latent dim D (paper 50).")
    p.add_argument("--nhead",    type=int, default=4,
                   help="MHA heads inside fusion (paper 4). "
                        "With Keras-style MHA no --dim divisibility required.")
    p.add_argument("--key-dim",  type=int, default=None,
                   help="MHA key/query dim per head (paper 50). "
                        "Default: same as --dim.")
    p.add_argument("--dropout",  type=float, default=0.0,
                   help="Attention dropout inside fusion (paper 0.0).")
    p.add_argument("--mode",     type=str, default="MM_SA_BA",
                   choices=["MM_SA_BA", "MM_BA", "MM_SA", "None"],
                   help="MADDi fusion variant (paper best: MM_SA_BA).")
    p.add_argument("--p-mdrop",  type=float, default=0.0,
                   help="Modality dropout probability. MADDi paper: 0.0. "
                        "Set >0 only for ablation matching 3MT's behavior.")

    # Training
    p.add_argument("--epochs",       type=int,   default=100)
    p.add_argument("--batch-size",   type=int,   default=4)
    p.add_argument("--lr",           type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--grad-clip",    type=float, default=1.0)
    p.add_argument("--grad-ckp",     action="store_true",
                   help="Enable gradient checkpointing on image encoders "
                        "(needed for MADDi's parallel 3-encoder forward to fit "
                        "into 24GB at batch>=2).")

    # Device / I/O
    p.add_argument("--gpu",         type=str, default="0")
    p.add_argument("--save-dir",    type=str, default="result/maddi_multimodal")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed",        type=int, default=42)
    p.add_argument("--ckpt-every",  type=int, default=10)

    # Optional pretrained MADDi ckpt (resume / warm start)
    p.add_argument("--pretrained-ckpt", default=None)

    # adclip project location (auto-detects sibling directory by default)
    p.add_argument("--adclip-repo", default=None)

    # Missing-modality control (paper-fidelity default: full)
    p.add_argument("--train-filter-mode", type=str, default="full",
                   choices=["full", "imaging_full", "at_least_one", "all"],
                   help="Which samples to keep in train: full=T1+PET+SNP all present, "
                        "at_least_one=any modality present (missing zero-filled).")
    p.add_argument("--val-filter-mode",   type=str, default="full",
                   choices=["full", "imaging_full", "at_least_one", "all"])
    p.add_argument("--test-filter-mode",  type=str, default="full",
                   choices=["full", "imaging_full", "at_least_one", "all"])

    return p.parse_args()


if __name__ == "__main__":
    main()
