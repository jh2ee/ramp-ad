"""
3MT Training Script

Usage (holdout):
    CUDA_VISIBLE_DEVICES=3 python train.py \
        --csv      /path/to/train.csv \
        --val-csv  /path/to/val.csv \
        --test-csv /path/to/test.csv \
        --batch-size 2 --epochs 100 --lr 1e-4 \
        --save-dir result/experiment_name \
        --gpu 0

Usage (cross-validation):
    for FOLD in 1 2 3 4 5; do
        CUDA_VISIBLE_DEVICES=5 python train.py \
            --csv     folds/fold${FOLD}_train.csv \
            --val-csv folds/fold${FOLD}_test.csv \
            --test-csv folds/fold${FOLD}_test.csv \
            --epochs 100 --batch-size 4 --lr 2e-4 \
            --gpu 0 \
            --save-dir result/crossval/fold${FOLD}
    done
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from data.dataset import ADNIDataset, adni_collate_fn
from models.model_3mt import ThreeMT
from utils.augmentation import MRIAugmentation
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
    """CSV logger (one row per epoch), same style as DCFMnet."""

    def __init__(self, path: str, fieldnames: list):
        self.file   = open(path, "w", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=fieldnames)
        self.writer.writeheader()
        self.file.flush()

    def log(self, row: dict):
        self.writer.writerow(row)
        self.file.flush()

    def close(self):
        self.file.close()


def build_missing_mask(batch: dict, device: torch.device) -> dict:
    """Extract per-modality missing masks from batch dict."""
    return {
        "T1":  batch["T1_missing"].to(device),
        "PET": batch["PET_missing"].to(device),
    }


# ─────────────────────────────────────────────────────────────────────────────
# One epoch
# ─────────────────────────────────────────────────────────────────────────────

def run_epoch(
    model:     ThreeMT,
    loader:    DataLoader,
    optimizer: optim.Optimizer | None,
    device:    torch.device,
    aux_weight: float,
    training:  bool,
) -> dict:
    model.train(training)
    total_loss = 0.0
    all_labels, all_probs = [], []

    with torch.set_grad_enabled(training):
        for batch in loader:
            labels = batch["label"].to(device)

            inputs = {
                "T1":  batch["T1"].to(device),
                "PET": batch["PET"].to(device),
            }

            # During training: MDrop inside the model handles missing data.
            # During evaluation: pass actual missing flags so missing
            # modalities are zeroed regardless of MDrop state.
            missing = build_missing_mask(batch, device) if not training else None

            outputs = model(inputs, missing_mask=missing)
            loss    = ThreeMT.compute_loss(outputs, labels, aux_weight)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.size(0)
            probs = torch.softmax(outputs["logits"], dim=-1)[:, 1]
            all_labels.append(labels.cpu().numpy())
            all_probs.append(probs.detach().cpu().numpy())

    all_labels = np.concatenate(all_labels)
    all_probs  = np.concatenate(all_probs)
    metrics    = compute_metrics(all_labels, all_probs)
    metrics["loss"] = total_loss / max(len(loader.dataset), 1)
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    set_seed(args.seed)

    # ── Device ────────────────────────────────────────────────────────────
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    os.makedirs(args.save_dir, exist_ok=True)
    with open(os.path.join(args.save_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    # ── Datasets ──────────────────────────────────────────────────────────
    aug = MRIAugmentation(flip_prob=0.5, noise_std=0.01)

    train_ds = ADNIDataset(args.csv,     transform=aug,  mode="all")
    val_ds   = ADNIDataset(args.val_csv, transform=None, mode="all")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, collate_fn=adni_collate_fn,
        pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=adni_collate_fn,
        pin_memory=True,
    )

    # ── Model ──────────────────────────────────────────────────────────────
    model = ThreeMT(
        dim=args.dim, nhead=args.nhead, num_classes=2,
        dropout=args.dropout, img_embed_dim=args.img_embed_dim,
        p_mdrop=args.p_mdrop,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {n_params:,}")

    # ── Pretrained checkpoint (e.g. ADNC → MCI conversion transfer) ────────
    if args.pretrained_ckpt:
        ckpt = torch.load(args.pretrained_ckpt, map_location=device, weights_only=False)
        state = ckpt.get("model_state", ckpt)
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"Loaded pretrained from {args.pretrained_ckpt}")
        if missing:
            print(f"  missing keys: {missing}")
        if unexpected:
            print(f"  unexpected keys: {unexpected}")

    # ── Optimizer ──────────────────────────────────────────────────────────
    optimizer = optim.Adam(model.parameters(), lr=args.lr,
                           weight_decay=args.weight_decay)

    # ── Logger ─────────────────────────────────────────────────────────────
    log_fields = ["epoch", "train_loss", "train_acc", "train_auc",
                  "val_loss",   "val_acc",   "val_auc",   "best"]
    logger = Logger(os.path.join(args.save_dir, "train_log.csv"), log_fields)

    # ── Training loop ──────────────────────────────────────────────────────
    best_val_auc = 0.0

    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, optimizer, device,
                       args.aux_weight, training=True)
        va = run_epoch(model, val_loader,   optimizer=None, device=device,
                       aux_weight=args.aux_weight, training=False)

        is_best = va["auc"] > best_val_auc
        if is_best:
            best_val_auc = va["auc"]
            torch.save(
                {"epoch": epoch, "model_state": model.state_dict(),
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

        if epoch % 10 == 0:
            torch.save(
                {"epoch": epoch, "model_state": model.state_dict()},
                os.path.join(args.save_dir, f"checkpoint_epoch{epoch}.pth"),
            )

    print(f"\nBest val AUC: {best_val_auc:.4f}")

    # ── Test evaluation ────────────────────────────────────────────────────
    if args.test_csv:
        _test_eval(model, args, device, logger)

    logger.close()


def _test_eval(model: ThreeMT, args, device: torch.device, logger):
    print(f"\n{'='*50}\nTest Evaluation (best checkpoint)\n{'='*50}")

    ckpt = torch.load(os.path.join(args.save_dir, "best_model.pth"),
                      map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    test_ds = ADNIDataset(args.test_csv, transform=None, mode="all")
    if len(test_ds) == 0:
        print("No test samples found.")
        return

    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=adni_collate_fn,
        pin_memory=True,
    )

    m = run_epoch(model, test_loader, optimizer=None, device=device,
                  aux_weight=args.aux_weight, training=False)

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
# CLI (matches DCFMnet interface)
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="3MT Training")

    # Data (same flags as DCFMnet)
    p.add_argument("--csv",       required=True, help="Train CSV")
    p.add_argument("--val-csv",   required=True, help="Validation CSV")
    p.add_argument("--test-csv",  default=None,  help="Test CSV (optional)")

    # Training
    p.add_argument("--epochs",      type=int,   default=100)
    p.add_argument("--batch-size",  type=int,   default=2)
    p.add_argument("--lr",          type=float, default=1e-4)
    p.add_argument("--weight-decay",type=float, default=1e-5)
    p.add_argument("--aux-weight",  type=float, default=1.0,
                   help="Weight for auxiliary CMT losses")

    # Model
    p.add_argument("--dim",           type=int,   default=512)
    p.add_argument("--nhead",         type=int,   default=8)
    p.add_argument("--dropout",       type=float, default=0.1)
    p.add_argument("--img-embed-dim", type=int,   default=256,
                   help="CNN intermediate channel size (paper: 256)")
    p.add_argument("--p-mdrop",       type=float, default=0.5,
                   help="Modality dropout probability (paper: 0.5)")

    # Device & I/O (same as DCFMnet)
    p.add_argument("--gpu",         type=str, default="0")
    p.add_argument("--save-dir",    type=str, default="result/3mt")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed",        type=int, default=42)

    # Pretrained checkpoint (load full model incl. classifier; e.g. ADNC → MCI conv)
    p.add_argument("--pretrained-ckpt", type=str, default=None,
                   help="Path to a pretrained checkpoint (e.g. ADNC best_model.pth). "
                        "Loaded into the model (classifier included) before training.")

    args = p.parse_args()
    # Normalise hyphen → underscore for attribute access
    args.val_csv      = args.val_csv
    args.test_csv     = args.test_csv
    args.batch_size   = args.batch_size
    args.weight_decay = args.weight_decay
    args.aux_weight   = args.aux_weight
    args.img_embed_dim = args.img_embed_dim
    args.p_mdrop      = args.p_mdrop
    args.save_dir     = args.save_dir
    args.num_workers  = args.num_workers
    return args


if __name__ == "__main__":
    main()
