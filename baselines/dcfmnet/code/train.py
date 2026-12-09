import argparse
import csv
import json
import os
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score
from dataset import MultimodalDataset
from fdm import fdm
from fmm import fmm
from ddm import ddm


class Logger:
    """CSV logger that writes one row per epoch."""
    def __init__(self, path, fieldnames):
        self.path = path
        self.fieldnames = fieldnames
        self.file = open(path, 'w', newline='')
        self.writer = csv.DictWriter(self.file, fieldnames=fieldnames)
        self.writer.writeheader()
        self.file.flush()

    def log(self, row):
        self.writer.writerow(row)
        self.file.flush()

    def close(self):
        self.file.close()


def parse_args():
    parser = argparse.ArgumentParser(description='DCFMnet Training')
    # Data
    parser.add_argument('--csv', type=str, required=True, help='Train CSV path')
    parser.add_argument('--val-csv', type=str, required=True, help='Val CSV path')
    parser.add_argument('--test-csv', type=str, default=None, help='Test CSV path')
    # Training
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-5)
    # Loss weights (paper: alpha=beta=gamma=1.0)
    parser.add_argument('--lambda-rec', type=float, default=1.0,
                        help='Weight for FDM losses (L_f + L_rec_fdm + L_rec_fmm)')
    parser.add_argument('--lambda-vq', type=float, default=1.0,
                        help='Weight for FMM losses (L_codebook + L_match)')
    parser.add_argument('--lambda-cls', type=float, default=1.0,
                        help='Weight for DDM disease classification loss')
    # Device
    parser.add_argument('--gpu', type=str, default='0', help='GPU id(s), e.g. "0" or "0,1"')
    # Save
    parser.add_argument('--save-dir', type=str, default='../checkpoints')
    parser.add_argument('--num-workers', type=int, default=4)
    # Pretrained checkpoint (load FDM/FMM/DDM incl. classifier; e.g. ADNC → MCI conv)
    parser.add_argument('--pretrained-ckpt', type=str, default=None,
                        help='Path to a pretrained checkpoint (e.g. ADNC best_model.pth). '
                             'Loaded into fdm/fmm/ddm (classifier included) before training.')
    return parser.parse_args()


def train_one_epoch(fdm_model, fmm_model, ddm_model, loader,
                    optimizer, criterion_rec, criterion_cls, args):
    fdm_model.train()
    fmm_model.train()
    ddm_model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for i, (t1, pet, labels) in enumerate(loader):
        t1 = t1.to(args.device[0])
        pet = pet.to(args.device[0])
        labels = labels.to(args.device[0])

        # --- Stage 1: FDM forward ---
        com_m, com_p, spe_m, spe_p, rec_mri_1, rec_pet_1, rec_mri_2, rec_pet_2 = fdm_model(t1, pet)

        # Disentangle loss L_f = ||com_m - com_p|| / ||spe_m - spe_p||
        norm_com = torch.norm(com_m - com_p, p=2, dim=1).mean()
        norm_spe = torch.norm(spe_m - spe_p, p=2, dim=1).mean()
        loss_f = norm_com / (norm_spe + 1e-8)

        # Reconstruction losses (FDM): self + cross reconstruction
        loss_rec_fdm = (
            criterion_rec(rec_mri_1, t1) + criterion_rec(rec_pet_1, pet) +
            criterion_rec(rec_mri_2, t1) + criterion_rec(rec_pet_2, pet)
        )

        # --- Stage 2: FMM forward ---
        # FMM needs batch_size >= 2 for contrastive pairing logic
        if t1.size(0) < 2:
            continue

        rec_mri_1_q, rec_pet_1_q, rec_mri_2_q, rec_pet_2_q, logits_spe, logits_com, vq_loss = fmm_model(
            t1, com_m, com_p, spe_m, spe_p
        )

        # Reconstruction losses (FMM): verify quantized features can reconstruct
        loss_rec_fmm = (
            criterion_rec(rec_mri_1_q, t1) + criterion_rec(rec_pet_1_q, pet) +
            criterion_rec(rec_mri_2_q, t1) + criterion_rec(rec_pet_2_q, pet)
        )

        # Feature matching labels: 1 = matched (same subject), 0 = mismatched (cross-paired)
        match_labels = torch.cat([
            torch.ones(2, device=args.device[0]),
            torch.zeros(2, device=args.device[0])
        ]).unsqueeze(1)  # (4, 1)

        loss_match = (
            criterion_cls(logits_spe, match_labels) +
            criterion_cls(logits_com, match_labels)
        )

        # --- Stage 3: DDM forward (disease classification) ---
        logits_ddm = ddm_model(com_m, com_p, spe_m, spe_p)  # (B, 1)
        loss_cls = criterion_cls(logits_ddm, labels.unsqueeze(1))

        # Total loss: L = lambda_rec * L_fdm + lambda_vq * L_fmm + lambda_cls * L_cla
        loss = (
            args.lambda_rec * (loss_f + loss_rec_fdm + loss_rec_fmm) +
            args.lambda_vq * (vq_loss + loss_match) +
            args.lambda_cls * loss_cls
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        # Accuracy from DDM (disease classification)
        preds = (logits_ddm.detach() > 0.5).float().squeeze()
        total_correct += (preds == labels).sum().item()
        total_samples += t1.size(0)

        if (i + 1) % 10 == 0:
            print(f"  Step [{i+1}/{len(loader)}] Loss: {loss.item():.4f}")

    avg_loss = total_loss / max(len(loader), 1)
    acc = total_correct / max(total_samples, 1) * 100
    return avg_loss, acc


@torch.no_grad()
def evaluate(fdm_model, fmm_model, ddm_model, loader, criterion_rec, criterion_cls, args):
    fdm_model.eval()
    fmm_model.eval()
    ddm_model.eval()

    total_loss = 0.0
    all_probs, all_labels = [], []

    for t1, pet, labels in loader:
        t1 = t1.to(args.device[0])
        pet = pet.to(args.device[0])
        labels = labels.to(args.device[0])

        com_m, com_p, spe_m, spe_p, rec_mri_1, rec_pet_1, rec_mri_2, rec_pet_2 = fdm_model(t1, pet)

        norm_com = torch.norm(com_m - com_p, p=2, dim=1).mean()
        norm_spe = torch.norm(spe_m - spe_p, p=2, dim=1).mean()
        loss_f = norm_com / (norm_spe + 1e-8)

        loss_rec_fdm = (
            criterion_rec(rec_mri_1, t1) + criterion_rec(rec_pet_1, pet) +
            criterion_rec(rec_mri_2, t1) + criterion_rec(rec_pet_2, pet)
        )

        if t1.size(0) < 2:
            continue

        rec_mri_1_q, rec_pet_1_q, rec_mri_2_q, rec_pet_2_q, logits_spe, logits_com, vq_loss = fmm_model(
            t1, com_m, com_p, spe_m, spe_p
        )

        loss_rec_fmm = (
            criterion_rec(rec_mri_1_q, t1) + criterion_rec(rec_pet_1_q, pet) +
            criterion_rec(rec_mri_2_q, t1) + criterion_rec(rec_pet_2_q, pet)
        )

        match_labels = torch.cat([
            torch.ones(2, device=args.device[0]),
            torch.zeros(2, device=args.device[0])
        ]).unsqueeze(1)

        loss_match = (
            criterion_cls(logits_spe, match_labels) +
            criterion_cls(logits_com, match_labels)
        )

        logits_ddm = ddm_model(com_m, com_p, spe_m, spe_p)
        loss_cls = criterion_cls(logits_ddm, labels.unsqueeze(1))

        loss = (
            args.lambda_rec * (loss_f + loss_rec_fdm + loss_rec_fmm) +
            args.lambda_vq * (vq_loss + loss_match) +
            args.lambda_cls * loss_cls
        )
        total_loss += loss.item()

        all_probs.append(logits_ddm.squeeze().cpu())
        all_labels.append(labels.cpu())

    avg_loss = total_loss / max(len(loader), 1)

    if len(all_probs) == 0:
        return avg_loss, 0.0

    all_probs = torch.cat(all_probs).numpy()
    all_labels = torch.cat(all_labels).numpy()
    preds = (all_probs > 0.5).astype(int)
    acc = accuracy_score(all_labels, preds) * 100
    return avg_loss, acc


@torch.no_grad()
def evaluate_full(fdm_model, ddm_model, loader, args):
    """Full evaluation with AUC, ACC, SEN, SPE using FDM + DDM only."""
    fdm_model.eval()
    ddm_model.eval()

    all_probs, all_labels = [], []

    for t1, pet, labels in loader:
        t1 = t1.to(args.device[0])
        pet = pet.to(args.device[0])
        labels = labels.to(args.device[0])

        com_m, com_p, spe_m, spe_p, *_ = fdm_model(t1, pet)
        logits_ddm = ddm_model(com_m, com_p, spe_m, spe_p)

        all_probs.append(logits_ddm.view(-1).cpu())
        all_labels.append(labels.cpu())

    if len(all_probs) == 0:
        return dict(auc=0, acc=0, sen=0, spe=0)

    all_probs = torch.cat(all_probs).numpy()
    all_labels = torch.cat(all_labels).numpy()

    auc = roc_auc_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0.0
    preds = (all_probs > 0.5).astype(int)
    acc = accuracy_score(all_labels, preds)
    sen = preds[all_labels == 1].sum() / max(all_labels.sum(), 1)
    spe = (1 - preds[all_labels == 0]).sum() / max((1 - all_labels).sum(), 1)

    return dict(auc=auc, acc=acc, sen=sen, spe=spe)


def main():
    args = parse_args()

    # Device setup
    gpu_ids = [int(x) for x in args.gpu.split(',')]
    args.device = [torch.device(f'cuda:{gpu_ids[0]}')]
    if len(gpu_ids) > 1:
        args.device.append(torch.device(f'cuda:{gpu_ids[1]}'))
    else:
        args.device.append(args.device[0])

    os.makedirs(args.save_dir, exist_ok=True)

    # ── Logging setup ─────────────────────────────────────────────────────
    log_fields = ['epoch', 'train_loss', 'train_acc',
                  'val_loss', 'val_acc', 'best']
    logger = Logger(os.path.join(args.save_dir, 'train_log.csv'), log_fields)

    with open(os.path.join(args.save_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)

    # Data
    train_ds = MultimodalDataset(args.csv, require_both=True)
    val_ds = MultimodalDataset(args.val_csv, require_both=True)

    # batch_size must be >= 2 for FMM contrastive pairing, drop_last ensures this
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True, drop_last=True)

    # Models
    fdm_model = fdm(args).to(args.device[0])
    fmm_model = fmm(args).to(args.device[0])
    ddm_model = ddm(args).to(args.device[0])

    # ── Pretrained checkpoint (e.g. ADNC → MCI conversion transfer) ───────
    if args.pretrained_ckpt:
        ckpt = torch.load(args.pretrained_ckpt, map_location=args.device[0], weights_only=False)
        fdm_missing, fdm_unexpected = fdm_model.load_state_dict(ckpt['fdm_state_dict'], strict=False)
        fmm_missing, fmm_unexpected = fmm_model.load_state_dict(ckpt['fmm_state_dict'], strict=False)
        ddm_missing, ddm_unexpected = ddm_model.load_state_dict(ckpt['ddm_state_dict'], strict=False)
        print(f"Loaded pretrained from {args.pretrained_ckpt}")
        if fdm_missing or fdm_unexpected:
            print(f"  fdm missing={fdm_missing} unexpected={fdm_unexpected}")
        if fmm_missing or fmm_unexpected:
            print(f"  fmm missing={fmm_missing} unexpected={fmm_unexpected}")
        if ddm_missing or ddm_unexpected:
            print(f"  ddm missing={ddm_missing} unexpected={ddm_unexpected}")

    # Optimizer (joint training of all three modules)
    params = (list(fdm_model.parameters()) +
              list(fmm_model.parameters()) +
              list(ddm_model.parameters()))
    optimizer = torch.optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Loss
    criterion_rec = nn.MSELoss()
    criterion_cls = nn.BCELoss()

    best_val_loss = float('inf')

    for epoch in range(1, args.epochs + 1):
        print(f"\n=== Epoch {epoch}/{args.epochs} ===")

        train_loss, train_acc = train_one_epoch(
            fdm_model, fmm_model, ddm_model, train_loader, optimizer,
            criterion_rec, criterion_cls, args
        )
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")

        val_loss, val_acc = evaluate(
            fdm_model, fmm_model, ddm_model, val_loader,
            criterion_rec, criterion_cls, args
        )
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

        scheduler.step()

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'fdm_state_dict': fdm_model.state_dict(),
                'fmm_state_dict': fmm_model.state_dict(),
                'ddm_state_dict': ddm_model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
            }, os.path.join(args.save_dir, 'best_model.pth'))
            print(f"  -> Best model saved (val_loss={val_loss:.4f})")

        logger.log(dict(epoch=epoch, train_loss=f"{train_loss:.4f}",
                        train_acc=f"{train_acc:.2f}",
                        val_loss=f"{val_loss:.4f}", val_acc=f"{val_acc:.2f}",
                        best='*' if is_best else ''))

        # Save every 10 epochs
        if epoch % 10 == 0:
            torch.save({
                'epoch': epoch,
                'fdm_state_dict': fdm_model.state_dict(),
                'fmm_state_dict': fmm_model.state_dict(),
                'ddm_state_dict': ddm_model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, os.path.join(args.save_dir, f'checkpoint_epoch{epoch}.pth'))

    # ── Test evaluation ─────────────────────────────────────────────
    if args.test_csv:
        print(f"\n{'='*50}")
        print("Test Evaluation (best checkpoint)")
        print('='*50)

        ckpt_test = torch.load(
            os.path.join(args.save_dir, 'best_model.pth'), map_location=args.device[0], weights_only=False)
        fdm_model.load_state_dict(ckpt_test['fdm_state_dict'])
        fmm_model.load_state_dict(ckpt_test['fmm_state_dict'])
        ddm_model.load_state_dict(ckpt_test['ddm_state_dict'])

        test_ds = MultimodalDataset(args.test_csv, require_both=True)
        if len(test_ds) > 0:
            test_loader = DataLoader(
                test_ds, batch_size=args.batch_size, shuffle=False,
                num_workers=args.num_workers, pin_memory=True, drop_last=False)

            test_loss, test_acc = evaluate(
                fdm_model, fmm_model, ddm_model, test_loader,
                criterion_rec, criterion_cls, args)
            m = evaluate_full(fdm_model, ddm_model, test_loader, args)
            print(f"Test Loss: {test_loss:.4f}")
            print(f"Test AUC:  {m['auc']:.4f}")
            print(f"Test ACC:  {m['acc']:.4f}")
            print(f"Test SEN:  {m['sen']:.4f}")
            print(f"Test SPE:  {m['spe']:.4f}")

            test_results = {k: float(f"{v:.4f}") for k, v in m.items()}
            test_results['test_loss'] = float(f"{test_loss:.4f}")
            with open(os.path.join(args.save_dir, 'test_results.json'), 'w') as f:
                json.dump(test_results, f, indent=2)
            print(f"\n  Results saved → {os.path.join(args.save_dir, 'test_results.json')}")
        else:
            print("No test samples with both T1 and PET.")

    logger.close()
    print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")


if __name__ == '__main__':
    main()
