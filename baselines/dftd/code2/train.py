"""
DFTD Training Pipeline (Algorithm 1 in the paper)

Stage 1: Train M_RAD + M_IID jointly on modality-complete data
Stage 2: Freeze M_RAD, fine-tune M_IID on modality-incomplete data

Loss functions:
  L_total = L^rel + L^spe + L_M_IID   (Eq. 23)
  L^rel   = weighted MI maximization for inter-modality relevant (Eq. 3-6)
  L^spe   = L^spe_MI - L^a_adv - L^b_adv  (Eq. 14)
  L_M_IID = L_CE(s) + L_CE(t) + α·L^P_Dis + β·L^F_Dis + L_LIT  (Eq. 22)
"""

import argparse
import csv
import json
import os
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score

from m_rad import M_RAD
from m_iid import M_IID
from dataset import MultimodalDataset


# ═══════════════════════════════════════════════════════════════════════════════
# Loss helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _weighted_mi_loss(disc, x, regions, weights):
    """JSD-based MI estimation, weighted by region importance.
    Minimising this loss ⇒ maximising MI (cooperative, not adversarial).

    Args:
        disc:    Discriminator(x_dim + r_dim)
        x:       [B, x_dim]     representation (e.g. c_b)
        regions: [B, N, r_dim]  region features
        weights: [N]            learnable region weights
    """
    B, N, R = regions.shape
    x_dim = x.size(1)

    x_exp = x.unsqueeze(1).expand(B, N, x_dim).reshape(B * N, x_dim)
    r_real = regions.reshape(B * N, R)

    idx = torch.randperm(B, device=x.device)
    r_fake = regions[idx].reshape(B * N, R)

    score_real = disc(x_exp, r_real).view(B, N)
    score_fake = disc(x_exp, r_fake).view(B, N)

    loss_real = F.binary_cross_entropy_with_logits(
        score_real, torch.ones_like(score_real), reduction='none')
    loss_fake = F.binary_cross_entropy_with_logits(
        score_fake, torch.zeros_like(score_fake), reduction='none')

    per_region = (loss_real + loss_fake).mean(dim=0)          # [N]
    weighted = (per_region * weights.abs()).sum() / N
    return weighted


def compute_L_rel(m_rad, c_a, c_b, r_a, r_b):
    """L^rel: MI maximisation between c and cross-modal regions (Eq. 6).
    S^b_c maximises MI(c_b, r_a) weighted by ω_a
    S^a_c maximises MI(c_a, r_b) weighted by ω_b
    """
    loss_bc = _weighted_mi_loss(m_rad.S_b_c, c_b, r_a, m_rad.omega_a)
    loss_ac = _weighted_mi_loss(m_rad.S_a_c, c_a, r_b, m_rad.omega_b)
    return loss_bc + loss_ac


def compute_L_spe_mi(m_rad, f_a, f_b, r_a, r_b):
    """L^spe_MI: MI maximisation between f and same-modal regions (Eq. 7-9).
    S^a_s maximises MI(f_a, r_a) weighted by ω_a
    S^b_s maximises MI(f_b, r_b) weighted by ω_b
    """
    loss_as = _weighted_mi_loss(m_rad.S_a_s, f_a, r_a, m_rad.omega_a)
    loss_bs = _weighted_mi_loss(m_rad.S_b_s, f_b, r_b, m_rad.omega_b)
    return loss_as + loss_bs


def compute_L_adv_D(disc, c, s):
    """Adversarial discriminator loss (update D only, Eq. 12).
    'Real' = independent (shuffled c, s)  → label 1
    'Fake' = paired (joint c, s)          → label 0
    """
    idx = torch.randperm(c.size(0), device=c.device)
    score_ind = disc(c[idx].detach(), s.detach())    # independent
    score_jnt = disc(c.detach(), s.detach())          # joint

    loss = (F.binary_cross_entropy_with_logits(score_ind, torch.ones_like(score_ind)) +
            F.binary_cross_entropy_with_logits(score_jnt, torch.zeros_like(score_jnt)))
    return loss


def compute_L_adv_enc(disc, c, s):
    """Encoder adversarial loss (fool D, minimise MI between c and s).
    Encoder wants D to output 1 for paired → c, s become independent.
    """
    score_paired = disc(c, s)
    return F.binary_cross_entropy_with_logits(
        score_paired, torch.ones_like(score_paired))


def compute_L_M_IID(iid_out, labels, alpha, beta, K):
    """Full M_IID loss (Eq. 22).
    L_M_IID = L_CE(s) + L_CE(t) + α·L^P_Dis + β·L^F_Dis + L_LIT
    """
    s_logits = iid_out['s_logits']
    t_logits = iid_out['t_logits']
    s_features = iid_out['s_features']
    t_features = iid_out['t_features']
    lit_loss = iid_out['lit_loss']

    # Cross-entropy classification
    loss_ce_s = F.cross_entropy(s_logits, labels)
    loss_ce_t = F.cross_entropy(t_logits, labels)

    # Soft-label distillation (Eq. 20): D_KL(p̂_s ‖ p̂_t)
    log_p_t = F.log_softmax(t_logits.detach() / K, dim=1)
    p_s = F.softmax(s_logits / K, dim=1)
    loss_kd = F.kl_div(log_p_t, p_s, reduction='batchmean') * (K * K)

    # Feature distillation (Eq. 21): Σ ‖φ(o^t_i) − φ(o^s_i)‖₂
    loss_fd = sum(
        torch.norm(F.normalize(sf, dim=1) - F.normalize(tf.detach(), dim=1),
                    p=2, dim=1).mean()
        for sf, tf in zip(s_features, t_features)
    )

    return loss_ce_s + loss_ce_t + alpha * loss_kd + beta * loss_fd + lit_loss


# ═══════════════════════════════════════════════════════════════════════════════
# Training / evaluation loops
# ═══════════════════════════════════════════════════════════════════════════════

def train_stage1(m_rad, m_iid, loader, opt_main, opt_D, args):
    """Stage 1: train on modality-complete data."""
    m_rad.train()
    m_iid.train()
    total_loss = 0.0

    for i, (t1, pet, labels) in enumerate(loader):
        t1 = t1.to(args.device)
        pet = pet.to(args.device)
        labels = labels.to(args.device)

        # ── Forward ──────────────────────────────────────────────────────
        rad = m_rad(t1, pet)
        c_a, s_a, f_a, r_a = rad['c_a'], rad['s_a'], rad['f_a'], rad['r_a']
        c_b, s_b, f_b, r_b = rad['c_b'], rad['s_b'], rad['f_b'], rad['r_b']

        iid = m_iid(f_a, c_a, f_b=f_b, c_b=c_b)

        # ── Step 1: update adversarial discriminators D_s ────────────────
        loss_D = compute_L_adv_D(m_rad.D_a_s, c_a, s_a) + \
                 compute_L_adv_D(m_rad.D_b_s, c_b, s_b)
        opt_D.zero_grad()
        loss_D.backward(retain_graph=True)
        opt_D.step()

        # ── Step 2: update everything else ──────────────────────────────
        loss_rel = compute_L_rel(m_rad, c_a, c_b, r_a, r_b)
        loss_spe_mi = compute_L_spe_mi(m_rad, f_a, f_b, r_a, r_b)
        loss_adv_enc = compute_L_adv_enc(m_rad.D_a_s, c_a, s_a) + \
                       compute_L_adv_enc(m_rad.D_b_s, c_b, s_b)
        loss_miid = compute_L_M_IID(iid, labels, args.alpha, args.beta, args.K)

        loss_main = loss_rel + loss_spe_mi + loss_adv_enc + loss_miid

        opt_main.zero_grad()
        loss_main.backward()
        opt_main.step()

        total_loss += loss_main.item()
        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{len(loader)}] loss={loss_main.item():.4f} "
                  f"(rel={loss_rel.item():.3f} spe={loss_spe_mi.item():.3f} "
                  f"adv_enc={loss_adv_enc.item():.3f} miid={loss_miid.item():.3f})")

    return total_loss / max(len(loader), 1)


def train_stage2(m_rad, m_iid, loader, opt_iid, args):
    """Stage 2: fine-tune M_IID on modality-incomplete data (M_RAD frozen)."""
    m_rad.eval()
    m_iid.train()
    total_loss = 0.0

    for t1, _pet, labels in loader:
        t1 = t1.to(args.device)
        labels = labels.to(args.device)

        with torch.no_grad():
            rad = m_rad(t1)   # only modality a
        f_a, c_a = rad['f_a'], rad['c_a']

        iid = m_iid(f_a, c_a, f_b=None, c_b=None)
        loss = compute_L_M_IID(iid, labels, args.alpha, args.beta, args.K)

        opt_iid.zero_grad()
        loss.backward()
        opt_iid.step()

        total_loss += loss.item()

    return total_loss / max(len(loader), 1)


@torch.no_grad()
def evaluate(m_rad, m_iid, loader, args, use_student=True):
    """Evaluate using student branch (mono-modality inference)."""
    m_rad.eval()
    m_iid.eval()
    all_probs, all_labels = [], []

    for t1, pet, labels in loader:
        t1 = t1.to(args.device)
        labels = labels.to(args.device)

        # Use both modalities if available for teacher, only a for student
        if pet is not None and pet[0] is not None:
            pet = pet.to(args.device)
            rad = m_rad(t1, pet)
            f_b, c_b = rad['f_b'], rad['c_b']
        else:
            rad = m_rad(t1)
            f_b, c_b = None, None

        f_a, c_a = rad['f_a'], rad['c_a']
        iid = m_iid(f_a, c_a, f_b=f_b, c_b=c_b)

        logits = iid['s_logits'] if use_student else iid['t_logits']
        probs = F.softmax(logits, dim=1)[:, 1]
        all_probs.append(probs.cpu())
        all_labels.append(labels.cpu())

    all_probs = torch.cat(all_probs).numpy()
    all_labels = torch.cat(all_labels).numpy()
    auc = roc_auc_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0.0
    preds = (all_probs > 0.5).astype(int)
    acc = accuracy_score(all_labels, preds)
    sen = float(preds[all_labels == 1].sum() / max(all_labels.sum(), 1))
    spe = float((1 - preds[all_labels == 0]).sum() / max((1 - all_labels).sum(), 1))
    bacc = (sen + spe) / 2
    f1 = f1_score(all_labels, preds, zero_division=0)

    return dict(auc=auc, acc=acc, sen=sen, spe=spe, bacc=bacc, f1=f1)


def collate_fn(batch):
    """Custom collate: handle None PET."""
    t1s, pets, labels = zip(*batch)
    t1s = torch.stack(t1s)
    labels = torch.stack(labels)
    if any(p is None for p in pets):
        pets = None
    else:
        pets = torch.stack(pets)
    return t1s, pets, labels


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description='DFTD Training')
    p.add_argument('--csv',      default=None,
                   help='Training CSV (required unless --test-only)')
    p.add_argument('--val-csv',  default=None,
                   help='Validation CSV (required unless --test-only)')
    p.add_argument('--test-csv', default=None)
    p.add_argument('--epochs-s1', type=int, default=100, help='Max epochs for stage 1')
    p.add_argument('--epochs-s2', type=int, default=100, help='Max epochs for stage 2')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--lr',       type=float, default=1e-3)
    p.add_argument('--alpha',    type=float, default=1.0, help='Feature distillation weight')
    p.add_argument('--beta',     type=float, default=0.05, help='Soft-label distillation weight')
    p.add_argument('--K',        type=float, default=1.0, help='Temperature for soft labels')
    p.add_argument('--patience', type=int, default=50)
    p.add_argument('--gpu',      type=str, default='0')
    p.add_argument('--save-dir', type=str, default='../checkpoints_dftd')
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--pretrained-ckpt', type=str, default=None,
                   help='Path to a pretrained checkpoint (e.g. ADNC best_stage[12].pth). '
                        'Loaded into m_rad and m_iid (classifier included) before training.')
    p.add_argument('--test-only', action='store_true',
                   help='Skip training; load existing best ckpts in ckpt-dir and evaluate.')
    p.add_argument('--ckpt-dir', type=str, default=None,
                   help='Load ckpts from this dir instead of save-dir (test-only).')
    return p.parse_args()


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


def main():
    args = parse_args()
    args.device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.save_dir, exist_ok=True)

    # ── test-only: load existing ckpts, evaluate, save → return ──────────
    if args.test_only:
        assert args.test_csv, "--test-only requires --test-csv"
        run_test_eval(args)
        return

    assert args.csv and args.val_csv, "--csv and --val-csv are required for training"

    # ── Logging setup ─────────────────────────────────────────────────────
    log_fields = ['stage', 'epoch', 'train_loss',
                  'val_auc', 'val_acc', 'val_sen', 'val_spe', 'best']
    logger = Logger(os.path.join(args.save_dir, 'train_log.csv'), log_fields)

    # Save args
    with open(os.path.join(args.save_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)

    # ── Data ──────────────────────────────────────────────────────────────
    ds_complete   = MultimodalDataset(args.csv, mode='complete')
    ds_incomplete = MultimodalDataset(args.csv, mode='incomplete')
    ds_val        = MultimodalDataset(args.val_csv, mode='complete')

    loader_complete = DataLoader(
        ds_complete, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True, collate_fn=collate_fn)
    loader_incomplete = DataLoader(
        ds_incomplete, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True, collate_fn=collate_fn)
    loader_val = DataLoader(
        ds_val, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn)

    # ── Models ────────────────────────────────────────────────────────────
    m_rad = M_RAD().to(args.device)
    m_iid = M_IID(c_dim=M_RAD.C_DIM, f_dim=M_RAD.C_DIM + M_RAD.S_DIM).to(args.device)

    # ── Pretrained checkpoint (e.g. ADNC → MCI conversion transfer) ───────
    if args.pretrained_ckpt:
        ckpt = torch.load(args.pretrained_ckpt, map_location=args.device, weights_only=False)
        rad_missing, rad_unexpected = m_rad.load_state_dict(ckpt['m_rad'], strict=False)
        iid_missing, iid_unexpected = m_iid.load_state_dict(ckpt['m_iid'], strict=False)
        print(f"Loaded pretrained from {args.pretrained_ckpt}")
        if rad_missing or rad_unexpected:
            print(f"  m_rad missing={rad_missing} unexpected={rad_unexpected}")
        if iid_missing or iid_unexpected:
            print(f"  m_iid missing={iid_missing} unexpected={iid_unexpected}")

    # Separate optimisers for adversarial D and everything else
    d_params = set(id(p) for p in list(m_rad.D_a_s.parameters()) + list(m_rad.D_b_s.parameters()))
    main_params = [p for p in list(m_rad.parameters()) + list(m_iid.parameters()) if id(p) not in d_params]
    disc_params = [p for p in list(m_rad.D_a_s.parameters()) + list(m_rad.D_b_s.parameters())]

    opt_main = torch.optim.Adam(main_params, lr=args.lr)
    opt_D    = torch.optim.Adam(disc_params, lr=args.lr)

    # ── Stage 1: modality-complete training ───────────────────────────────
    print("\n" + "=" * 60)
    print("Stage 1: Joint M_RAD + M_IID on modality-complete data")
    print("=" * 60)
    best_auc, best_acc, patience_cnt = 0.0, 0.0, 0

    for epoch in range(1, args.epochs_s1 + 1):
        loss = train_stage1(m_rad, m_iid, loader_complete, opt_main, opt_D, args)
        metrics = evaluate(m_rad, m_iid, loader_val, args)
        print(f"[S1 Epoch {epoch}] loss={loss:.4f}  "
              f"AUC={metrics['auc']:.4f} ACC={metrics['acc']:.4f} "
              f"SEN={metrics['sen']:.4f} SPE={metrics['spe']:.4f}")

        is_best_auc = metrics['auc'] > best_auc
        is_best_acc = metrics['acc'] > best_acc
        if is_best_auc:
            best_auc = metrics['auc']
            torch.save({
                'm_rad': m_rad.state_dict(),
                'm_iid': m_iid.state_dict(),
                'epoch': epoch, 'auc': best_auc,
            }, os.path.join(args.save_dir, 'best_auc_stage1.pth'))
            print(f"  → saved best_auc (AUC={best_auc:.4f})")
        if is_best_acc:
            best_acc = metrics['acc']
            torch.save({
                'm_rad': m_rad.state_dict(),
                'm_iid': m_iid.state_dict(),
                'epoch': epoch, 'acc': best_acc,
            }, os.path.join(args.save_dir, 'best_acc_stage1.pth'))
            print(f"  → saved best_acc (ACC={best_acc:.4f})")

        if is_best_auc or is_best_acc:
            patience_cnt = 0
        else:
            patience_cnt += 1

        logger.log(dict(stage=1, epoch=epoch, train_loss=f"{loss:.4f}",
                        val_auc=f"{metrics['auc']:.4f}", val_acc=f"{metrics['acc']:.4f}",
                        val_sen=f"{metrics['sen']:.4f}", val_spe=f"{metrics['spe']:.4f}",
                        best='*' if (is_best_auc or is_best_acc) else ''))

        if patience_cnt >= args.patience:
            print(f"  Early stop at epoch {epoch}")
            break

    # Load best AUC stage 1 checkpoint for stage 2 init
    ckpt = torch.load(os.path.join(args.save_dir, 'best_auc_stage1.pth'), map_location=args.device, weights_only=False)
    m_rad.load_state_dict(ckpt['m_rad'])
    m_iid.load_state_dict(ckpt['m_iid'])

    # ── Stage 2: modality-incomplete fine-tuning ──────────────────────────
    if len(ds_incomplete) > 0:
        print("\n" + "=" * 60)
        print("Stage 2: Fine-tune M_IID on modality-incomplete data (M_RAD frozen)")
        print("=" * 60)

        for p in m_rad.parameters():
            p.requires_grad = False

        opt_iid = torch.optim.Adam(m_iid.parameters(), lr=args.lr)
        best_auc_s2, best_acc_s2, patience_cnt = best_auc, best_acc, 0

        for epoch in range(1, args.epochs_s2 + 1):
            loss = train_stage2(m_rad, m_iid, loader_incomplete, opt_iid, args)
            metrics = evaluate(m_rad, m_iid, loader_val, args)
            print(f"[S2 Epoch {epoch}] loss={loss:.4f}  "
                  f"AUC={metrics['auc']:.4f} ACC={metrics['acc']:.4f} "
                  f"SEN={metrics['sen']:.4f} SPE={metrics['spe']:.4f}")

            is_best_auc = metrics['auc'] > best_auc_s2
            is_best_acc = metrics['acc'] > best_acc_s2
            if is_best_auc:
                best_auc_s2 = metrics['auc']
                torch.save({
                    'm_rad': m_rad.state_dict(),
                    'm_iid': m_iid.state_dict(),
                    'epoch': epoch, 'auc': best_auc_s2,
                }, os.path.join(args.save_dir, 'best_auc_stage2.pth'))
                print(f"  → saved best_auc (AUC={best_auc_s2:.4f})")
            if is_best_acc:
                best_acc_s2 = metrics['acc']
                torch.save({
                    'm_rad': m_rad.state_dict(),
                    'm_iid': m_iid.state_dict(),
                    'epoch': epoch, 'acc': best_acc_s2,
                }, os.path.join(args.save_dir, 'best_acc_stage2.pth'))
                print(f"  → saved best_acc (ACC={best_acc_s2:.4f})")

            if is_best_auc or is_best_acc:
                patience_cnt = 0
            else:
                patience_cnt += 1

            logger.log(dict(stage=2, epoch=epoch, train_loss=f"{loss:.4f}",
                            val_auc=f"{metrics['auc']:.4f}", val_acc=f"{metrics['acc']:.4f}",
                            val_sen=f"{metrics['sen']:.4f}", val_spe=f"{metrics['spe']:.4f}",
                            best='*' if (is_best_auc or is_best_acc) else ''))

            if patience_cnt >= args.patience:
                print(f"  Early stop at epoch {epoch}")
                break
    else:
        print("\nNo modality-incomplete samples, skipping Stage 2.")

    # ── Test evaluation ─────────────────────────────────────────────
    if args.test_csv:
        run_test_eval(args)

    logger.close()
    print("\nDone.")


def run_test_eval(args):
    print("\n" + "=" * 60)
    print("Test Evaluation (best checkpoints)")
    print("=" * 60)

    ckpt_dir = args.ckpt_dir or args.save_dir
    stage_tag = 'stage2' if os.path.exists(
        os.path.join(ckpt_dir, 'best_auc_stage2.pth')) else 'stage1'

    test_results = {}
    for sel in ('best_auc', 'best_acc'):
        ckpt_path = os.path.join(ckpt_dir, f'{sel}_{stage_tag}.pth')
        if not os.path.exists(ckpt_path):
            print(f"[skip] {sel}: no ckpt at {ckpt_path}")
            continue
        ckpt_test = torch.load(ckpt_path, map_location=args.device, weights_only=False)
        m_rad_test = M_RAD().to(args.device)
        m_iid_test = M_IID(c_dim=M_RAD.C_DIM,
                           f_dim=M_RAD.C_DIM + M_RAD.S_DIM).to(args.device)
        m_rad_test.load_state_dict(ckpt_test['m_rad'])
        m_iid_test.load_state_dict(ckpt_test['m_iid'])
        best_epoch = int(ckpt_test.get('epoch', -1))
        print(f"\n-- {sel} (epoch {best_epoch}) --")

        sel_results = {}
        for mode, label in [('complete', 'Both T1+PET'), ('all', 'T1 only (student)')]:
            ds_test = MultimodalDataset(args.test_csv, mode=mode)
            if len(ds_test) == 0:
                continue
            loader_test = DataLoader(
                ds_test, batch_size=args.batch_size, shuffle=False,
                num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn)

            m_s = evaluate(m_rad_test, m_iid_test, loader_test, args, use_student=True)
            print(f"  [{label}] Student  → AUC={m_s['auc']:.4f}  ACC={m_s['acc']:.4f}  "
                  f"SEN={m_s['sen']:.4f}  SPE={m_s['spe']:.4f}  "
                  f"BACC={m_s['bacc']:.4f}  F1={m_s['f1']:.4f}")
            sel_results[f'{mode}_student'] = {
                'best_epoch': best_epoch,
                **{k: float(f"{v:.4f}") for k, v in m_s.items()},
            }

            if mode == 'complete':
                m_t = evaluate(m_rad_test, m_iid_test, loader_test, args, use_student=False)
                print(f"  [{label}] Teacher  → AUC={m_t['auc']:.4f}  ACC={m_t['acc']:.4f}  "
                      f"SEN={m_t['sen']:.4f}  SPE={m_t['spe']:.4f}  "
                      f"BACC={m_t['bacc']:.4f}  F1={m_t['f1']:.4f}")
                sel_results['complete_teacher'] = {
                    'best_epoch': best_epoch,
                    **{k: float(f"{v:.4f}") for k, v in m_t.items()},
                }
        test_results[sel] = sel_results

    with open(os.path.join(args.save_dir, 'test_results.json'), 'w') as f:
        json.dump(test_results, f, indent=2)
    print(f"\n  Results saved → {os.path.join(args.save_dir, 'test_results.json')}")


if __name__ == '__main__':
    main()
