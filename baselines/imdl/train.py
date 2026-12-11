"""
IMDL Training Script

Training protocol (from paper):
    - 80 epochs, Adam optimizer, lr=0.0001
    - 4 complete + 2 incomplete subjects per mini-batch
    - λ=0.01 (VAE KL weight), τ=0.07 (contrastive temperature)
    - α=1, β=1, γ=1 (loss weights)
    - k=7 (top-k for multi-instance attention rectification)

Usage (5-fold cross-validation):
    for FOLD in 1 2 3 4 5; do
        python train.py \
            --train-csv /path/to/fold${FOLD}_train.csv \
            --test-csv  /path/to/fold${FOLD}_test.csv \
            --gpu 0 \
            --out-dir result/fold${FOLD}
    done
"""

import os
import json
import argparse
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix

from model import IMDL
from losses import compute_total_loss
from dataset import (
    MultimodalADDataset,
    IMDLBatchSampler,
    imdl_collate_fn,
    eval_collate_fn,
)


def parse_args():
    parser = argparse.ArgumentParser(description='IMDL Training')

    # Data (CSV-based, matching existing pipeline)
    parser.add_argument('--train-csv', type=str, required=True,
                        help='Training CSV (phase,ptid,visit,label,t1_path,pet_path,snp)')
    parser.add_argument('--val-csv', type=str, default=None,
                        help='Validation CSV (same format)')
    parser.add_argument('--test-csv', type=str, default=None,
                        help='Test CSV (same format)')

    # Model
    parser.add_argument('--embed-dim', type=int, default=64)
    parser.add_argument('--num-heads', type=int, default=8)
    parser.add_argument('--mlp-dim', type=int, default=256)
    parser.add_argument('--num-classes', type=int, default=2)

    # Training
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--batch-size', type=int, default=6,
                        help='Total batch size (n_complete + n_incomplete)')
    parser.add_argument('--n-complete', type=int, default=4,
                        help='Complete subjects per batch')
    parser.add_argument('--n-incomplete', type=int, default=2,
                        help='Incomplete subjects per batch')
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--patience', type=int, default=30,
                        help='Early stopping patience (0 = disabled)')

    # Loss hyper-parameters (Eq. 5, 6, 12)
    parser.add_argument('--lambda-kl', type=float, default=0.01)
    parser.add_argument('--tau', type=float, default=0.07)
    parser.add_argument('--alpha', type=float, default=1.0)
    parser.add_argument('--beta', type=float, default=1.0)
    parser.add_argument('--gamma', type=float, default=1.0)
    parser.add_argument('--topk', type=int, default=7)

    # Misc
    parser.add_argument('--out-dir', type=str, default='./result')
    parser.add_argument('--log-dir', type=str, default=None)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)

    # Pretrained checkpoint (load full model incl. classifier; e.g. ADNC → MCI conv)
    parser.add_argument('--pretrained-ckpt', type=str, default=None,
                        help='Path to a pretrained checkpoint (e.g. ADNC best_model.pth). '
                             'Loaded into the model (classifier included) before training.')
    parser.add_argument('--test-only', action='store_true',
                        help='Skip training; load existing best ckpts in out-dir and evaluate.')
    parser.add_argument('--eval-modality', type=str, default='both',
                        choices=['both', 't1', 'pet'],
                        help='Force modality during evaluation: both / t1-only / pet-only')
    parser.add_argument('--result-name', type=str, default='test_result.json',
                        help='Output JSON filename (for test-only multi-eval).')

    return parser.parse_args()


# ============================================================
# Training
# ============================================================
def train_one_epoch(model, dataloader, optimizer, device, args):
    model.train()
    epoch_losses = {}
    n_batches = 0

    for complete, incomplete_list in dataloader:
        mri_c = complete['mri'].to(device)
        pet_c = complete['pet'].to(device)
        labels_c = complete['labels'].to(device)

        outputs_complete = model(mri=mri_c, pet=pet_c)

        # Forward each incomplete modality group
        inc_outputs = []
        inc_labels = []
        for inc in incomplete_list:
            lab = inc['labels'].to(device)
            mri_i = inc.get('mri')
            pet_i = inc.get('pet')
            if mri_i is not None:
                mri_i = mri_i.to(device)
            if pet_i is not None:
                pet_i = pet_i.to(device)
            out = model(
                mri=mri_i if inc['has_mri'] else None,
                pet=pet_i if inc['has_pet'] else None,
            )
            inc_outputs.append(out)
            inc_labels.append(lab)

        total_loss, loss_dict = compute_total_loss(
            model=model,
            outputs_complete=outputs_complete,
            incomplete_outputs_list=inc_outputs,
            labels_complete=labels_c,
            incomplete_labels_list=inc_labels,
            alpha=args.alpha,
            beta=args.beta,
            gamma=args.gamma,
            lambda_kl=args.lambda_kl,
            tau=args.tau,
            k=args.topk,
        )

        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        for key, val in loss_dict.items():
            epoch_losses[key] = epoch_losses.get(key, 0) + val
        n_batches += 1

    for key in epoch_losses:
        epoch_losses[key] /= max(n_batches, 1)
    return epoch_losses


# ============================================================
# Evaluation
# ============================================================
@torch.no_grad()
def evaluate(model, dataloader, device, eval_modality='both'):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    # eval_collate_fn returns a list of modality-grouped dicts per batch
    for groups in dataloader:
        for batch in groups:
            labels = batch['labels']
            mri = batch.get('mri')
            pet = batch.get('pet')
            if mri is not None:
                mri = mri.to(device)
            if pet is not None:
                pet = pet.to(device)

            use_mri = batch['has_mri'] and eval_modality != 'pet'
            use_pet = batch['has_pet'] and eval_modality != 't1'
            if not use_mri and not use_pet:
                continue  # When forcing a single modality, skip samples missing that modality
            outputs = model(
                mri=mri if use_mri else None,
                pet=pet if use_pet else None,
            )
            probs = torch.softmax(outputs['logits'], dim=1)
            preds = probs.argmax(dim=1).cpu()

            all_preds.extend(preds.numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    acc = accuracy_score(all_labels, all_preds)
    tn, fp, fn, tp = confusion_matrix(all_labels, all_preds, labels=[0, 1]).ravel()
    sen = tp / (tp + fn) if (tp + fn) > 0 else 0
    spe = tn / (tn + fp) if (tn + fp) > 0 else 0
    bacc = (sen + spe) / 2
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    f1 = 2 * prec * sen / (prec + sen) if (prec + sen) > 0 else 0
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        auc = 0.0

    return {'acc': acc, 'sen': sen, 'spe': spe, 'bacc': bacc, 'f1': f1, 'auc': auc}


# ============================================================
# Main
# ============================================================
def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # ---- Datasets ----
    print("\n[Data]")
    train_dataset = MultimodalADDataset(args.train_csv, mode='all')

    val_dataset = None
    if args.val_csv:
        val_dataset = MultimodalADDataset(args.val_csv, mode='all')

    test_dataset = None
    if args.test_csv:
        test_dataset = MultimodalADDataset(args.test_csv, mode='all')

    # ---- DataLoaders ----
    train_sampler = IMDLBatchSampler(
        train_dataset,
        n_complete=args.n_complete,
        n_incomplete=args.n_incomplete,
        shuffle=True,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        collate_fn=imdl_collate_fn,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    val_loader = None
    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset, batch_size=args.batch_size, shuffle=False,
            collate_fn=eval_collate_fn,
            num_workers=args.num_workers, pin_memory=True,
        )

    test_loader = None
    if test_dataset is not None:
        test_loader = DataLoader(
            test_dataset, batch_size=args.batch_size, shuffle=False,
            collate_fn=eval_collate_fn,
            num_workers=args.num_workers, pin_memory=True,
        )

    # ---- Model ----
    model = IMDL(
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        mlp_dim=args.mlp_dim,
        num_classes=args.num_classes,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[Model] IMDL | params: {n_params:,}")

    # ── Pretrained checkpoint (e.g. ADNC → MCI conversion transfer) ───────
    if args.pretrained_ckpt:
        ckpt = torch.load(args.pretrained_ckpt, map_location=device, weights_only=False)
        state = ckpt.get('model_state_dict', ckpt)
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"Loaded pretrained from {args.pretrained_ckpt}")
        if missing:
            print(f"  missing keys: {missing}")
        if unexpected:
            print(f"  unexpected keys: {unexpected}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # ---- Output dirs ----
    os.makedirs(args.out_dir, exist_ok=True)
    log_dir = args.log_dir or os.path.join(args.out_dir, 'log')
    os.makedirs(log_dir, exist_ok=True)

    log_file = open(os.path.join(log_dir, 'train.log'), 'w')

    def log(msg):
        print(msg)
        log_file.write(msg + '\n')
        log_file.flush()

    # ---- test-only: skip training, load best ckpt and run evaluation only ----
    if args.test_only:
        assert test_loader is not None, '--test-only requires --test-csv'
        test_results = {}
        for tag, ckpt_name in [('best_auc', 'best_auc_model.pth'),
                               ('best_acc', 'best_acc_model.pth')]:
            ckpt_path = os.path.join(args.out_dir, ckpt_name)
            if not os.path.exists(ckpt_path):
                log(f"[test-only] {tag} ckpt not found: {ckpt_path}, skip")
                continue
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt['model_state_dict'])
            log(f"[test-only] Loaded {tag} (epoch={ckpt.get('epoch','-')}) modality={args.eval_modality}")
            m = evaluate(model, test_loader, device, eval_modality=args.eval_modality)
            log(f"[Test/{tag}/{args.eval_modality}] ACC:{m['acc']:.4f} SEN:{m['sen']:.4f} "
                f"SPE:{m['spe']:.4f} BACC:{m['bacc']:.4f} F1:{m['f1']:.4f} AUC:{m['auc']:.4f}")
            test_results[tag] = {
                'best_epoch': int(ckpt.get('epoch', -1)),
                'eval_modality': args.eval_modality,
                **{k: float(f"{v:.4f}") for k, v in m.items()},
            }
        out_path = os.path.join(args.out_dir, args.result_name)
        with open(out_path, 'w') as f:
            json.dump(test_results, f, indent=2)
        log(f"Results → {out_path}")
        log_file.close()
        return

    # ---- Training loop ----
    log(f"\n[Training] epochs={args.epochs} lr={args.lr} "
        f"batch={args.n_complete}+{args.n_incomplete} "
        f"alpha={args.alpha} beta={args.beta} gamma={args.gamma}")

    best_auc = 0.0
    best_acc = 0.0
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_losses = train_one_epoch(model, train_loader, optimizer, device, args)
        elapsed = time.time() - t0

        loss_str = ' | '.join(f'{k}: {v:.4f}' for k, v in train_losses.items())
        log(f"[Epoch {epoch:3d}/{args.epochs}] ({elapsed:.1f}s) {loss_str}")

        # Validation
        if val_loader is not None:
            metrics = evaluate(model, val_loader, device)
            log(f"  Val >> ACC: {metrics['acc']:.4f} | SEN: {metrics['sen']:.4f} | "
                f"SPE: {metrics['spe']:.4f} | BACC: {metrics['bacc']:.4f} | "
                f"F1: {metrics['f1']:.4f} | AUC: {metrics['auc']:.4f}")

            improved = False
            if metrics['auc'] > best_auc:
                best_auc = metrics['auc']
                improved = True
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'metrics': metrics,
                    'args': vars(args),
                }, os.path.join(args.out_dir, 'best_auc_model.pth'))
                log(f"  ** Best AUC model saved (AUC: {best_auc:.4f})")
            if metrics['acc'] > best_acc:
                best_acc = metrics['acc']
                improved = True
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'metrics': metrics,
                    'args': vars(args),
                }, os.path.join(args.out_dir, 'best_acc_model.pth'))
                log(f"  ** Best ACC model saved (ACC: {best_acc:.4f})")

            if improved:
                patience_counter = 0
            else:
                patience_counter += 1
                if args.patience > 0 and patience_counter >= args.patience:
                    log(f"  Early stopping at epoch {epoch} (patience={args.patience})")
                    break

    log(f"\nTraining complete. Best val AUC: {best_auc:.4f} | Best val ACC: {best_acc:.4f}")

    # ---- Final test ----
    if test_loader is not None:
        test_results = {}
        for tag, ckpt_name in [('best_auc', 'best_auc_model.pth'),
                               ('best_acc', 'best_acc_model.pth')]:
            ckpt_path = os.path.join(args.out_dir, ckpt_name)
            if not os.path.exists(ckpt_path):
                continue
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt['model_state_dict'])
            log(f"Loaded {tag} model from epoch {ckpt['epoch']}")

            test_metrics = evaluate(model, test_loader, device)
            log(f"[Test/{tag}] ACC: {test_metrics['acc']:.4f} | SEN: {test_metrics['sen']:.4f} | "
                f"SPE: {test_metrics['spe']:.4f} | BACC: {test_metrics['bacc']:.4f} | "
                f"F1: {test_metrics['f1']:.4f} | AUC: {test_metrics['auc']:.4f}")
            test_results[tag] = {
                'best_epoch': int(ckpt['epoch']),
                **{k: float(f"{v:.4f}") for k, v in test_metrics.items()},
            }

        with open(os.path.join(args.out_dir, 'test_result.json'), 'w') as f:
            json.dump(test_results, f, indent=2)
        log(f"\n  Results saved → {os.path.join(args.out_dir, 'test_result.json')}")

    log_file.close()


if __name__ == '__main__':
    main()
