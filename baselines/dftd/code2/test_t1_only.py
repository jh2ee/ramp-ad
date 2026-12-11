"""DFTD T1-only inference (5-fold).

DFTD's student branch is designed to classify using T1 alone even for samples with
missing PET ([train.py:evaluate]). This script loads a trained ckpt as-is, forces all
samples' PET to None (masking), then evaluates using the student branch logits.

PET-only is not supported because m_rad takes t1 as the primary (f_a) in an asymmetric structure.

Usage:
    CUDA_VISIBLE_DEVICES=3 python test_t1_only.py \
        --result-dir result/mci_conv_5fold \
        --ckpt-name best_stage2.pth
"""
import os
import json
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, roc_auc_score, confusion_matrix,
    f1_score, balanced_accuracy_score,
)

from m_rad import M_RAD
from m_iid import M_IID
from dataset import MultimodalDataset


def collate_fn(batch):
    """Same as train.py collate_fn — returns None when some PET entries are None."""
    t1s, pets, labels = zip(*batch)
    t1s = torch.stack(t1s)
    labels = torch.stack(labels)
    if any(p is None for p in pets):
        pets = None
    else:
        pets = torch.stack(pets)
    return t1s, pets, labels


@torch.no_grad()
def evaluate_t1_only(m_rad, m_iid, loader, device):
    """Force pet=None for all samples -> evaluate using student branch logits."""
    m_rad.eval()
    m_iid.eval()
    all_probs, all_labels, all_losses = [], [], []

    for t1, _pet_ignored, labels in loader:
        t1 = t1.to(device)
        labels = labels.to(device)

        # Ignore PET — student branch only
        rad = m_rad(t1)
        f_a, c_a = rad['f_a'], rad['c_a']
        iid = m_iid(f_a, c_a, f_b=None, c_b=None)
        logits = iid['s_logits']

        loss = F.cross_entropy(logits, labels, reduction='sum')
        all_losses.append(loss.item())
        probs = F.softmax(logits, dim=1)[:, 1]
        all_probs.append(probs.cpu())
        all_labels.append(labels.cpu())

    y_prob = torch.cat(all_probs).numpy()
    y_true = torch.cat(all_labels).numpy()
    y_pred = (y_prob > 0.5).astype(int)
    n = len(y_true)

    if n == 0:
        return {k: 0.0 for k in ('loss', 'acc', 'auc', 'bacc', 'sen', 'spe', 'f1')} | {'n_eval': 0}

    acc = accuracy_score(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sen = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spe = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    try:
        auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc = 0.0
    f1 = f1_score(y_true, y_pred, average='binary', zero_division=0)
    bacc = balanced_accuracy_score(y_true, y_pred)
    loss_avg = float(np.sum(all_losses) / max(n, 1))

    return {
        'n_eval': int(n),
        'loss': loss_avg, 'acc': acc, 'auc': auc, 'bacc': bacc,
        'sen': sen, 'spe': spe, 'f1': f1,
    }


def mean_std(values):
    arr = np.array(values, dtype=np.float64)
    mu = arr.mean()
    sd = arr.std(ddof=1) if len(arr) > 1 else 0.0
    return f'{mu:.4f} ± {sd:.4f}'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--result-dir', required=True,
                   help='5-fold result directory (e.g. result/mci_conv_5fold)')
    p.add_argument('--ckpt-names', nargs='+', default=['best_stage2.pth'],
                   help='ckpt filenames to evaluate (default: best_stage2.pth). '
                        'e.g. best_stage2.pth best_stage1.pth best_acc_stage1.pth best_auc_stage1.pth')
    p.add_argument('--folds', nargs='+',
                   default=['fold1', 'fold2', 'fold3', 'fold4', 'fold5'])
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--mode', default='all', choices=['all', 'complete', 'incomplete'],
                   help='dataset filtering. all=all, complete=both present, incomplete=T1 only (PET irrelevant)')
    p.add_argument('--out-tag', default='t1_only', help='output JSON prefix')
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[device] {device}')
    print(f'[modality] T1-only (PET forced to None)')

    metric_keys = ['loss', 'acc', 'auc', 'bacc', 'sen', 'spe', 'f1']
    summary = {}
    # Accumulate fold results per ckpt
    agg = {ck: {k: [] for k in metric_keys} for ck in args.ckpt_names}

    for fold in args.folds:
        fold_dir = os.path.join(args.result_dir, fold)
        args_path = os.path.join(fold_dir, 'args.json')
        if not os.path.exists(args_path):
            print(f'[{fold}] args.json not found — skip')
            continue

        with open(args_path) as f:
            train_args = json.load(f)
        test_csv = train_args.get('test_csv') or train_args.get('val_csv')
        if not test_csv:
            print(f'[{fold}] no test_csv/val_csv in args.json — skip')
            continue

        ds_test = MultimodalDataset(test_csv, mode=args.mode)
        loader = DataLoader(
            ds_test, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, collate_fn=collate_fn,
        )

        fold_results = {}
        for ckpt_name in args.ckpt_names:
            ckpt_path = os.path.join(fold_dir, ckpt_name)
            if not os.path.exists(ckpt_path):
                print(f'[{fold}] {ckpt_name} not found — skip')
                continue

            m_rad = M_RAD().to(device)
            m_iid = M_IID(c_dim=M_RAD.C_DIM, f_dim=M_RAD.C_DIM + M_RAD.S_DIM).to(device)
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            m_rad.load_state_dict(ckpt['m_rad'])
            m_iid.load_state_dict(ckpt['m_iid'])

            m = evaluate_t1_only(m_rad, m_iid, loader, device)
            tag = ckpt_name.replace('.pth', '')
            print(f'[{fold}/{tag}] n={m["n_eval"]} | '
                  + ' | '.join(f'{k}:{m[k]:.4f}' for k in metric_keys))

            fold_results[tag] = {
                'ckpt': ckpt_name,
                'n_eval': m['n_eval'],
                **{f'test_{k}': float(f'{m[k]:.4f}') for k in metric_keys},
            }
            for k in metric_keys:
                agg[ckpt_name][k].append(m[k])

        if fold_results:
            out_json = os.path.join(fold_dir, f'{args.out_tag}_result.json')
            with open(out_json, 'w') as f:
                json.dump(fold_results, f, indent=2)
            print(f'  -> wrote {out_json}')
            summary[fold] = fold_results

    summary['mean_std'] = {
        ck.replace('.pth', ''): {
            'n_folds': len(agg[ck]['acc']),
            **{f'test_{k}': mean_std(agg[ck][k]) for k in metric_keys if agg[ck][k]}
        }
        for ck in args.ckpt_names if agg[ck]['acc']
    }

    out_summary = os.path.join(args.result_dir, f'{args.out_tag}_summary.json')
    with open(out_summary, 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f'\n[summary] -> {out_summary}')
    print(json.dumps(summary['mean_std'], indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
