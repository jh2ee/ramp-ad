"""Test-only re-evaluation for mci_conv_ft_5fold to add F1 (and bacc, loss).

Usage:
    CUDA_VISIBLE_DEVICES=3 python test_only_mci_conv_ft.py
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

from dataset import MultimodalADDataset, eval_collate_fn
from model import IMDL


@torch.no_grad()
def evaluate(model, dataloader, device):
    model.eval()
    all_preds, all_labels, all_probs, all_losses = [], [], [], []

    for groups in dataloader:
        for batch in groups:
            labels = batch['labels'].to(device)
            mri = batch.get('mri')
            pet = batch.get('pet')
            if mri is not None:
                mri = mri.to(device)
            if pet is not None:
                pet = pet.to(device)

            outputs = model(
                mri=mri if batch['has_mri'] else None,
                pet=pet if batch['has_pet'] else None,
            )
            logits = outputs['logits']
            loss = F.cross_entropy(logits, labels, reduction='sum')
            all_losses.append(loss.item())

            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(dim=1).cpu()

            all_preds.extend(preds.numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_prob = np.array(all_probs)
    n = len(y_true)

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
        'loss': loss_avg,
        'acc': acc,
        'auc': auc,
        'bacc': bacc,
        'sen': sen,
        'spe': spe,
        'f1': f1,
    }


def mean_std(values):
    arr = np.array(values, dtype=np.float64)
    mu = arr.mean()
    sd = arr.std(ddof=1) if len(arr) > 1 else 0.0
    return f"{mu:.4f} ± {sd:.4f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--result-dir', default='result/mci_conv_ft_5fold')
    p.add_argument('--folds', nargs='+', default=['fold1', 'fold2', 'fold3', 'fold4', 'fold5'])
    p.add_argument('--batch-size', type=int, default=6)
    p.add_argument('--num-workers', type=int, default=4)
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[device] {device}')

    summary = {}
    metric_keys = ['loss', 'acc', 'auc', 'bacc', 'sen', 'spe', 'f1']
    agg = {tag: {k: [] for k in metric_keys} for tag in ['best_auc', 'best_acc']}

    for fold in args.folds:
        fold_dir = os.path.join(args.result_dir, fold)
        fold_results = {}

        for tag, ckpt_name in [('best_auc', 'best_auc_model.pth'),
                                ('best_acc', 'best_acc_model.pth')]:
            ckpt_path = os.path.join(fold_dir, ckpt_name)
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            ckpt_args = ckpt['args']

            model = IMDL(
                embed_dim=ckpt_args.get('embed_dim', 64),
                num_heads=ckpt_args.get('num_heads', 8),
                mlp_dim=ckpt_args.get('mlp_dim', 256),
                num_classes=ckpt_args.get('num_classes', 2),
            ).to(device)
            model.load_state_dict(ckpt['model_state_dict'])

            test_csv = ckpt_args['test_csv']
            test_dataset = MultimodalADDataset(test_csv, mode='all')
            test_loader = DataLoader(
                test_dataset, batch_size=args.batch_size, shuffle=False,
                num_workers=args.num_workers, collate_fn=eval_collate_fn,
            )

            m = evaluate(model, test_loader, device)
            print(f'[{fold}/{tag}] epoch={ckpt["epoch"]:3d} | '
                  + ' | '.join(f'{k}:{m[k]:.4f}' for k in metric_keys))

            fold_results[tag] = {
                'best_epoch': int(ckpt['epoch']),
                **{f'test_{k}': float(f'{m[k]:.4f}') for k in metric_keys},
            }
            for k in metric_keys:
                agg[tag][k].append(m[k])

        # overwrite per-fold result with extended metrics
        out_json = os.path.join(fold_dir, 'test_result.json')
        with open(out_json, 'w') as f:
            json.dump(fold_results, f, indent=2)
        print(f'  -> wrote {out_json}')
        summary[fold] = fold_results

    summary['mean_std'] = {
        tag: {f'test_{k}': mean_std(agg[tag][k]) for k in metric_keys}
        for tag in ['best_auc', 'best_acc']
    }

    out_summary = os.path.join(args.result_dir, 'test_result_summary.json')
    with open(out_summary, 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f'\n[summary] -> {out_summary}')
    print(json.dumps(summary['mean_std'], indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
