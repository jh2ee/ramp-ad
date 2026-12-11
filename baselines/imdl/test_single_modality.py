"""Test-only inference with a single modality input (T1 or PET).

Loads an existing multi-modal training ckpt as-is, then masks one modality to None
only during evaluation to measure single-modality performance.

Possible without extra training because IMDL.forward(mri, pet) takes both args as optional.

Usage:
    # Evaluate using T1 only
    python test_single_modality.py \
        --result-dir result/adnc_imdl_5fold \
        --modality t1

    # Evaluate using PET only, specifying ckpt names
    python test_single_modality.py \
        --result-dir result/mci_conv_ft_5fold \
        --modality pet \
        --ckpt-names best_auc_model.pth best_acc_model.pth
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
def evaluate(model, dataloader, device, modality: str):
    """modality ∈ {'t1', 'pet', 'both'}: 'both' is identical to the original."""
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

            # Single modality masking
            use_mri = batch['has_mri'] and modality in ('t1', 'both')
            use_pet = batch['has_pet'] and modality in ('pet', 'both')

            # Samples missing both modalities cannot be evaluated -> skip
            if not use_mri and not use_pet:
                continue

            outputs = model(
                mri=mri if use_mri else None,
                pet=pet if use_pet else None,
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

    if n == 0:
        return {k: 0.0 for k in ('loss', 'acc', 'auc', 'bacc', 'sen', 'spe', 'f1')}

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
    return f"{mu:.4f} ± {sd:.4f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--result-dir', required=True,
                   help='5-fold result directory (e.g. result/adnc_imdl_5fold)')
    p.add_argument('--modality', choices=['t1', 'pet', 'both'], required=True,
                   help='modality to use during inference')
    p.add_argument('--folds', nargs='+',
                   default=['fold1', 'fold2', 'fold3', 'fold4', 'fold5'])
    p.add_argument('--ckpt-names', nargs='+', default=['best_model.pth'],
                   help='list of ckpt filenames to evaluate (per directory). '
                        'e.g. best_model.pth / best_auc_model.pth best_acc_model.pth')
    p.add_argument('--batch-size', type=int, default=6)
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--out-tag', type=str, default=None,
                   help='output JSON file prefix (default: single_{modality})')
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[device] {device}')
    print(f'[modality] {args.modality}')

    out_tag = args.out_tag or f'single_{args.modality}'

    metric_keys = ['loss', 'acc', 'auc', 'bacc', 'sen', 'spe', 'f1']
    summary = {}
    agg = {ck: {k: [] for k in metric_keys} for ck in args.ckpt_names}

    for fold in args.folds:
        fold_dir = os.path.join(args.result_dir, fold)
        fold_results = {}

        for ckpt_name in args.ckpt_names:
            ckpt_path = os.path.join(fold_dir, ckpt_name)
            if not os.path.exists(ckpt_path):
                print(f'[{fold}] {ckpt_path} not found — skip')
                continue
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

            m = evaluate(model, test_loader, device, modality=args.modality)
            tag = ckpt_name.replace('.pth', '')
            print(f'[{fold}/{tag}/{args.modality}] epoch={ckpt.get("epoch", "?")} '
                  f'n={m["n_eval"]} | '
                  + ' | '.join(f'{k}:{m[k]:.4f}' for k in metric_keys))

            fold_results[tag] = {
                'best_epoch': int(ckpt.get('epoch', -1)),
                'n_eval': m['n_eval'],
                **{f'test_{k}': float(f'{m[k]:.4f}') for k in metric_keys},
            }
            for k in metric_keys:
                agg[ckpt_name][k].append(m[k])

        out_json = os.path.join(fold_dir, f'{out_tag}_result.json')
        with open(out_json, 'w') as f:
            json.dump(fold_results, f, indent=2)
        print(f'  -> wrote {out_json}')
        summary[fold] = fold_results

    summary['mean_std'] = {
        ck.replace('.pth', ''): {
            f'test_{k}': mean_std(agg[ck][k]) for k in metric_keys
        }
        for ck in args.ckpt_names if any(agg[ck][k] for k in metric_keys)
    }

    out_summary = os.path.join(args.result_dir, f'{out_tag}_summary.json')
    with open(out_summary, 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f'\n[summary] -> {out_summary}')
    print(json.dumps(summary['mean_std'], indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
