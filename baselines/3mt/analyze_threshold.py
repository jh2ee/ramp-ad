"""
Post-hoc threshold correction for a completed 3MT 5-fold crossval run.

Mirrors `MADDi/analyze_threshold.py`.  Rebuilds the 3MT model from each fold's
`args.json`, loads `best_model.pth`, forwards the val CSV, sweeps thresholds
on val_probs to maximise BACC, and re-reports metrics at both 0.5 and the
val-optimal threshold.  Works for `crossval/` and `mode_atLeast1*/`.

Usage:
    CUDA_VISIBLE_DEVICES=3 python analyze_threshold.py \
        --crossval-dir /nasdata4/jh2ee/Multimodal/3MT/result/3mt_multi/crossval \
        --gpu 0
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.dataset_multimodal import (
    build_full_modality_dataset, build_collate_fn, resolve_gene_order,
)
from models.model_3mt_multi import ThreeMTMultiModal, build_adclip_3mt
from utils.metrics import compute_metrics, find_best_threshold


def _batch_to_model_inputs(batch: dict, device: torch.device):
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


@torch.no_grad()
def forward_probs(model, loader, device, active_modalities=None):
    """
    active_modalities: iterable of names (subset of {"T1","PET","SNP"}).
    Modalities NOT listed are force-missing (zero-embedded via missing_mask).
    None → use every modality as present in the batch (default full-modal eval).
    """
    model.eval()
    labels_all, probs_all = [], []
    active_set = None if active_modalities is None else set(active_modalities)
    for batch in loader:
        labels = batch["label"].to(device)
        inputs, missing = _batch_to_model_inputs(batch, device)
        if active_set is not None:
            for m in ("T1", "PET", "SNP"):
                if m not in active_set:
                    missing[m] = torch.ones_like(missing[m])   # force missing
        outputs = model(inputs, missing_mask=missing)
        probs = torch.softmax(outputs["logits"], dim=-1)[:, 1]
        labels_all.append(labels.cpu().numpy())
        probs_all.append(probs.cpu().numpy())
    return np.concatenate(labels_all), np.concatenate(probs_all)


def rebuild_model_from_args(fold_args: dict, device: torch.device, num_genes: int):
    return build_adclip_3mt(
        dim=fold_args["dim"], nhead=fold_args["nhead"], num_classes=2,
        dropout=fold_args["dropout"], p_mdrop=fold_args["p_mdrop"],
        t1_ckpt=fold_args["t1_ckpt"], pet_ckpt=fold_args["pet_ckpt"],
        t1_img_size=tuple(fold_args["t1_img_size"]),
        pet_img_size=tuple(fold_args["pet_img_size"]),
        biomedclip_model_name=fold_args["biomedclip_model_name"],
        hook_layer=fold_args["hook_layer"],
        snp_dnabert_dir=fold_args["snp_dnabert_dir"],
        snp_dnabert_config=fold_args["snp_dnabert_config"],
        snp_lstm_ckpt=fold_args["snp_lstm_ckpt"],
        snp_from_tf=fold_args["snp_from_tf"],
        snp_hidden_dim=fold_args["snp_lstm_hidden_dim"],
        snp_n_layers=fold_args["snp_lstm_num_layers"],
        snp_dropout=fold_args["snp_lstm_dropout"],
        snp_num_genes=num_genes,
        snp_gene_chunk=fold_args["snp_gene_chunk"],
        snp_freeze_bert=False,
        adclip_repo=fold_args.get("adclip_repo"),
    ).to(device)


def _select_ckpt(fold_dir: str, ckpt_metric: str) -> str:
    """
    Return the checkpoint path to use for this fold.

    ckpt_metric == "auc"  ->  best_model.pth  (this is the val-AUC-selected ckpt
                              that train_multi.py saves).
    ckpt_metric == "acc"  ->  the checkpoint_epoch{X}.pth whose X is closest to
                              the best_val_acc epoch (read from train_log.csv).
                              A necessary approximation because best-ACC ckpt
                              was never saved separately by train_multi.py.
    """
    if ckpt_metric == "auc":
        return os.path.join(fold_dir, "best_model.pth")

    import csv
    log_path = os.path.join(fold_dir, "train_log.csv")
    if not os.path.isfile(log_path):
        return os.path.join(fold_dir, "best_model.pth")   # fallback
    rows = list(csv.DictReader(open(log_path)))
    if not rows:
        return os.path.join(fold_dir, "best_model.pth")
    best = max(rows, key=lambda x: (float(x.get("val_acc", 0)), float(x.get("val_auc", 0))))
    target_epoch = int(best["epoch"])

    candidates = []
    for fn in os.listdir(fold_dir):
        if fn.startswith("checkpoint_epoch") and fn.endswith(".pth"):
            try:
                e = int(fn.replace("checkpoint_epoch", "").replace(".pth", ""))
                candidates.append((e, os.path.join(fold_dir, fn)))
            except ValueError:
                pass
    if not candidates:
        return os.path.join(fold_dir, "best_model.pth")
    nearest = min(candidates, key=lambda c: abs(c[0] - target_epoch))
    print(f"    [best-ACC] target_epoch={target_epoch} → using checkpoint_epoch{nearest[0]}.pth")
    return nearest[1]


def process_fold(fold_dir: str, out_dir: str, tokenizer_cache: dict, device: torch.device,
                 num_workers: int, batch_size: int, ckpt_metric: str = "auc",
                 active_modalities=None) -> Dict:
    fold_name = os.path.basename(fold_dir.rstrip("/"))
    args_path = os.path.join(fold_dir, "args.json")
    ckpt_path = _select_ckpt(fold_dir, ckpt_metric)
    os.makedirs(out_dir, exist_ok=True)
    if not (os.path.isfile(args_path) and os.path.isfile(ckpt_path)):
        print(f"  [skip] missing args.json or ckpt in {fold_dir}")
        return {}

    with open(args_path) as f:
        fold_args = json.load(f)

    gene_list, num_genes = resolve_gene_order(
        fold_args["snp_pt_path"], fold_args.get("snp_gene_list"),
    )

    tk_key = fold_args["snp_dnabert_dir"]
    if tk_key not in tokenizer_cache:
        from transformers import AutoTokenizer
        tokenizer_cache[tk_key] = AutoTokenizer.from_pretrained(tk_key)
    tokenizer = tokenizer_cache[tk_key]

    t1_size  = tuple(fold_args["t1_img_size"])
    pet_size = tuple(fold_args["pet_img_size"])

    val_ds = build_full_modality_dataset(
        fold_args["val_csv"], fold_args["snp_pt_path"],
        t1_size, pet_size, apply_t1_transform=True, apply_pet_transform=True,
        snp_gene_list=gene_list, adclip_repo=fold_args.get("adclip_repo"),
    )
    collate = build_collate_fn(
        tokenizer=tokenizer, max_gene_len=fold_args["snp_max_gene_len"],
        t1_img_size=t1_size, pet_img_size=pet_size, num_genes=num_genes,
        adclip_repo=fold_args.get("adclip_repo"),
    )
    loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=collate, pin_memory=True,
    )

    model = rebuild_model_from_args(fold_args, device, num_genes)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt.get("model_state", ckpt)
    missing_k, unexpected_k = model.load_state_dict(state, strict=False)
    if missing_k or unexpected_k:
        print(f"    [warn] missing_keys={len(missing_k)} unexpected_keys={len(unexpected_k)}")

    print(f"  [{fold_name}] forwarding val=test ({len(val_ds)} samples)...")
    labels, probs = forward_probs(model, loader, device, active_modalities=active_modalities)

    m_fixed = compute_metrics(labels, probs, threshold=0.5)
    best_t, best_bacc = find_best_threshold(labels, probs, metric="bacc")
    m_best  = compute_metrics(labels, probs, threshold=best_t)

    np.savez(
        os.path.join(out_dir, "posthoc_probs.npz"),
        labels=labels, probs=probs,
    )

    fold_out = {
        "fold": fold_name,
        "n_samples": int(len(labels)),
        "fixed_0p5": m_fixed,
        "val_optimal": m_best,
        "best_threshold": float(best_t),
    }
    with open(os.path.join(out_dir, "posthoc_results.json"), "w") as f:
        json.dump(fold_out, f, indent=2)
    print(f"    fixed 0.5 : acc={m_fixed['accuracy']:.3f} sen={m_fixed['sensitivity']:.3f} "
          f"spe={m_fixed['specificity']:.3f} bacc={m_fixed['bacc']:.3f} f1={m_fixed['f1']:.3f} auc={m_fixed['auc']:.3f}")
    print(f"    val-opt t={best_t:.2f}: acc={m_best['accuracy']:.3f} sen={m_best['sensitivity']:.3f} "
          f"spe={m_best['specificity']:.3f} bacc={m_best['bacc']:.3f} f1={m_best['f1']:.3f} auc={m_best['auc']:.3f}")

    del model
    torch.cuda.empty_cache()
    return fold_out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--crossval-dir", required=True)
    p.add_argument("--out-dir", type=str, default=None,
                   help="Default: <crossval-dir>_posthoc/")
    p.add_argument("--ckpt-metric", choices=["auc", "acc"], default="auc",
                   help="Which ckpt to load per fold: "
                        "'auc' → saved best_model.pth (val-AUC best), "
                        "'acc' → nearest checkpoint_epoch to best_val_acc epoch.")
    p.add_argument("--active-modalities", nargs="+", default=None,
                   choices=["T1", "PET", "SNP"],
                   help="Subset kept active at inference; others force-missing "
                        "(zero-embedded via missing_mask). Default None → full-modal.")
    p.add_argument("--gpu", type=str, default="0")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--metric", default="bacc")
    args = p.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    out_root = args.out_dir or (args.crossval_dir.rstrip("/") + "_posthoc")
    os.makedirs(out_root, exist_ok=True)
    print(f"Device: {device}\nCrossval dir: {args.crossval_dir}\nOutput dir : {out_root}")

    fold_dirs = sorted(
        d for d in os.listdir(args.crossval_dir)
        if d.startswith("fold") and os.path.isdir(os.path.join(args.crossval_dir, d))
    )
    print(f"Found {len(fold_dirs)} folds: {fold_dirs}\n")

    tokenizer_cache: dict = {}
    per_fold: List[dict] = []

    for fname in fold_dirs:
        print(f"=== {fname} ===")
        out = process_fold(
            os.path.join(args.crossval_dir, fname),
            os.path.join(out_root, fname),
            tokenizer_cache=tokenizer_cache, device=device,
            num_workers=args.num_workers, batch_size=args.batch_size,
            ckpt_metric=args.ckpt_metric,
            active_modalities=args.active_modalities,
        )
        if out:
            per_fold.append(out)
        print()

    def _mean_std(key: str, block: str):
        vals = [f[block][key] for f in per_fold]
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    metrics_keys = ["accuracy", "sensitivity", "specificity", "bacc", "f1", "precision", "auc"]
    aggregate = {
        "fixed_0p5":    {k: _mean_std(k, "fixed_0p5")   for k in metrics_keys},
        "val_optimal":  {k: _mean_std(k, "val_optimal") for k in metrics_keys},
        "best_threshold_across_folds": {
            "mean": float(np.mean([f["best_threshold"] for f in per_fold])),
            "std":  float(np.std ([f["best_threshold"] for f in per_fold])),
        },
    }

    summary = {
        "experiment": f"post-hoc threshold correction ({args.metric}-max)",
        "crossval_dir": args.crossval_dir,
        "num_folds": len(per_fold),
        "folds": per_fold,
        "aggregate": aggregate,
    }
    out_path = os.path.join(out_root, "summary_posthoc.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary written → {out_path}")

    print("\n=== Aggregate (mean ± std) ===")
    for scenario in ["fixed_0p5", "val_optimal"]:
        parts = [f"{k}={aggregate[scenario][k]['mean']:.3f}" for k in ["accuracy","bacc","f1","auc","sensitivity","specificity"]]
        print(f"  {scenario:<12s}: " + "  ".join(parts))
    print(f"  best_thr mean={aggregate['best_threshold_across_folds']['mean']:.3f}"
          f" ± {aggregate['best_threshold_across_folds']['std']:.3f}")


if __name__ == "__main__":
    main()
