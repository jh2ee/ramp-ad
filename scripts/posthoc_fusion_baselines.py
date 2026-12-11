# scripts/posthoc_fusion_baselines.py
# -*- coding: utf-8 -*-
"""
Posthoc evaluation of fusion baselines (mmFormer/ShaSpec/Flex-MoE).
Same convention as the project's posthoc_fusion_eval.py:
  - collect per-fold test probabilities → 6-metric at both default threshold 0.5 and val-tuned threshold (max F1)
  - 6-metric: acc, auc, bacc, sen, spe, f1
  - run for each modality combination (7 total), 5-fold mean±std
  - in crossval, val=test, so the threshold is tuned on that fold's test set (same project convention)

Usage:
  python scripts/posthoc_fusion_baselines.py --method mmformer \
      --root results_fusion_baselines_5fold/mmformer --gpu 0
"""
import argparse, json, os, sys
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score,
                             recall_score, balanced_accuracy_score, confusion_matrix)

sys.path.insert(0, "/nasdata4/jh2ee/Multimodal/adclip_project/scripts")
from train_fusion_baselines import (
    build_model, build_data_components, make_dataset, _collect_probs, all_modality_combos,
)
from ramp.models.fusion_backbone import MODALITIES

PMK = ["acc", "auc", "bacc", "sen", "spe", "f1"]


def metrics6(probs, labels, thr):
    pred = (probs >= thr).astype(int)
    try: auc = roc_auc_score(labels, probs)
    except Exception: auc = float("nan")
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    return {
        "acc": accuracy_score(labels, pred),
        "auc": auc,
        "bacc": balanced_accuracy_score(labels, pred),
        "sen": recall_score(labels, pred, pos_label=1, zero_division=0),
        "spe": tn / max(1, tn + fp),
        "f1": f1_score(labels, pred, pos_label=1, zero_division=0),
    }


def tune_threshold(probs, labels, grid=None):
    if grid is None:
        grid = np.linspace(0.05, 0.95, 91)
    best_f1, best_thr = -1.0, 0.5
    for t in grid:
        f = f1_score(labels, (probs >= t).astype(int), pos_label=1, zero_division=0)
        if f > best_f1:
            best_f1, best_thr = f, t
    return float(best_thr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["mmformer", "shaspec", "flexmoe"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--cv", default="/nasdata2/jh2ee/data/dataset/multimodal/adnc/data_split/adnc_split_t1rsw/crossval")
    ap.add_argument("--ckpt-name", default=None)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()
    ckpt_name = args.ckpt_name or f"best_auc_{args.method}.pt"

    gpu = args.gpu if (torch.cuda.is_available() and args.gpu < torch.cuda.device_count()) else 0
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(gpu)

    combos = all_modality_combos(MODALITIES)  # [(name,set),...] 7 total
    # per-combo per-fold: default / tuned
    per = {name: {"default": [], "tuned": [], "thr": []} for name, _ in combos}

    for F in range(1, 6):
        ck = os.path.join(args.root, f"fold{F}", ckpt_name)
        if not os.path.isfile(ck):
            print(f"[fold{F}] no ckpt → skip"); continue
        ckpt = torch.load(ck, map_location="cpu")
        saved = argparse.Namespace(**ckpt["args"]); saved.gpu = gpu
        for k in ("t1_img_size", "pet_img_size", "t1_patch_size", "pet_patch_size"):
            setattr(saved, k, tuple(getattr(saved, k)))
        xform, gene_list, num_genes, collate_fn = build_data_components(saved)
        test_ds = make_dataset(saved, f"{args.cv}/fold{F}_test.csv", gene_list, xform)
        loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=4, pin_memory=True, collate_fn=collate_fn)
        model = build_model(saved, num_genes).to(device)
        model.load_state_dict(ckpt["model"]); model.eval()

        for name, keep in combos:
            labels, probs = _collect_probs(model, loader, device, amp=False, keep=keep)
            thr = tune_threshold(probs, labels)       # val=test (crossval convention)
            per[name]["default"].append(metrics6(probs, labels, 0.5))
            per[name]["tuned"].append(metrics6(probs, labels, thr))
            per[name]["thr"].append(thr)
        print(f"[fold{F}] done ({ck})")

    # aggregate
    def agg(rows):
        return {m: {"mean": float(np.nanmean([r[m] for r in rows])),
                    "std": float(np.nanstd([r[m] for r in rows]))} for m in PMK}

    out = {"method": args.method, "folds": None, "per_combo": {}}
    print(f"\n{'='*104}")
    print(f"  {args.method}  posthoc (5-fold)  |  default 0.5  vs  val-tuned threshold(F1)")
    print(f"{'='*104}")
    for mode in ["default", "tuned"]:
        print(f"\n  ── {mode} ──")
        print("  {:<14}".format("combo") + "".join(f"{m:>13}" for m in PMK))
        for name, _ in combos:
            if not per[name][mode]:
                continue
            a = agg(per[name][mode])
            out["per_combo"].setdefault(name, {})[mode] = a
            cells = "".join(f"{a[m]['mean']*100:>6.1f}±{a[m]['std']*100:<5.1f}" for m in PMK)
            print(f"  {name:<14}" + cells)
    # mean of tuned thresholds
    out["tuned_threshold"] = {name: {"mean": float(np.mean(per[name]["thr"])),
                                     "per_fold": per[name]["thr"]}
                              for name, _ in combos if per[name]["thr"]}
    print(f"\n  tuned threshold (overall=t1+pet+snp): "
          f"{[round(t,2) for t in per['t1+pet+snp']['thr']]}")
    print(f"{'='*104}")

    outpath = os.path.join(args.root, f"posthoc_summary_{args.method}.json")
    json.dump(out, open(outpath, "w"), indent=2)
    print(f"Saved → {outpath}")


if __name__ == "__main__":
    main()
