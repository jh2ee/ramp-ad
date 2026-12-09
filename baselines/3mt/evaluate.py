"""
3MT Evaluation Script — missing-data scenarios.

Usage:
    python evaluate.py \
        --ckpt     result/experiment/best_model.pth \
        --test-csv /path/to/test.csv \
        --scenario full | t1_only | pet_only \
        --gpu 0
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.dataset import ADNIDataset, adni_collate_fn
from models.model_3mt import ThreeMT
from utils.metrics import compute_metrics


SCENARIOS = {
    "full":     {},                          # nothing forced missing
    "t1_only":  {"PET": True},              # PET always missing
    "pet_only": {"T1": True},               # T1 always missing
}


@torch.no_grad()
def evaluate(
    model:    ThreeMT,
    loader:   DataLoader,
    device:   torch.device,
    force_missing: dict,
) -> dict:
    model.eval()
    all_labels, all_probs = [], []

    for batch in loader:
        labels = batch["label"].to(device)
        B      = labels.size(0)

        inputs = {
            "T1":  batch["T1"].to(device),
            "PET": batch["PET"].to(device),
        }

        # Build missing mask from actual data + forced-missing scenario
        missing_mask = {
            "T1":  batch["T1_missing"].to(device),
            "PET": batch["PET_missing"].to(device),
        }
        for name, force in force_missing.items():
            if force:
                missing_mask[name] = torch.ones(B, dtype=torch.bool, device=device)

        outputs = model(inputs, missing_mask=missing_mask)
        probs   = torch.softmax(outputs["logits"], dim=-1)[:, 1]
        all_labels.append(labels.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    all_labels = np.concatenate(all_labels)
    all_probs  = np.concatenate(all_probs)
    return compute_metrics(all_labels, all_probs)


def main():
    args = parse_args()
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    ckpt  = torch.load(args.ckpt, map_location=device)
    model = ThreeMT().to(device)
    model.load_state_dict(ckpt["model_state"])

    test_ds = ADNIDataset(args.test_csv, transform=None, mode="all")
    loader  = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=adni_collate_fn,
    )

    scenarios = list(SCENARIOS.keys()) if args.scenario == "all" else [args.scenario]

    all_results = {}
    for sc in scenarios:
        m = evaluate(model, loader, device, SCENARIOS[sc])
        all_results[sc] = m
        print(f"\nScenario: {sc}")
        print(f"  AUC  : {m['auc']:.4f}")
        print(f"  ACC  : {m['accuracy']:.4f}")
        print(f"  SEN  : {m['sensitivity']:.4f}")
        print(f"  SPE  : {m['specificity']:.4f}")

    out_path = os.path.join(os.path.dirname(args.ckpt), "eval_results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved → {out_path}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt",       required=True)
    p.add_argument("--test-csv",   required=True)
    p.add_argument("--scenario",   default="all",
                   choices=["all"] + list(SCENARIOS.keys()))
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--num-workers",type=int, default=4)
    p.add_argument("--gpu",        type=str, default="0")
    return p.parse_args()


if __name__ == "__main__":
    main()
