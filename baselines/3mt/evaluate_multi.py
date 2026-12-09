"""
3MT Evaluation Script (3-modality: T1 MRI + PET + SNP).

Evaluates a checkpoint produced by `train_multi.py` under each of the
missing-modality scenarios in Table 3 of the paper (adapted to 3 modalities).

Scenarios:
    full       — all three present
    t1_only    — PET + SNP forced missing
    pet_only   — T1  + SNP forced missing
    snp_only   — T1  + PET forced missing
    t1_pet     — SNP forced missing (imaging-only baseline)
    t1_snp     — PET forced missing
    pet_snp    — T1  forced missing

Usage:
    python evaluate_multi.py \
        --ckpt     result/3mt_multimodal/best_model.pth \
        --test-csv /nasdata2/.../holdout/test.csv \
        --snp-pt-path        /nasdata2/jh2ee/data/dataset/10gene.pt \
        --snp-dnabert-dir    ... --snp-dnabert-config ... --snp-lstm-ckpt ... \
        --scenario all --gpu 0
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.dataset_multimodal import (
    build_full_modality_dataset, build_collate_fn, resolve_gene_order,
)
from models.model_3mt_multi import build_adclip_3mt
from utils.metrics import compute_metrics


SCENARIOS: Dict[str, Dict[str, bool]] = {
    "full":     {},
    "t1_only":  {"PET": True, "SNP": True},
    "pet_only": {"T1":  True, "SNP": True},
    "snp_only": {"T1":  True, "PET": True},
    "t1_pet":   {"SNP": True},
    "t1_snp":   {"PET": True},
    "pet_snp":  {"T1":  True},
}


def _batch_to_inputs(batch, device):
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
def evaluate(model, loader, device, force_missing: Dict[str, bool]):
    model.eval()
    all_labels, all_probs = [], []
    for batch in loader:
        labels = batch["label"].to(device)
        B = labels.size(0)
        inputs, missing = _batch_to_inputs(batch, device)

        # Combine natural + forced missing
        for name, force in force_missing.items():
            if force:
                missing[name] = torch.ones(B, dtype=torch.bool, device=device)

        outputs = model(inputs, missing_mask=missing)
        probs = torch.softmax(outputs["logits"], dim=-1)[:, 1]
        all_labels.append(labels.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    return compute_metrics(np.concatenate(all_labels), np.concatenate(all_probs))


def main():
    args = parse_args()
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # SNP genes & tokenizer
    gene_list, num_genes = resolve_gene_order(args.snp_pt_path, args.snp_gene_list)
    print(f"SNP genes ({num_genes}): {gene_list}")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.snp_dnabert_dir)

    t1_size = tuple(args.t1_img_size)
    pet_size = tuple(args.pet_img_size)

    # Model — the wrappers still need the SSL/BERT paths at construction time
    # to build the modules with matching shapes; the ckpt then overwrites.
    model = build_adclip_3mt(
        dim=args.dim, nhead=args.nhead, num_classes=2,
        dropout=args.dropout, p_mdrop=args.p_mdrop,
        t1_ckpt=None, pet_ckpt=None,
        t1_img_size=t1_size, pet_img_size=pet_size,
        biomedclip_model_name=args.biomedclip_model_name,
        hook_layer=args.hook_layer,
        snp_dnabert_dir=args.snp_dnabert_dir,
        snp_dnabert_config=args.snp_dnabert_config,
        snp_lstm_ckpt="",                       # weights come from ckpt
        snp_from_tf=args.snp_from_tf,
        snp_hidden_dim=args.snp_lstm_hidden_dim,
        snp_n_layers=args.snp_lstm_num_layers,
        snp_dropout=args.snp_lstm_dropout,
        snp_num_genes=num_genes,
        snp_gene_chunk=args.snp_gene_chunk,
        snp_freeze_bert=False,
        encoder_lora=args.encoder_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_target=args.lora_target,
        adclip_repo=args.adclip_repo,
    ).to(device)

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    state = ckpt.get("model_state", ckpt)
    missing_k, unexpected_k = model.load_state_dict(state, strict=False)
    if missing_k:    print(f"  missing keys: {len(missing_k)}")
    if unexpected_k: print(f"  unexpected keys: {len(unexpected_k)}")

    test_ds = build_full_modality_dataset(
        args.test_csv, args.snp_pt_path, t1_size, pet_size,
        apply_t1_transform=True, apply_pet_transform=True,
        snp_gene_list=gene_list, adclip_repo=args.adclip_repo,
        full_modal_only=not args.use_all_samples,
    )
    collate = build_collate_fn(
        tokenizer=tokenizer, max_gene_len=args.snp_max_gene_len,
        t1_img_size=t1_size, pet_img_size=pet_size, num_genes=num_genes,
        adclip_repo=args.adclip_repo,
    )
    loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate, pin_memory=True,
    )

    scenarios = list(SCENARIOS.keys()) if args.scenario == "all" else [args.scenario]
    results = {}
    for sc in scenarios:
        m = evaluate(model, loader, device, SCENARIOS[sc])
        results[sc] = m
        print(f"\nScenario: {sc}")
        for k in ("auc", "accuracy", "sensitivity", "specificity"):
            print(f"  {k.upper():<12}: {m[k]:.4f}")

    out_path = os.path.join(os.path.dirname(args.ckpt), "eval_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved → {out_path}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--test-csv", required=True)
    p.add_argument("--snp-pt-path", required=True)
    p.add_argument("--snp-gene-list", nargs="*", default=None)

    p.add_argument("--t1-img-size",  type=int, nargs=3, default=[128, 128, 128])
    p.add_argument("--pet-img-size", type=int, nargs=3, default=[128, 128, 128])
    p.add_argument("--biomedclip-model-name",
                   default="hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
    p.add_argument("--hook-layer", type=int, default=12)

    p.add_argument("--snp-dnabert-dir",    required=True)
    p.add_argument("--snp-dnabert-config", required=True)
    p.add_argument("--snp-from-tf", action="store_true")
    p.add_argument("--snp-lstm-hidden-dim", type=int, default=120)
    p.add_argument("--snp-lstm-num-layers", type=int, default=1)
    p.add_argument("--snp-lstm-dropout",    type=float, default=0.5)
    p.add_argument("--snp-gene-chunk",      type=int, default=32)
    p.add_argument("--snp-max-gene-len",    type=int, default=512)

    p.add_argument("--encoder-lora", action="store_true")
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--lora-dropout", type=float, default=0.1)
    p.add_argument("--lora-target", choices=["hook", "all"], default="hook")

    p.add_argument("--dim",     type=int, default=512)
    p.add_argument("--nhead",   type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--p-mdrop", type=float, default=0.5)

    p.add_argument("--scenario",   default="all",
                   choices=["all"] + list(SCENARIOS.keys()))
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--num-workers",type=int, default=4)
    p.add_argument("--gpu",        type=str, default="0")

    p.add_argument("--use-all-samples", action="store_true",
                   help="Evaluate on every subject (including missing) "
                        "instead of full-modality only.")

    p.add_argument("--adclip-repo", default=None)
    return p.parse_args()


if __name__ == "__main__":
    main()
