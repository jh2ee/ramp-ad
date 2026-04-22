# scripts/visualize_tsne.py
# -*- coding: utf-8 -*-
"""
Checkpoint를 로드하여 t-SNE를 시각화하는 독립 스크립트.

SupCon / Supervised 학습 결과의 class-level alignment를 확인하기 위해
  색상 = class (AD: 빨강, CN: 파랑)
  마커 = modality (T1: ●, PET: ▲, SNP: ■)
로 시각화한다. 같은 subject의 T1-PET 쌍은 회색 선으로 연결.

Usage:
  python visualize_tsne.py \
    --ckpt outputs_stage2_supcon/best_auc_stage2_supcon.pt \
    --csv  data_split/adnc_5fold/fold0_val.csv \
    --snp-pt-path /nasdata2/jh2ee/data/dataset/10gene.pt \
    --snp-dnabert-dir  <dnabert_dir> \
    --snp-dnabert-config <config.json> \
    --gpu 0
"""

import argparse
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

from transformers import AutoTokenizer

# project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from adclip.data.csv_dataset import MultiModalCSVDataset
from adclip.data.transforms import build_monai_transforms
from adclip.data.collate import build_collate_fn
from adclip.models.encoders import (
    ImageEncoderViT3D,
    ImageEncoderDistanceLoss3D,
    ImageEncoderBioMedCLIP2D,
    TextEncoderDNABERTLSTM,
)
from adclip.models.latent_mae import LatentMAE
from adclip.models.multimodal import MultiModalStage2Model
from adclip.utils.lora import (
    replace_linear_with_lora,
    apply_lora_to_bert_layers,
    freeze_all_params,
)


# ═══════════════════════════════════════════════════════════════════
# Args
# ═══════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        "t-SNE Visualization from Checkpoint",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--ckpt", type=str, required=True, help="Stage2 checkpoint (.pt)")
    p.add_argument("--csv", type=str, required=True, help="평가할 CSV (val/test)")
    p.add_argument("--out-path", type=str, default=None,
                   help="저장 경로. 미지정 시 ckpt 디렉토리에 tsne_<csv_name>.png")
    p.add_argument("--n-samples", type=int, default=500, help="최대 수집 샘플 수")
    p.add_argument("--perplexity", type=float, default=30, help="t-SNE perplexity")
    p.add_argument("--max-iter", type=int, default=1000, help="t-SNE max iterations")
    p.add_argument("--max-lines", type=int, default=60, help="subject pair 연결선 최대 수")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--dpi", type=int, default=150)

    # 아래는 ckpt에 저장된 args로 자동 복원되지만, override 가능
    p.add_argument("--snp-pt-path", type=str, default=None)
    p.add_argument("--snp-dnabert-dir", type=str, default=None)
    p.add_argument("--snp-dnabert-config", type=str, default=None)
    p.add_argument("--snp-from-tf", action="store_true", default=None)

    # 어떤 layer만 그릴지 (미지정 시 전체 hook layers)
    p.add_argument("--layers", type=int, nargs="+", default=None,
                   help="시각화할 hook layer subset (e.g. --layers 12)")

    return p.parse_args()


# ═══════════════════════════════════════════════════════════════════
# Model rebuild (from saved args)
# ═══════════════════════════════════════════════════════════════════

def _resolve_gene_list(snp_gene_list_arg, snp_pt_path):
    if snp_gene_list_arg:
        return [g.strip() for g in str(snp_gene_list_arg).split(",") if g.strip()]
    obj = torch.load(snp_pt_path, map_location="cpu")
    gene_order = obj.get("gene_order", [])
    if not gene_order:
        raise ValueError("pt 파일에 gene_order가 없습니다.")
    return [str(g) for g in gene_order]


def build_model_from_ckpt(ckpt_path, device, override_args=None):
    """
    Checkpoint의 저장된 args로 모델 구조를 재현하고 state_dict를 로드한다.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu")
    sa = ckpt["args"]  # saved args (dict)

    # override 가능 필드
    if override_args:
        for key in ["snp_pt_path", "snp_dnabert_dir", "snp_dnabert_config", "snp_from_tf"]:
            val = getattr(override_args, key, None)
            if val is not None:
                sa[key] = val

    snp_gene_list = _resolve_gene_list(sa.get("snp_gene_list", ""), sa["snp_pt_path"])
    num_genes = len(snp_gene_list)

    t1_img_size = tuple(sa.get("t1_img_size", (128, 128, 128)))
    pet_img_size = tuple(sa.get("pet_img_size", (128, 128, 128)))
    hook_layers = sa.get("hook_layers", [6, 9, 12])
    embed_dim = sa.get("embed_dim", 768)

    # --- Encoders ---
    t1_encoder = sa.get("t1_encoder", "biomedclip2d")
    if t1_encoder == "distanceloss3d":
        t1_enc = ImageEncoderDistanceLoss3D(
            img_size=t1_img_size,
            patch_size=tuple(sa.get("t1_patch_size", sa.get("t1_encoder_patch_size", (16, 16, 16)))),
        )
    elif t1_encoder == "biomedclip2d":
        t1_enc = ImageEncoderBioMedCLIP2D(
            img_size=t1_img_size,
            model_name=sa.get("biomedclip_model_name",
                              "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"),
            in_chans=1,
        )
    else:
        t1_enc = ImageEncoderViT3D(
            img_size=t1_img_size,
            patch_size=tuple(sa.get("t1_patch_size", (16, 16, 16))),
            in_chans=1,
        )

    pet_encoder = sa.get("pet_encoder", "biomedclip2d")
    if pet_encoder == "biomedclip2d":
        pet_enc = ImageEncoderBioMedCLIP2D(
            img_size=pet_img_size,
            model_name=sa.get("biomedclip_model_name",
                              "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"),
            in_chans=1,
        )
    else:
        pet_enc = ImageEncoderViT3D(
            img_size=pet_img_size,
            patch_size=tuple(sa.get("pet_patch_size", (16, 16, 16))),
            in_chans=1,
        )

    snp_enc = TextEncoderDNABERTLSTM(
        bert_ckpt_dir=sa["snp_dnabert_dir"],
        bert_config_path=sa["snp_dnabert_config"],
        bert_from_tf=sa.get("snp_from_tf", False),
        hidden_dim=sa.get("snp_lstm_hidden_dim", 120),
        n_layers=sa.get("snp_lstm_num_layers", 1),
        drop_prob=sa.get("snp_lstm_dropout", 0.5),
        out_dim=embed_dim,
        gene_chunk_size=sa.get("snp_gene_chunk", 32),
        num_genes=num_genes,
    )

    # --- LoRA ---
    frozen_encs = set(sa.get("freeze_encoder", []))
    freeze_all_params(t1_enc)
    freeze_all_params(pet_enc)

    lora_target = sa.get("lora_target", "hook")
    lora_r = sa.get("lora_r", 32)
    lora_alpha = sa.get("lora_alpha", 64)
    lora_dropout = sa.get("lora_dropout", 0.0)

    if lora_target == "all":
        n_blocks = len(t1_enc.vit.blocks)
        lora_layers_1based = list(range(1, n_blocks + 1))
    else:
        lora_layers_1based = list(hook_layers)
    lora_indices = [L - 1 for L in lora_layers_1based]

    for idx in lora_indices:
        if "t1" not in frozen_encs:
            replace_linear_with_lora(t1_enc.vit.blocks[idx], r=lora_r, alpha=lora_alpha, dropout=lora_dropout)
        if "pet" not in frozen_encs:
            replace_linear_with_lora(pet_enc.vit.blocks[idx], r=lora_r, alpha=lora_alpha, dropout=lora_dropout)

    freeze_all_params(snp_enc)
    if "snp" not in frozen_encs:
        apply_lora_to_bert_layers(
            snp_enc.model, layers_1based=lora_layers_1based,
            r=lora_r, alpha=lora_alpha, dropout=lora_dropout,
        )

    # --- LatentMAE ---
    no_recon = sa.get("no_recon", False)
    latent_mae = None if no_recon else LatentMAE(
        dim=embed_dim,
        enc_depth=sa.get("mae_enc_depth") or sa.get("mae_depth", 4),
        dec_depth=sa.get("mae_dec_depth") or sa.get("mae_depth", 4),
        heads=sa.get("mae_heads", 8),
    )

    model = MultiModalStage2Model(
        t1_encoder=t1_enc, pet_encoder=pet_enc, snp_encoder=snp_enc,
        hook_layers=hook_layers,
        proj_dim=sa.get("proj_dim", 256),
        temperature=sa.get("temperature", 0.07),
        latent_mae=latent_mae,
        snp_contrastive=sa.get("snp_contrastive", False),
    )

    # --- Load state dict ---
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    print(f"[ckpt] loaded. missing={len(missing)}, unexpected={len(unexpected)}")
    if missing:
        print(f"  missing (first 5): {missing[:5]}")
    if unexpected:
        print(f"  unexpected (first 5): {unexpected[:5]}")

    model = model.to(device)
    model.eval()

    info = dict(
        hook_layers=hook_layers,
        snp_contrastive=sa.get("snp_contrastive", False),
        t1_img_size=t1_img_size,
        pet_img_size=pet_img_size,
        snp_pt_path=sa["snp_pt_path"],
        snp_dnabert_dir=sa["snp_dnabert_dir"],
        snp_gene_list=snp_gene_list,
        num_genes=num_genes,
        embed_dim=embed_dim,
        no_recon=no_recon,
        recon_branch=sa.get("recon_branch", "cls"),
        contrastive_weights=sa.get("contrastive_weights", [1.0] * len(hook_layers)),
        epoch=ckpt.get("epoch", "?"),
        snp_max_gene_len=sa.get("snp_max_gene_len", 128),
    )
    return model, info


# ═══════════════════════════════════════════════════════════════════
# Feature extraction
# ═══════════════════════════════════════════════════════════════════

@torch.no_grad()
def collect_features(model, loader, device, amp, hook_layers, n_samples, no_recon, recon_branch, embed_dim):
    """
    projection features, labels, ptids, valid masks를 수집한다.
    """
    D = embed_dim
    all_t1 = {L: [] for L in hook_layers}
    all_pet = {L: [] for L in hook_layers}
    all_valid_t1, all_valid_pet = [], []
    all_labels = []
    all_ptids = []
    collected = 0

    model.eval()
    for batch in loader:
        for k, v in batch.items():
            if torch.is_tensor(v):
                batch[k] = v.to(device)

        B = batch["t1"].size(0)

        with autocast(enabled=amp):
            t1_out = model.t1_encoder(batch["t1"], return_layers=model.hook_layers)
            pet_out = model.pet_encoder(batch["pet"], return_layers=model.hook_layers)
            snp_out = model.snp_encoder(
                batch["snp_input_ids"], batch["snp_attention_mask"],
                return_layers=model.hook_layers,
            )

        for i, L in enumerate(hook_layers):
            all_t1[L].append(model.proj["t1"](t1_out.cls_feats[i]).cpu())
            all_pet[L].append(model.proj["pet"](pet_out.cls_feats[i]).cpu())

        all_valid_t1.append((~batch["missing_t1"]).cpu())
        all_valid_pet.append((~batch["missing_pet"]).cpu())
        all_labels.append(batch["label"].cpu())
        all_ptids.extend(batch.get("ptid", [""] * B))
        collected += B

        if collected >= n_samples:
            break

    if not all_valid_t1:
        return None

    return dict(
        t1_feats={L: torch.cat(all_t1[L], dim=0)[:n_samples] for L in hook_layers},
        pet_feats={L: torch.cat(all_pet[L], dim=0)[:n_samples] for L in hook_layers},
        valid_t1=torch.cat(all_valid_t1, dim=0)[:n_samples].numpy().astype(bool),
        valid_pet=torch.cat(all_valid_pet, dim=0)[:n_samples].numpy().astype(bool),
        labels=torch.cat(all_labels, dim=0)[:n_samples].numpy(),
        ptids=all_ptids[:n_samples],
    )


# ═══════════════════════════════════════════════════════════════════
# t-SNE Visualization
# ═══════════════════════════════════════════════════════════════════

# 색상: class 기준
COLOR_AD = "#E84C4C"   # 빨강 (AD=1)
COLOR_CN = "#4C9BE8"   # 파랑 (CN=0)

# 마커: modality 기준
MARKER_T1 = "o"   # ●
MARKER_PET = "^"  # ▲


def plot_tsne(
    data: dict,
    layers: list,
    contrastive_weights: list,
    all_hook_layers: list,
    epoch,
    out_path: str,
    perplexity: float = 30,
    max_iter: int = 1000,
    max_lines: int = 60,
    dpi: int = 150,
):
    t1_feats = data["t1_feats"]
    pet_feats = data["pet_feats"]
    valid_t1 = data["valid_t1"]
    valid_pet = data["valid_pet"]
    labels = data["labels"]
    ptids = data["ptids"]

    idx_t1 = np.where(valid_t1)[0]
    idx_pet = np.where(valid_pet)[0]
    if len(idx_t1) < 5 or len(idx_pet) < 5:
        print("유효 샘플 부족 (T1 또는 PET < 5)")
        return

    n_layers = len(layers)
    fig, axes = plt.subplots(1, n_layers, figsize=(7 * n_layers, 6))
    if n_layers == 1:
        axes = [axes]

    for ax, L in zip(axes, layers):
        t1_f = t1_feats[L]
        pet_f = pet_feats[L]

        # 벡터 구성: [T1 samples, PET samples]
        vecs, tags, sample_labels, sample_ptids = [], [], [], []
        for i in idx_t1:
            vecs.append(t1_f[i].numpy())
            tags.append(0)  # T1
            sample_labels.append(labels[i])
            sample_ptids.append(ptids[i])
        t1_count = len(idx_t1)
        for i in idx_pet:
            vecs.append(pet_f[i].numpy())
            tags.append(1)  # PET
            sample_labels.append(labels[i])
            sample_ptids.append(ptids[i])

        vecs_arr = np.stack(vecs, axis=0).astype(np.float64)
        tags_arr = np.array(tags)
        labels_arr = np.array(sample_labels)

        if len(vecs_arr) < 10:
            ax.set_title(f"L{L}: insufficient samples")
            continue

        # NaN/Inf 처리 + small noise
        if np.any(~np.isfinite(vecs_arr)):
            vecs_arr = np.nan_to_num(vecs_arr, nan=0.0, posinf=1.0, neginf=-1.0)
        vecs_arr += np.random.default_rng(42).normal(0, 1e-4, vecs_arr.shape)

        perp_actual = min(perplexity, len(vecs_arr) - 1)
        try:
            emb = TSNE(
                n_components=2, perplexity=perp_actual,
                random_state=42, max_iter=max_iter,
            ).fit_transform(vecs_arr)
        except Exception as e:
            ax.set_title(f"L{L}: t-SNE failed ({e})")
            continue

        if np.any(~np.isfinite(emb)):
            ax.set_title(f"L{L}: t-SNE NaN (features collapsed)")
            continue

        # ── subject pair 연결선 ──
        ptid_to_t1_emb = {sample_ptids[i]: emb[i] for i in range(t1_count)}
        line_pairs = []
        for j in range(t1_count, len(sample_ptids)):
            pid = sample_ptids[j]
            if pid and pid in ptid_to_t1_emb:
                line_pairs.append((ptid_to_t1_emb[pid], emb[j]))

        for t1_pt, pet_pt in line_pairs[:max_lines]:
            ax.plot(
                [t1_pt[0], pet_pt[0]], [t1_pt[1], pet_pt[1]],
                color="gray", alpha=0.25, linewidth=0.7, zorder=1,
            )

        # ── scatter: 4가지 조합 (class × modality) ──
        combos = [
            (0, 0, COLOR_CN, MARKER_T1,  "CN-T1"),
            (0, 1, COLOR_CN, MARKER_PET, "CN-PET"),
            (1, 0, COLOR_AD, MARKER_T1,  "AD-T1"),
            (1, 1, COLOR_AD, MARKER_PET, "AD-PET"),
        ]
        for cls_val, mod_val, color, marker, label_str in combos:
            sel = (labels_arr == cls_val) & (tags_arr == mod_val)
            n = sel.sum()
            if n == 0:
                continue
            ax.scatter(
                emb[sel, 0], emb[sel, 1],
                c=color, marker=marker, s=25, alpha=0.75,
                label=f"{label_str} (n={n})",
                edgecolors="white", linewidths=0.3, zorder=2,
            )

        w_idx = all_hook_layers.index(L) if L in all_hook_layers else 0
        w = contrastive_weights[w_idx] if w_idx < len(contrastive_weights) else 0
        n_lines = min(len(line_pairs), max_lines)
        ax.set_title(
            f"Layer {L}  (w={w})\n"
            f"{n_lines} matched pairs | shorter line = better alignment",
            fontsize=9,
        )
        ax.legend(fontsize=7, loc="best", markerscale=1.2)
        ax.set_xlabel("dim-0")
        ax.set_ylabel("dim-1")

    fig.suptitle(
        f"t-SNE  epoch={epoch}     "
        f"Color: AD=red, CN=blue  |  Marker: T1=●, PET=▲  |  Gray line: same subject",
        fontsize=10, y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"t-SNE 저장 → {out_path}")


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def main():
    args = parse_args()

    torch.cuda.set_device(args.gpu)
    device = torch.device("cuda", args.gpu)

    # ── 모델 로드 ──
    print(f"Loading checkpoint: {args.ckpt}")
    model, info = build_model_from_ckpt(args.ckpt, device, override_args=args)
    print(f"  epoch={info['epoch']}, hook_layers={info['hook_layers']}, "
          f"snp_contrastive={info['snp_contrastive']}")

    # ── 데이터 로더 ──
    xform = build_monai_transforms(
        t1_img_size=info["t1_img_size"],
        pet_img_size=info["pet_img_size"],
        apply_t1_transform=False,
        apply_pet_transform=False,
    )
    tokenizer = AutoTokenizer.from_pretrained(info["snp_dnabert_dir"])
    collate_fn = build_collate_fn(
        tokenizer,
        max_gene_len=info["snp_max_gene_len"],
        t1_img_size=info["t1_img_size"],
        pet_img_size=info["pet_img_size"],
        num_genes=info["num_genes"],
    )
    ds = MultiModalCSVDataset(
        csv_path=args.csv,
        snp_pt_path=info["snp_pt_path"],
        snp_gene_list=info["snp_gene_list"],
        transform=xform,
    )
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn,
    )

    # ── Feature 수집 ──
    print(f"Collecting features from {len(ds)} samples (max {args.n_samples})...")
    data = collect_features(
        model, loader, device, args.amp,
        hook_layers=info["hook_layers"],
        n_samples=args.n_samples,
        no_recon=info["no_recon"],
        recon_branch=info["recon_branch"],
        embed_dim=info["embed_dim"],
    )
    if data is None:
        print("Feature 수집 실패")
        return

    n_ad = (data["labels"] == 1).sum()
    n_cn = (data["labels"] == 0).sum()
    print(f"  수집 완료: {len(data['labels'])} samples (AD={n_ad}, CN={n_cn}), "
          f"valid_t1={data['valid_t1'].sum()}, valid_pet={data['valid_pet'].sum()}")

    # ── 시각화 ──
    vis_layers = args.layers if args.layers else info["hook_layers"]
    for L in vis_layers:
        if L not in info["hook_layers"]:
            print(f"Warning: layer {L} not in hook_layers {info['hook_layers']}, 건너뜀")
    vis_layers = [L for L in vis_layers if L in info["hook_layers"]]

    if not vis_layers:
        print("시각화할 layer가 없습니다.")
        return

    if args.out_path:
        out_path = args.out_path
    else:
        csv_name = os.path.splitext(os.path.basename(args.csv))[0]
        ckpt_dir = os.path.dirname(args.ckpt)
        out_path = os.path.join(ckpt_dir, f"tsne_{csv_name}_ep{info['epoch']}.png")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    plot_tsne(
        data=data,
        layers=vis_layers,
        contrastive_weights=info["contrastive_weights"],
        all_hook_layers=info["hook_layers"],
        epoch=info["epoch"],
        out_path=out_path,
        perplexity=args.perplexity,
        max_iter=args.max_iter,
        max_lines=args.max_lines,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()
