"""
3MT multimodal dataset — T1 MRI + PET + SNP (DNABERT text).

Reuses the adclip project's `MultiModalCSVDataset` (which knows how to read
a subject's per-gene sequences from the `10gene.pt` bundle) and its MONAI
transforms + per-gene tokenizer collate.  In line with the 3MT paper
(Section 4.2, incomplete-data ablation), this loader keeps only
**full-modality** subjects: T1 + PET + SNP all present.

The batch dict this collate produces:

    {
      "t1":                (B, 1, D, H, W) float
      "pet":               (B, 1, D, H, W) float
      "snp_input_ids":     (B, G, L) long
      "snp_attention_mask":(B, G, L) long
      "label":             (B,) long
      "ptid":              list[str] length B
      "missing_t1"/"missing_pet"/"missing_snp": (B,) bool  (all False after filter)
    }

which `train_multi.py` maps into 3MT's `inputs = {"T1", "PET", "SNP"}` dict.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from typing import Optional, Tuple

import pandas as pd
from torch.utils.data import Dataset, Subset


# ─────────────────────────────────────────────────────────────────────────────
# adclip project loader
# ─────────────────────────────────────────────────────────────────────────────

def _default_adclip_repo() -> str:
    """Sibling `adclip_project` next to `3MT`."""
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(here, "adclip_project")


def _load_adclip_module(subpath: str, name: str, adclip_repo: Optional[str] = None):
    repo = adclip_repo or _default_adclip_repo()
    if repo not in sys.path:
        sys.path.insert(0, repo)
    fp = os.path.join(repo, "adclip", *subpath.split("/"))
    spec = importlib.util.spec_from_file_location(name, fp)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_multimodal_dataset_class(adclip_repo: Optional[str] = None):
    return _load_adclip_module(
        "data/csv_dataset.py", "adclip.data.csv_dataset", adclip_repo
    ).MultiModalCSVDataset


def load_transforms_builder(adclip_repo: Optional[str] = None):
    return _load_adclip_module(
        "data/transforms.py", "adclip.data.transforms", adclip_repo
    ).build_monai_transforms


def load_collate_builder(adclip_repo: Optional[str] = None):
    return _load_adclip_module(
        "data/collate.py", "adclip.data.collate", adclip_repo
    ).build_collate_fn


# ─────────────────────────────────────────────────────────────────────────────
# Full-modality-only dataset
# ─────────────────────────────────────────────────────────────────────────────

def build_full_modality_dataset(
    csv_path: str,
    snp_pt_path: str,
    t1_img_size: Tuple[int, int, int] = (128, 128, 128),
    pet_img_size: Tuple[int, int, int] = (128, 128, 128),
    apply_t1_transform: bool = True,
    apply_pet_transform: bool = True,
    snp_gene_list: Optional[list] = None,
    adclip_repo: Optional[str] = None,
    full_modal_only: bool = True,
    require_at_least_one: bool = True,
) -> Dataset:
    """
    Build a multimodal dataset.  By default keeps only full-modality subjects
    (T1 + PET + SNP all present), matching the 3MT paper's supervised setting.

    Args:
        csv_path:            CSV with columns t1_path, pet_path, snp, label, ptid
        snp_pt_path:         `.pt` bundle with per-subject gene sequences
                             (e.g. /nasdata2/jh2ee/data/dataset/10gene.pt)
        t1_img_size:         resample size for T1
        pet_img_size:        resample size for PET
        apply_t1_transform:  apply Orientation + Resize + IntensityRange to T1
        apply_pet_transform: apply the same to PET
        snp_gene_list:       optional whitelist of genes; None → use gene_order
                             from the .pt file (usually the 10-gene canonical set)
        adclip_repo:         path to adclip_project (auto-detected)
        full_modal_only:     if True (default), keep only rows with T1+PET+SNP.
                             If False, keep every row (missing modalities are
                             passed through as zeros + missing flags — the model
                             sees them via the collate `missing_*` fields).
        require_at_least_one: when full_modal_only=False, still drop any row
                             where *all three* modalities are absent (rare).
                             Useful because "0-modality" samples give no signal.
    """
    MultiModalCSVDataset = load_multimodal_dataset_class(adclip_repo)
    build_monai_transforms = load_transforms_builder(adclip_repo)

    tx = build_monai_transforms(
        t1_img_size=t1_img_size,
        pet_img_size=pet_img_size,
        apply_t1_transform=apply_t1_transform,
        apply_pet_transform=apply_pet_transform,
    )

    ds = MultiModalCSVDataset(
        csv_path=csv_path,
        snp_pt_path=snp_pt_path,
        snp_gene_list=snp_gene_list,
        transform=tx,
    )

    total = len(ds)

    if full_modal_only:
        indices = ds.get_full_modal_indices()
        tag = "full-modality (T1+PET+SNP)"
    elif require_at_least_one:
        indices = []
        for i in range(total):
            row = ds.df.iloc[i]
            has_t1  = not ds._is_missing(row.get(ds.t1_col, ""))
            has_pet = not ds._is_missing(row.get(ds.pet_col, ""))
            has_snp = len(ds._get_snp_sequences(row.get(ds.snp_col, ""))) > 0
            if has_t1 or has_pet or has_snp:
                indices.append(i)
        tag = "≥1 modality"
    else:
        indices = list(range(total))
        tag = "all rows"

    if len(indices) == 0:
        raise ValueError(
            f"No samples pass the '{tag}' filter for {csv_path} "
            f"(SNP .pt = {snp_pt_path})"
        )
    print(f"  [{os.path.basename(csv_path)}] {tag} kept: "
          f"{len(indices)}/{total}")

    return Subset(ds, indices) if len(indices) < total else ds


def build_collate_fn(
    tokenizer,
    max_gene_len: int,
    t1_img_size: Tuple[int, int, int],
    pet_img_size: Tuple[int, int, int],
    num_genes: int,
    adclip_repo: Optional[str] = None,
):
    """Return the adclip per-gene tokenizer collate."""
    build_collate = load_collate_builder(adclip_repo)
    return build_collate(
        tokenizer=tokenizer,
        max_gene_len=max_gene_len,
        t1_img_size=t1_img_size,
        pet_img_size=pet_img_size,
        num_genes=num_genes,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Helper: resolve gene order + count from the .pt bundle
# ─────────────────────────────────────────────────────────────────────────────

def resolve_gene_order(snp_pt_path: str, snp_gene_list: Optional[list] = None):
    """
    Return (gene_list, num_genes).  Prefers `snp_gene_list` if given, else the
    `gene_order` field in the .pt bundle, else falls back to a single "*" gene.
    """
    if snp_gene_list:
        gl = [g.strip() for g in snp_gene_list if str(g).strip()]
        return gl, len(gl)
    import torch as _t
    obj = _t.load(snp_pt_path, map_location="cpu")
    gene_order = obj.get("gene_order", []) if isinstance(obj, dict) else []
    gl = [str(g) for g in gene_order]
    if not gl:
        return ["*"], 1
    return gl, len(gl)


def read_labels_from_csv(csv_path: str) -> pd.Series:
    return pd.read_csv(csv_path)["label"]
