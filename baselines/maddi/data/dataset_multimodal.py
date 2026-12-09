"""
MADDi multimodal dataset — T1 MRI + PET + SNP.

Identical to `3MT/data/dataset_multimodal.py` — reuses adclip's
`MultiModalCSVDataset` + MONAI transforms + per-gene tokenizer collate.
Full-modality only (T1 + PET + SNP all present), matching the fair-comparison
setting shared with 3MT.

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

which `train_multi.py` maps into MADDi's `inputs = {"T1", "PET", "SNP"}` dict.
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
    """Sibling `adclip_project` next to `MADDi`."""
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
    filter_mode: str = "full",
) -> Dataset:
    """
    Build the multimodal dataset.

    filter_mode:
      - "full"         : keep only T1 + PET + SNP all-present (paper-fidelity)
      - "imaging_full" : T1 + PET present (SNP may be missing)
      - "at_least_one" : at least one of T1/PET/SNP present
      - "all"          : no filtering (every row kept — collate zero-fills missing)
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
    if filter_mode == "full":
        indices = ds.get_full_modal_indices()
    elif filter_mode == "imaging_full":
        indices = ds.get_imaging_full_indices()
    elif filter_mode == "at_least_one":
        indices = _get_at_least_one_indices(ds)
    elif filter_mode == "all":
        indices = list(range(total))
    else:
        raise ValueError(f"Unknown filter_mode: {filter_mode}")

    if len(indices) == 0:
        raise ValueError(
            f"No samples pass filter_mode='{filter_mode}' in {csv_path}."
        )
    print(f"  [{os.path.basename(csv_path)}] filter_mode='{filter_mode}' kept: "
          f"{len(indices)}/{total}")
    return Subset(ds, indices)


def _get_at_least_one_indices(ds) -> list:
    """
    Row indices whose (t1, pet, snp) has at least one non-missing modality.

    Uses `ds._is_missing` / `ds._get_snp_sequences` — same helpers the built-in
    `get_full_modal_indices` uses, so the semantics of "missing" match exactly.
    """
    indices = []
    for i in range(len(ds.df)):
        row = ds.df.iloc[i]
        t1_ok  = not ds._is_missing(row.get(ds.t1_col, ""))
        pet_ok = not ds._is_missing(row.get(ds.pet_col, ""))
        snp_ok = len(ds._get_snp_sequences(row.get(ds.snp_col, ""))) > 0
        if t1_ok or pet_ok or snp_ok:
            indices.append(i)
    return indices


def build_collate_fn(
    tokenizer,
    max_gene_len: int,
    t1_img_size: Tuple[int, int, int],
    pet_img_size: Tuple[int, int, int],
    num_genes: int,
    adclip_repo: Optional[str] = None,
):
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
