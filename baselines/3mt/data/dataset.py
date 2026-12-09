"""
Dataset for 3MT — ADNI T1 MRI + PET (incomplete multimodal).

CSV format (same as DCFMnet / IMDL):
    phase, ptid, visit, label, t1_path, pet_path, snp

  - label    : "CN" or "AD" (also accepts "NC" → CN=0, AD=1)
  - t1_path  : absolute path to 128×128×128 .nii.gz, or empty/NaN = missing
  - pet_path : absolute path to 128×128×128 .nii.gz, or empty/NaN = missing
  - snp      : patient ID key (not used in this version)
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset


# ─────────────────────────────────────────────────────────────────────────────
# Label encoding
# ─────────────────────────────────────────────────────────────────────────────
LABEL_MAP = {"CN": 0, "NC": 0, "AD": 1, "sMCI": 0, "pMCI": 1}


def _encode_label(s: str) -> int:
    s = str(s).strip()
    if s in LABEL_MAP:
        return LABEL_MAP[s]
    raise ValueError(f"Unknown label '{s}'. Expected one of {list(LABEL_MAP)}")


# ─────────────────────────────────────────────────────────────────────────────
# MRI / PET preprocessing
# ─────────────────────────────────────────────────────────────────────────────

def _load_nifti(path: str) -> np.ndarray:
    """Load NIfTI, min-max normalise to [0,1], return (1, D, H, W) float32."""
    img = nib.load(path).get_fdata(dtype=np.float32)
    lo, hi = img.min(), img.max()
    if hi > lo:
        img = (img - lo) / (hi - lo)
    return img[np.newaxis]   # (1, D, H, W)


def _is_valid_path(val) -> bool:
    return (val is not None
            and str(val).strip() not in ("", "nan", "NaN", "None")
            and os.path.exists(str(val).strip()))


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class ADNIDataset(Dataset):
    """
    ADNI multimodal (T1 + PET) dataset with incomplete-data support.

    Args:
        csv_path  : path to CSV file
        transform : callable applied to each loaded numpy volume (augmentation)
        mode      : 'all'        – keep every row
                    'complete'   – only rows where both T1 and PET exist
                    'incomplete' – only rows where at least one is missing
    """

    def __init__(
        self,
        csv_path: str,
        transform=None,
        mode: str = "all",
    ):
        import pandas as pd

        df = pd.read_csv(csv_path)

        # Normalise column names (tolerate minor variations)
        df.columns = [c.strip() for c in df.columns]

        # Availability flags
        df["has_t1"]  = df["t1_path"].apply(_is_valid_path)
        df["has_pet"] = df["pet_path"].apply(_is_valid_path)

        if mode == "complete":
            df = df[df["has_t1"] & df["has_pet"]]
        elif mode == "incomplete":
            df = df[~(df["has_t1"] & df["has_pet"])]
        # else: keep all

        self.df        = df.reset_index(drop=True)
        self.transform = transform

        n_t1  = int(df["has_t1"].sum())
        n_pet = int(df["has_pet"].sum())
        n_both = int((df["has_t1"] & df["has_pet"]).sum())
        label_counts = df["label"].value_counts().to_dict()
        print(f"  [{os.path.basename(csv_path)}] total={len(df):4d} "
              f"| T1={n_t1} PET={n_pet} both={n_both} | labels={label_counts}")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]

        label = _encode_label(row["label"])

        # T1 MRI
        t1 = None
        if row["has_t1"]:
            t1 = _load_nifti(str(row["t1_path"]).strip())
            if self.transform is not None:
                t1 = self.transform(t1)

        # PET
        pet = None
        if row["has_pet"]:
            pet = _load_nifti(str(row["pet_path"]).strip())
            if self.transform is not None:
                pet = self.transform(pet)

        return {
            "T1":    t1,    # numpy (1,D,H,W) or None
            "PET":   pet,   # numpy (1,D,H,W) or None
            "label": label,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Collate function
# ─────────────────────────────────────────────────────────────────────────────

def adni_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Collate a list of samples into batched tensors.

    Missing modalities → zero tensor + True in the corresponding *_missing mask.

    Returns dict with:
        "T1"          : (B,1,D,H,W) float32  (zeros where missing)
        "T1_missing"  : (B,) bool             (True = modality absent)
        "PET"         : (B,1,D,H,W) float32
        "PET_missing" : (B,) bool
        "label"       : (B,) long
    """
    B = len(batch)

    # Reference volume shape (128×128×128 for ADNI)
    shape = (1, 128, 128, 128)
    for s in batch:
        if s["T1"] is not None:
            shape = s["T1"].shape
            break
        if s["PET"] is not None:
            shape = s["PET"].shape
            break

    t1_tensor   = torch.zeros(B, *shape, dtype=torch.float32)
    pet_tensor  = torch.zeros(B, *shape, dtype=torch.float32)
    t1_missing  = torch.ones(B, dtype=torch.bool)
    pet_missing = torch.ones(B, dtype=torch.bool)
    labels      = torch.zeros(B, dtype=torch.long)

    for i, s in enumerate(batch):
        labels[i] = s["label"]
        if s["T1"] is not None:
            t1_tensor[i]  = torch.from_numpy(s["T1"])
            t1_missing[i] = False
        if s["PET"] is not None:
            pet_tensor[i]  = torch.from_numpy(s["PET"])
            pet_missing[i] = False

    return {
        "T1":          t1_tensor,
        "T1_missing":  t1_missing,
        "PET":         pet_tensor,
        "PET_missing": pet_missing,
        "label":       labels,
    }
