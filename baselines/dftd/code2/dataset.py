"""
Dataset for DFTD training.
Supports three modes:
  - 'complete':   only samples with BOTH T1 and PET
  - 'incomplete': only samples with T1 but missing PET
  - 'all':        all samples with at least T1
"""

import pandas as pd
import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset


class MultimodalDataset(Dataset):
    LABEL_MAP = {'CN': 0, 'NC': 0, 'AD': 1, 'sMCI': 0, 'pMCI': 1, 'MCI': 1}

    def __init__(self, csv_path, mode='complete'):
        df = pd.read_csv(csv_path)
        df['label_enc'] = df['label'].map(self.LABEL_MAP)
        df = df.dropna(subset=['label_enc'])
        df['label_enc'] = df['label_enc'].astype(int)

        has_t1 = df['t1_path'].notna() & (df['t1_path'].str.len() > 0)
        has_pet = df['pet_path'].notna() & (df['pet_path'].str.len() > 0)

        if mode == 'complete':
            df = df[has_t1 & has_pet]
        elif mode == 'incomplete':
            df = df[has_t1 & ~has_pet]
        elif mode == 'all':
            df = df[has_t1]
        else:
            raise ValueError(f"Unknown mode: {mode}")

        self.df = df.reset_index(drop=True)
        self.mode = mode
        n_neg = (self.df['label_enc'] == 0).sum()
        n_pos = (self.df['label_enc'] == 1).sum()
        print(f"[{mode}] {len(self.df)} samples (neg={n_neg}, pos={n_pos})")

    def __len__(self):
        return len(self.df)

    @staticmethod
    def _load_nifti(path):
        img = nib.load(path).get_fdata().astype(np.float32)
        lo, hi = img.min(), img.max()
        if hi > lo:
            img = (img - lo) / (hi - lo)
        return torch.from_numpy(img).unsqueeze(0)   # [1, D, H, W]

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        t1 = self._load_nifti(row['t1_path'])
        label = torch.tensor(row['label_enc'], dtype=torch.long)

        has_pet = pd.notna(row['pet_path']) and len(str(row['pet_path'])) > 0
        if has_pet:
            pet = self._load_nifti(row['pet_path'])
        else:
            pet = None

        return t1, pet, label
