import pandas as pd
import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset


class MultimodalDataset(Dataset):
    """T1 + PET paired dataset for DCFMnet."""

    LABEL_MAP = {'CN': 0, 'NC': 0, 'AD': 1, 'sMCI': 0, 'pMCI': 1}

    def __init__(self, csv_path, require_both=True):
        df = pd.read_csv(csv_path)

        # Label encoding: CN/NC/sMCI=0, AD/pMCI=1
        df['label_enc'] = df['label'].map(self.LABEL_MAP)
        df = df.dropna(subset=['label_enc'])
        df['label_enc'] = df['label_enc'].astype(int)

        if require_both:
            df = df.dropna(subset=['t1_path', 'pet_path'])
            df = df[df['t1_path'].str.len() > 0]
            df = df[df['pet_path'].str.len() > 0]

        self.df = df.reset_index(drop=True)
        print(f"Loaded {len(self.df)} samples (neg: {(self.df['label_enc']==0).sum()}, pos: {(self.df['label_enc']==1).sum()})")

    def __len__(self):
        return len(self.df)

    def _load_nifti(self, path):
        img = nib.load(path).get_fdata().astype(np.float32)
        # Min-max normalize to [0, 1]
        img_min, img_max = img.min(), img.max()
        if img_max > img_min:
            img = (img - img_min) / (img_max - img_min)
        # Add channel dim: (1, D, H, W)
        return torch.from_numpy(img).unsqueeze(0)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        t1 = self._load_nifti(row['t1_path'])
        pet = self._load_nifti(row['pet_path'])
        label = torch.tensor(row['label_enc'], dtype=torch.float32)
        return t1, pet, label
