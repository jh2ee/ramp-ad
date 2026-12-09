"""
IMDL Dataset: Multimodal AD Dataset Loader

Handles incomplete multi-modal neuroimaging data (MRI and/or PET).
CSV format: phase,ptid,visit,label,t1_path,pet_path,snp
  - label: "CN" or "AD" (string)
  - empty string = missing modality
  - images: 128×128×128 NIfTI (.nii.gz)
"""

import os
import numpy as np
import pandas as pd
import torch
import nibabel as nib
from torch.utils.data import Dataset, Sampler


class MultimodalADDataset(Dataset):
    """
    Dataset for incomplete multi-modal neuroimaging data.
    Reads CSV with columns: phase, ptid, visit, label, t1_path, pet_path, snp

    Args:
        csv_path: path to CSV file
        mode: 'all' (keep all), 'complete' (both modalities only),
              'incomplete' (at least one missing)
    """

    LABEL_MAP = {'CN': 0, 'NC': 0, 'AD': 1, 'sMCI': 0, 'pMCI': 1, 'MCI': 1}

    def __init__(self, csv_path, mode='all'):
        df = pd.read_csv(csv_path)

        # Encode labels: CN/NC/sMCI=0, AD/pMCI=1
        df['label_enc'] = df['label'].map(self.LABEL_MAP)
        df = df.dropna(subset=['label_enc'])
        df['label_enc'] = df['label_enc'].astype(int)

        # Detect available modalities (empty string or NaN = missing)
        df['has_t1'] = df['t1_path'].notna() & (df['t1_path'].astype(str).str.len() > 0)
        df['has_pet'] = df['pet_path'].notna() & (df['pet_path'].astype(str).str.len() > 0)

        # Filter by mode
        if mode == 'complete':
            df = df[df['has_t1'] & df['has_pet']]
        elif mode == 'incomplete':
            df = df[~(df['has_t1'] & df['has_pet'])]

        df = df.reset_index(drop=True)
        self.df = df

        # Build complete / incomplete index lists
        self.complete_indices = df.index[df['has_t1'] & df['has_pet']].tolist()
        self.incomplete_indices = df.index[~(df['has_t1'] & df['has_pet'])].tolist()

        # Stats
        n_t1_only = len(df[df['has_t1'] & ~df['has_pet']])
        n_pet_only = len(df[~df['has_t1'] & df['has_pet']])
        n_both = len(self.complete_indices)
        label_counts = df['label'].value_counts().to_dict()
        print(f"  Dataset loaded from {csv_path}")
        print(f"    Total: {len(df)} | Complete(T1+PET): {n_both} | "
              f"T1-only: {n_t1_only} | PET-only: {n_pet_only}")
        print(f"    Labels: {label_counts}")

    def __len__(self):
        return len(self.df)

    @staticmethod
    def _load_nifti(path):
        """Load a NIfTI file, normalize to [0,1], add channel dim."""
        img = nib.load(path).get_fdata().astype(np.float32)
        lo, hi = img.min(), img.max()
        if hi > lo:
            img = (img - lo) / (hi - lo)
        return torch.from_numpy(img).unsqueeze(0)  # [1, D, H, W]

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # Load MRI (T1)
        mri = None
        if row['has_t1']:
            mri = self._load_nifti(row['t1_path'])

        # Load PET
        pet = None
        if row['has_pet']:
            pet = self._load_nifti(row['pet_path'])

        label = torch.tensor(row['label_enc'], dtype=torch.long)

        return {
            'mri': mri,
            'pet': pet,
            'label': label,
            'has_mri': mri is not None,
            'has_pet': pet is not None,
        }


class IMDLBatchSampler(Sampler):
    """
    Custom batch sampler: n_complete + n_incomplete subjects per batch.
    Paper default: 4 complete + 2 incomplete per mini-batch.
    """

    def __init__(self, dataset, n_complete=4, n_incomplete=2, shuffle=True):
        self.complete_indices = dataset.complete_indices
        self.incomplete_indices = dataset.incomplete_indices
        self.n_complete = n_complete
        self.n_incomplete = n_incomplete
        self.shuffle = shuffle

    def __iter__(self):
        complete = self.complete_indices.copy()
        incomplete = self.incomplete_indices.copy()

        if self.shuffle:
            np.random.shuffle(complete)
            np.random.shuffle(incomplete)

        c_idx, i_idx = 0, 0
        while c_idx + self.n_complete <= len(complete):
            batch = complete[c_idx:c_idx + self.n_complete]
            c_idx += self.n_complete

            if len(incomplete) > 0:
                for _ in range(self.n_incomplete):
                    batch.append(incomplete[i_idx % len(incomplete)])
                    i_idx += 1

            yield batch

    def __len__(self):
        return len(self.complete_indices) // self.n_complete


def imdl_collate_fn(batch):
    """
    Separate complete and incomplete subjects into groups.

    Returns:
        complete: dict with 'mri', 'pet', 'labels' tensors
        incomplete_list: list of dicts (one per modality pattern), or empty list
            Each dict has 'mri'/'pet' (tensor), 'labels', 'has_mri', 'has_pet'
    """
    complete_items = [item for item in batch if item['has_mri'] and item['has_pet']]
    mri_only_items = [item for item in batch if item['has_mri'] and not item['has_pet']]
    pet_only_items = [item for item in batch if not item['has_mri'] and item['has_pet']]

    complete = {
        'mri': torch.stack([item['mri'] for item in complete_items]),
        'pet': torch.stack([item['pet'] for item in complete_items]),
        'labels': torch.stack([item['label'] for item in complete_items]),
    }

    incomplete_list = []
    if len(mri_only_items) > 0:
        incomplete_list.append({
            'mri': torch.stack([item['mri'] for item in mri_only_items]),
            'labels': torch.stack([item['label'] for item in mri_only_items]),
            'has_mri': True,
            'has_pet': False,
        })
    if len(pet_only_items) > 0:
        incomplete_list.append({
            'pet': torch.stack([item['pet'] for item in pet_only_items]),
            'labels': torch.stack([item['label'] for item in pet_only_items]),
            'has_mri': False,
            'has_pet': True,
        })

    return complete, incomplete_list


# ============================================================
# Evaluation-only DataLoader (no batch sampler needed)
# ============================================================
def eval_collate_fn(batch):
    """
    Collate for evaluation: groups samples by modality pattern.

    Returns a list of group dicts (complete / mri_only / pet_only).
    Each group dict has 'mri'/'pet' (if available), 'labels',
    'has_mri', 'has_pet'.
    """
    complete_items = [item for item in batch if item['has_mri'] and item['has_pet']]
    mri_only_items = [item for item in batch if item['has_mri'] and not item['has_pet']]
    pet_only_items = [item for item in batch if not item['has_mri'] and item['has_pet']]

    groups = []
    if complete_items:
        groups.append({
            'mri': torch.stack([i['mri'] for i in complete_items]),
            'pet': torch.stack([i['pet'] for i in complete_items]),
            'labels': torch.stack([i['label'] for i in complete_items]),
            'has_mri': True,
            'has_pet': True,
        })
    if mri_only_items:
        groups.append({
            'mri': torch.stack([i['mri'] for i in mri_only_items]),
            'labels': torch.stack([i['label'] for i in mri_only_items]),
            'has_mri': True,
            'has_pet': False,
        })
    if pet_only_items:
        groups.append({
            'pet': torch.stack([i['pet'] for i in pet_only_items]),
            'labels': torch.stack([i['label'] for i in pet_only_items]),
            'has_mri': False,
            'has_pet': True,
        })
    return groups
