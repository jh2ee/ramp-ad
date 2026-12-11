# ramp/data/csv_dataset.py
# -*- coding: utf-8 -*-

from typing import Dict, Any, List, Optional
import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset

class MultiModalCSVDataset(Dataset):
    """
    CSV-based multimodal dataset (updated version)

    Supported columns:
      - t1_path
      - pet_path
      - snp (subject id)
      - label (used downstream, optional)
    """
    def __init__(
        self,
        csv_path: str,
        t1_col: str = "t1_path",
        pet_col: str = "pet_path",
        snp_col: str = "snp",
        label_col: str = "label",
        snp_pt_path: Optional[str] = None,
        snp_gene_list: Optional[List[str]] = None,
        transform=None,
    ):
        self.df = pd.read_csv(csv_path)
        self.t1_col = t1_col
        self.pet_col = pet_col
        self.snp_col = snp_col
        self.label_col = label_col
        self.transform = transform
        self.snp_gene_list = [g.strip() for g in (snp_gene_list or []) if str(g).strip()]
        self.snp_pt_path = snp_pt_path
        self.snp_gene_order: List[str] = []
        self.snp_data: Dict[str, Dict[str, Any]] = {}
        if snp_pt_path:
            self._load_snp_pt(snp_pt_path)

    @staticmethod
    def _is_missing(x) -> bool:
        if x is None:
            return True
        if isinstance(x, float) and np.isnan(x):
            return True
        if isinstance(x, str) and len(x.strip()) == 0:
            return True
        return False

    def _load_snp_pt(self, snp_pt_path: str):
        if not os.path.isfile(snp_pt_path):
            raise FileNotFoundError(f"SNP pt file not found: {snp_pt_path}")

        obj = torch.load(snp_pt_path, map_location="cpu")
        if not isinstance(obj, dict):
            raise ValueError("Invalid SNP pt format: top-level object must be dict")

        gene_order = obj.get("gene_order", [])
        data = obj.get("data", {})
        if not isinstance(gene_order, list):
            raise ValueError("Invalid SNP pt format: gene_order must be list")
        if not isinstance(data, dict):
            raise ValueError("Invalid SNP pt format: data must be dict")

        self.snp_gene_order = [str(g) for g in gene_order]
        self.snp_data = data

    @staticmethod
    def _normalize_subject_id(subject_id: Any) -> str:
        s = str(subject_id).strip()
        if s.endswith(".0"):
            s = s[:-2]
        return s

    def _get_snp_sequences(self, subject_id: Any) -> List[str]:
        """
        Return the list of gene sequences for the given subject_id.
        Preserves gene_order order; genes with no sequence are filled with an empty string ("").
        Returns: List[str], length = len(genes_to_use)
        """
        if self._is_missing(subject_id):
            return []
        if not self.snp_data:
            return []

        sid = self._normalize_subject_id(subject_id)
        subject = self.snp_data.get(sid)
        if subject is None:
            return []

        gene_names = [str(g) for g in subject.get("gene_names", [])]
        sequences = [str(s) for s in subject.get("sequences", [])]
        if len(gene_names) == 0 or len(sequences) == 0:
            return []

        gene_to_seq = {g: seq for g, seq in zip(gene_names, sequences)}
        if self.snp_gene_list:
            genes_to_use = self.snp_gene_list
        elif len(self.snp_gene_order) > 0:
            genes_to_use = self.snp_gene_order
        else:
            genes_to_use = gene_names

        # preserve gene_order order; fill missing genes with an empty string
        ordered_seqs = [gene_to_seq.get(gene, "").strip() for gene in genes_to_use]

        return ordered_seqs

    def get_full_modal_indices(self) -> List[int]:
        """Return the list of positional indices of samples that have t1, pet, and snp all present."""
        indices = []
        for i in range(len(self.df)):
            row = self.df.iloc[i]
            if self._is_missing(row.get(self.t1_col, "")):
                continue
            if self._is_missing(row.get(self.pet_col, "")):
                continue
            if len(self._get_snp_sequences(row.get(self.snp_col, ""))) == 0:
                continue
            indices.append(i)
        return indices

    def get_imaging_full_indices(self) -> List[int]:
        """Return the list of indices of samples that have both t1 and pet present (regardless of SNP)."""
        indices = []
        for i in range(len(self.df)):
            row = self.df.iloc[i]
            if self._is_missing(row.get(self.t1_col, "")):
                continue
            if self._is_missing(row.get(self.pet_col, "")):
                continue
            indices.append(i)
        return indices

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]

        t1_path = row.get(self.t1_col, "")
        pet_path = row.get(self.pet_col, "")
        label = row.get(self.label_col, 0)
        ptid  = str(row.get("ptid", idx)).strip()  # subject id (index if absent)

        snp_sequences = self._get_snp_sequences(row.get(self.snp_col, ""))
        missing_t1 = self._is_missing(t1_path)
        missing_pet = self._is_missing(pet_path)
        missing_snp = len(snp_sequences) == 0

        sample: Dict[str, Any] = {
            "label": self._parse_label(label),
            "ptid":  ptid,
            "missing_t1": missing_t1,
            "missing_pet": missing_pet,
            "missing_snp": missing_snp,
            "snp_sequences": snp_sequences,  # List[str], per-gene sequences
        }
        # exclude the key from the dict for a missing modality ->
        # so MONAI LoadImaged(allow_missing_keys=True) skips it correctly
        if not missing_t1:
            sample["t1"] = str(t1_path)
        if not missing_pet:
            sample["pet"] = str(pet_path)

        if self.transform is not None:
            sample = self.transform(sample)

        return sample

    def _parse_label(self, label):
        if self._is_missing(label):
            return 0

        if isinstance(label, (int, float)):
            return int(label)

        label = str(label).strip()

        label_map = {
            "AD": 1,
            "pMCI": 1,
            "MCI": 1,
            "CN": 0,
            "NC": 0,
            "sMCI": 0,
        }

        if label in label_map:
            return label_map[label]

        # also allow strings like "0", "1"
        try:
            return int(label)
        except ValueError:
            raise ValueError(f"Unsupported label value: {label}")