# ramp/models/fusion_shaspec.py
# -*- coding: utf-8 -*-
"""
ShaSpec fusion head (classification)
====================================

Wang et al., "Multi-Modal Learning with Missing Modality via Shared-Specific
Feature Modelling", CVPR 2023.
https://arxiv.org/abs/2307.14126  (official: github.com/billhhh/ShaSpec)

Design (paper Fig.1/2, Eq.1-9):

  * Shared encoder  f_sha            : shared across all modalities   x^(i) → r^(i)
  * Specific encoder f_spec^(i)      : per-modality                   x^(i) → s^(i)
  * Residual fusion                  : f^(i) = f_proj([r^(i); s^(i)]) + r^(i)   (Eq.2)
  * Missing modality generation      : f^(n) = mean_{i≠n} r^(i)                 (Eq.4)
  * Prediction                       : all f^(i) → FC classifier                (Eq.3)
  * DCO (domain classification)      : s^(i) → modality id (CE)                 (Eq.5)
  * DAO (distribution alignment)     : align shared r^(i). This implementation
                                       uses the same L1 pairwise variant as the
                                       BraTS setting                            (Eq.8)
  * Total                            : L_task + α·L_dao + β·L_dco               (Eq.9)

Input x^(i) uses the modality CLS vector (B, D) from the pretrained encoder.
"""

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class _MLP(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, drop=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class ShaSpecClassifier(nn.Module):
    def __init__(
        self,
        dim: int,
        modalities: List[str],
        num_classes: int = 2,
        feat_dim: Optional[int] = None,
        drop: float = 0.1,
    ):
        super().__init__()
        self.modalities = list(modalities)
        self.N = len(self.modalities)
        self.dim = dim
        d = feat_dim or dim
        self.d = d

        # shared encoder (all modalities use the same parameters)
        self.shared_encoder = _MLP(dim, dim, d, drop)
        # per-modality specific encoder
        self.specific_encoder = nn.ModuleDict({
            m: _MLP(dim, dim, d, drop) for m in self.modalities
        })
        # residual fusion projection: [r; s] (2d) → d
        self.fusion_proj = nn.Linear(2 * d, d)

        # auxiliary classifier
        self.domain_classifier = nn.Linear(d, self.N)      # DCO: s → modality id

        # final prediction: concat fused features of all modalities → FC
        self.head = nn.Sequential(
            nn.Dropout(drop),
            nn.Linear(self.N * d, d),
            nn.GELU(),
            nn.Linear(d, num_classes),
        )

    def forward(self, feats: Dict[str, torch.Tensor], labels: Optional[torch.Tensor] = None):
        """
        feats: output of MultiModalBackbone.encode()
        Returns: (logits (B,C), aux_losses {"dco":..., "dao":...})
        """
        B = feats["t1_cls"].size(0)
        device = feats["t1_cls"].device

        r = {}           # shared features per modality
        s = {}           # specific features per modality
        valid = {}
        for m in self.modalities:
            x = feats[f"{m}_cls"]                     # (B, D)
            valid[m] = feats[f"valid_{m}"]            # (B,)
            r[m] = self.shared_encoder(x)            # (B, d)
            s[m] = self.specific_encoder[m](x)       # (B, d)

        # ── valid count (per sample) ──
        valid_stack = torch.stack([valid[m] for m in self.modalities], dim=1)  # (B, N)
        n_valid = valid_stack.float().sum(dim=1).clamp(min=1.0)                # (B,)

        # for missing generation: mean of shared features over present modalities (Eq.4)
        #   f^(n) = (1/|avail|) Σ_{i∈avail} r^(i)
        r_sum = torch.zeros(B, self.d, device=device)
        for m in self.modalities:
            r_sum = r_sum + r[m] * valid[m].float().unsqueeze(-1)
        r_mean_avail = r_sum / n_valid.unsqueeze(-1)                          # (B, d)

        # ── Residual fusion (Eq.2) / missing ones are generated (Eq.4) ──
        fused = []
        for m in self.modalities:
            f_present = self.fusion_proj(torch.cat([r[m], s[m]], dim=-1)) + r[m]  # (B, d)
            vm = valid[m].float().unsqueeze(-1)
            f_m = f_present * vm + r_mean_avail * (1.0 - vm)   # present→fusion, missing→generated
            fused.append(f_m)
        fused_cat = torch.cat(fused, dim=-1)                   # (B, N*d)

        logits = self.head(fused_cat)                          # (B, C)

        # ── Auxiliary losses ──
        aux: Dict[str, torch.Tensor] = {}

        # DCO: classify modality from the specific feature (present modalities only) (Eq.5)
        dco_logits, dco_targets = [], []
        for mi, m in enumerate(self.modalities):
            idx = torch.where(valid[m])[0]
            if idx.numel() > 0:
                dco_logits.append(self.domain_classifier(s[m][idx]))
                dco_targets.append(torch.full((idx.numel(),), mi, device=device, dtype=torch.long))
        if dco_logits:
            aux["dco"] = F.cross_entropy(torch.cat(dco_logits, 0), torch.cat(dco_targets, 0))

        # DAO: L1 alignment of shared features (Eq.8 / original train_SS.py).
        #   original sums over cyclic consecutive pairs: L1(r0,r1)+L1(r1,r2)+...+L1(r_{N-1},r0)
        #   use only samples where both are present.
        dao_terms = []
        mods = self.modalities
        for a in range(self.N):
            ma, mb = mods[a], mods[(a + 1) % self.N]
            both = valid[ma] & valid[mb]
            idx = torch.where(both)[0]
            if idx.numel() > 0:
                dao_terms.append(F.l1_loss(r[ma][idx], r[mb][idx]))
        if dao_terms:
            aux["dao"] = torch.stack(dao_terms).sum()

        return logits, aux
