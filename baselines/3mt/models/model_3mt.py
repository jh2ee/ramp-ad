"""
3MT — Multi-Modal Mixing Transformer (NeuroImage 2023)

Configured for ADNI T1-MRI + PET incomplete multimodal classification.

Modalities (N=2):
  1. T1 MRI  — ImageEmbedding (CNN-Transformer → 512-D)
  2. PET     — ImageEmbedding (separate CNN-Transformer → 512-D)

Architecture per CMT (Fig. 3):
  Q_in → LN → Self-Attn → ⊕ → Cross-Attn(K,V=e_m) → ⊕ → Q_out

Each CMT has an auxiliary classifier head.
Final classifier = auxiliary head of the last CMT.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn

from .cmt import CMT
from .embeddings import ImageEmbedding


# ─────────────────────────────────────────────────────────────────────────────
# Classifier head  (Section 3.5)
# ─────────────────────────────────────────────────────────────────────────────

class ClassifierHead(nn.Module):
    """
    2-layer dense classifier:
      Linear(dim → 512) → LeakyReLU → Linear(512 → num_classes)
    No weight sharing across heads.
    """

    def __init__(self, dim: int = 512, num_classes: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 512),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ─────────────────────────────────────────────────────────────────────────────
# Full 3MT model
# ─────────────────────────────────────────────────────────────────────────────

class ThreeMT(nn.Module):
    """
    Multi-Modal Mixing Transformer (3MT) for T1-MRI + PET classification.

    Args:
        dim:           latent query / embedding dimension (paper: 512)
        nhead:         attention heads (paper: 8)
        num_classes:   number of output classes (default 2: AD vs CN)
        dropout:       attention dropout
        img_embed_dim: intermediate CNN channel size (paper: 256)
        p_mdrop:       modality dropout probability (paper: 0.5)
    """

    # Ordered list of modality names (CMT sequence order)
    MODALITIES = ["T1", "PET"]

    def __init__(
        self,
        dim:           int   = 512,
        nhead:         int   = 8,
        num_classes:   int   = 2,
        dropout:       float = 0.1,
        img_embed_dim: int   = 256,
        p_mdrop:       float = 0.5,
    ):
        super().__init__()
        self.dim = dim

        # ── Learned latent query Q_L : (1, 1, 512) ───────────────────────
        self.query = nn.Parameter(torch.empty(1, 1, dim))
        nn.init.trunc_normal_(self.query, std=0.02)

        # ── Modality embedding modules (one per modality) ─────────────────
        # Separate CNN-Transformer encoders for T1 and PET
        self.embeddings = nn.ModuleDict({
            name: ImageEmbedding(
                embed_dim=img_embed_dim,
                out_dim=dim,
                nhead=nhead,
                dropout=dropout,
                p_mdrop=p_mdrop,
            )
            for name in self.MODALITIES
        })

        # ── Cascaded Modality Transformer blocks (N = 2) ──────────────────
        self.cmts = nn.ModuleList([
            CMT(dim=dim, nhead=nhead, dropout=dropout)
            for _ in self.MODALITIES
        ])

        # ── Classifier heads (one per CMT; last one = final classifier) ───
        self.classifiers = nn.ModuleList([
            ClassifierHead(dim=dim, num_classes=num_classes)
            for _ in self.MODALITIES
        ])

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(
        self,
        inputs:       Dict[str, torch.Tensor],
        missing_mask: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            inputs:
                "T1"  : (B, 1, D, H, W) float — zero tensor if missing
                "PET" : (B, 1, D, H, W) float — zero tensor if missing

            missing_mask:
                "T1"  : (B,) bool — True = this sample's T1 is missing
                "PET" : (B,) bool — True = this sample's PET is missing
                During training, MDrop inside ImageEmbedding handles dropout.
                During inference, pass actual missing flags here.

        Returns:
            dict:
                "logits"     : (B, num_classes)  — final prediction
                "aux_logits" : list[(B, num_classes)] — from intermediate CMTs
                               (empty list when N=1; contains CMT-1 output when N>1)
        """
        B      = next(v for v in inputs.values() if v is not None).shape[0]
        device = next(self.parameters()).device

        Q = self.query.expand(B, -1, -1).clone()  # (B, 1, dim)

        aux_logits: List[torch.Tensor] = []

        for i, name in enumerate(self.MODALITIES):
            # ── Compute modality embedding ─────────────────────────────────
            raw = inputs.get(name)
            if raw is not None:
                e = self.embeddings[name](raw.to(device))   # (B, dim)
            else:
                e = torch.zeros(B, self.dim, device=device)

            # ── Apply explicit missing mask at inference ───────────────────
            if missing_mask is not None and name in missing_mask:
                mask = missing_mask[name].to(device)         # (B,) bool
                e = e * (~mask).float().unsqueeze(-1)        # zero missing

            # ── CMT injection ─────────────────────────────────────────────
            Q = self.cmts[i](Q, e)                           # (B, 1, dim)

            # ── Auxiliary / final classifier ──────────────────────────────
            logit = self.classifiers[i](Q.squeeze(1))        # (B, num_classes)
            aux_logits.append(logit)

        return {
            "logits":     aux_logits[-1],
            "aux_logits": aux_logits[:-1],
        }

    # ── Loss ──────────────────────────────────────────────────────────────────

    @staticmethod
    def compute_loss(
        outputs:    Dict[str, torch.Tensor],
        labels:     torch.Tensor,
        aux_weight: float = 1.0,
    ) -> torch.Tensor:
        """
        Total CE loss = CE(final) + aux_weight * sum(CE(aux_i))

        Args:
            outputs:    dict from forward()
            labels:     (B,) long
            aux_weight: weight on auxiliary losses (paper trains all equally)
        """
        ce   = nn.CrossEntropyLoss()
        loss = ce(outputs["logits"], labels)
        for aux in outputs["aux_logits"]:
            loss = loss + aux_weight * ce(aux, labels)
        return loss
