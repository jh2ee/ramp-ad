"""
MADDi fusion — PyTorch port of the paper's `MM_SA_BA` mode
(training/train_all_modalities.py :: `multi_modal_model`).

Given three modality embeddings e1, e2, e3 of shape (B, D):
  1. Self-attention on each  → sa_1, sa_2, sa_3   (each (B, D))
  2. Bi-directional cross-modal attention between the SA outputs, in the
     paper's pair order:
         ca_12 = CrossBi(sa_1, sa_2)      (B, 2D)
         ca_23 = CrossBi(sa_2, sa_3)      (B, 2D)
         ca_13 = CrossBi(sa_1, sa_3)      (B, 2D)
  3. Concat cross-modal outputs with the ORIGINAL modality embeddings
     (this matches the paper — the concat uses `dense_img/snp/clinical`,
     not their SA outputs):
         merged = [ca_12, ca_23, ca_13, e1, e2, e3]    (B, 9D)
  4. Final Linear head → (B, num_classes)

Also provides `MM_BA`, `MM_SA`, and `None` fusion modes for ablation, matching
the four settings in the paper (Section 3.3).
"""
from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn


class KerasStyleMHA(nn.Module):
    """
    Keras-style multi-head attention that matches the paper's
    `tf.keras.layers.MultiHeadAttention(num_heads=4, key_dim=50)`.

    Unlike `torch.nn.MultiheadAttention`, this does NOT require
    `embed_dim % num_heads == 0`.  It uses:
        Q/K/V projections : embed_dim  -> num_heads * key_dim  (hidden)
        Output projection : hidden     -> embed_dim
    which is exactly the Keras layer's parameterisation and lets us reproduce
    MADDi's `dim=50, num_heads=4, key_dim=50` combo verbatim (hidden = 200).
    """

    def __init__(self, embed_dim: int, num_heads: int,
                 key_dim: Optional[int] = None, dropout: float = 0.0):
        super().__init__()
        if key_dim is None:
            key_dim = embed_dim         # paper uses key_dim=embed_dim=50
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.key_dim = key_dim
        self.hidden = num_heads * key_dim
        self.scale = key_dim ** -0.5

        self.q_proj = nn.Linear(embed_dim, self.hidden)
        self.k_proj = nn.Linear(embed_dim, self.hidden)
        self.v_proj = nn.Linear(embed_dim, self.hidden)
        self.o_proj = nn.Linear(self.hidden, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        B, Nq, _ = q.shape
        Nk = k.shape[1]

        Q = self.q_proj(q).view(B, Nq, self.num_heads, self.key_dim).transpose(1, 2)  # (B,H,Nq,Dk)
        K = self.k_proj(k).view(B, Nk, self.num_heads, self.key_dim).transpose(1, 2)
        V = self.v_proj(v).view(B, Nk, self.num_heads, self.key_dim).transpose(1, 2)

        attn = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, Nq, self.hidden)
        return self.o_proj(out)


def _sa(attn: KerasStyleMHA, x: torch.Tensor) -> torch.Tensor:
    """Self-attention on a (B, D) vector via 1-token sequence."""
    x_ = x.unsqueeze(1)                                # (B, 1, D)
    out = attn(x_, x_, x_)
    return out.squeeze(1)                              # (B, D)


def _bi_ca(
    attn_ab: KerasStyleMHA,
    attn_ba: KerasStyleMHA,
    a: torch.Tensor, b: torch.Tensor,
) -> torch.Tensor:
    """
    Bi-directional cross-modal attention on two (B, D) vectors.

    Following the paper's `cross_modal_attention`:
        a1 = MHA(query=a, key/value=b)
        a2 = MHA(query=b, key/value=a)
        return concat([a1, a2])  → (B, 2D)
    """
    a_ = a.unsqueeze(1); b_ = b.unsqueeze(1)
    o_ab = attn_ab(a_, b_, b_)                          # a attends to b
    o_ba = attn_ba(b_, a_, a_)                          # b attends to a
    return torch.cat([o_ab.squeeze(1), o_ba.squeeze(1)], dim=-1)  # (B, 2D)


class MADDiFusion(nn.Module):
    """
    MADDi fusion module (paper's `MM_SA_BA` by default).

    Args:
        dim:         per-modality embedding dim D (fusion latent).  In the
                     paper D=50; here it is a hyperparameter (typical 200–512
                     on top of stronger pretrained encoders).
        num_classes: output classes.  Paper: 3 (NC/MCI/AD).  Ours: 2 (AD/NC).
        num_heads:   MHA heads.  Paper: 4.
        dropout:     attention dropout inside every MHA layer.
        mode:        "MM_SA_BA" (default, best in paper) | "MM_BA" |
                     "MM_SA" | "None".
    """

    VALID_MODES = ("MM_SA_BA", "MM_BA", "MM_SA", "None")

    def __init__(
        self,
        dim: int = 50,
        num_classes: int = 2,
        num_heads: int = 4,
        key_dim: Optional[int] = None,
        dropout: float = 0.0,
        mode: str = "MM_SA_BA",
    ):
        super().__init__()
        assert mode in self.VALID_MODES, f"mode must be one of {self.VALID_MODES}"
        if key_dim is None:
            key_dim = dim               # paper: key_dim = 50 = dim
        self.dim = dim
        self.num_heads = num_heads
        self.key_dim = key_dim
        self.mode = mode

        def _mha():
            # Keras-style MHA — matches paper's MultiHeadAttention(4, key_dim=50)
            return KerasStyleMHA(
                embed_dim=dim, num_heads=num_heads, key_dim=key_dim,
                dropout=dropout,
            )

        # Self-attention layers (used by MM_SA and MM_SA_BA)
        if mode in ("MM_SA", "MM_SA_BA"):
            self.sa_1 = _mha(); self.sa_2 = _mha(); self.sa_3 = _mha()

        # Cross-modal bi-directional layers (used by MM_BA and MM_SA_BA)
        if mode in ("MM_BA", "MM_SA_BA"):
            # pair (1,2)
            self.ca_12_ab = _mha(); self.ca_12_ba = _mha()
            # pair (2,3)
            self.ca_23_ab = _mha(); self.ca_23_ba = _mha()
            # pair (1,3)
            self.ca_13_ab = _mha(); self.ca_13_ba = _mha()

        # concat dim depends on mode
        if mode == "MM_SA_BA":
            merged_dim = 3 * (2 * dim) + 3 * dim          # 9D
        elif mode == "MM_BA":
            merged_dim = 3 * (2 * dim) + 3 * dim          # 9D
        elif mode == "MM_SA":
            merged_dim = 3 * dim + 3 * dim                # 6D
        else:  # "None"
            merged_dim = 3 * dim                          # 3D
        self.merged_dim = merged_dim

        self.classifier = nn.Linear(merged_dim, num_classes)

    def forward(self, embeds: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            embeds: length-3 list of (B, D) tensors — [e1, e2, e3].
                    In our T1/PET/SNP setup the concrete order is fixed by the
                    caller (see MADDiMultiModal), but the fusion is symmetric.
        Returns:
            logits: (B, num_classes)
        """
        assert len(embeds) == 3, "MADDi fusion expects exactly 3 modalities."
        e1, e2, e3 = embeds

        if self.mode == "None":
            merged = torch.cat([e1, e2, e3], dim=-1)

        elif self.mode == "MM_SA":
            sa_1 = _sa(self.sa_1, e1)
            sa_2 = _sa(self.sa_2, e2)
            sa_3 = _sa(self.sa_3, e3)
            # Paper: concat SA outputs with the original embeddings
            merged = torch.cat([sa_1, sa_2, sa_3, e1, e2, e3], dim=-1)

        elif self.mode == "MM_BA":
            # Paper (MM_BA): cross-attention takes the RAW embeddings directly
            #   vt_att = CrossBi(dense_img, dense_clinical)
            #   av_att = CrossBi(dense_snp, dense_img)
            #   ta_att = CrossBi(dense_clinical, dense_snp)
            #   merged = [vt_att, av_att, ta_att, dense_img, dense_snp, dense_clinical]
            ca_12 = _bi_ca(self.ca_12_ab, self.ca_12_ba, e1, e2)
            ca_23 = _bi_ca(self.ca_23_ab, self.ca_23_ba, e2, e3)
            ca_13 = _bi_ca(self.ca_13_ab, self.ca_13_ba, e1, e3)
            merged = torch.cat([ca_12, ca_23, ca_13, e1, e2, e3], dim=-1)

        else:  # MM_SA_BA
            # Paper (MM_SA_BA):
            #   sa_i = SA(e_i);   cross uses SA outputs as inputs
            #   concat uses the ORIGINAL embeddings, not the SA outputs
            sa_1 = _sa(self.sa_1, e1)
            sa_2 = _sa(self.sa_2, e2)
            sa_3 = _sa(self.sa_3, e3)
            ca_12 = _bi_ca(self.ca_12_ab, self.ca_12_ba, sa_1, sa_2)
            ca_23 = _bi_ca(self.ca_23_ab, self.ca_23_ba, sa_2, sa_3)
            ca_13 = _bi_ca(self.ca_13_ab, self.ca_13_ba, sa_1, sa_3)
            merged = torch.cat([ca_12, ca_23, ca_13, e1, e2, e3], dim=-1)

        return self.classifier(merged)
