# ramp/models/fusion_mmformer.py
# -*- coding: utf-8 -*-
"""
mmFormer fusion head — faithful port of the original (excluding encoder; fusion module params identical)
==============================================================================

Zhang et al., "mmFormer: Multimodal Medical Transformer for Incomplete
Multimodal Learning of Brain Tumor Segmentation", MICCAI 2022.
github.com/YaoZhang93/mmFormer

The original fusion part (IntraFormer / InterFormer) is ported as-is. Original constants:
  transformer_basic_dims = 512
  mlp_dim                = 4096
  num_heads              = 8
  depth                  = 1          (shared by IntraFormer / InterFormer)
  dropout_rate           = 0.1
  per-modality pos: nn.Parameter(1, N_tokens, 512); the Transformer adds pos at every layer

The segmentation decoder is replaced with classification:
  * After IntraFormer, modality-specific representation → (deep supervision) per-modality auxiliary classifier = sep loss
  * After InterFormer, modality-invariant representation → mean pool → classifier = fuse loss
  * loss = fuse + Σ sep   (original train.py: fuse + sep + prm, all weight 1.0)

Since the encoder uses the project's pretrained encoder (768-d), instead of the
original encode_conv (128→512) only a 768→512 projection is placed encoder-side
(this is the only difference from the original).
"""

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# original constants
TRANSFORMER_DIM = 512
MLP_DIM = 4096
NUM_HEADS = 8
DEPTH = 1
DROPOUT = 0.1


# ───────── Transformer block from the original mmformer.py, as-is ─────────
class SelfAttention(nn.Module):
    def __init__(self, dim, heads=8, qkv_bias=False, qk_scale=None, dropout_rate=0.0):
        super().__init__()
        self.num_heads = heads
        head_dim = dim // heads
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(dropout_rate)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(dropout_rate)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(x))


class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__(); self.fn = fn

    def forward(self, x):
        return self.fn(x) + x


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__(); self.norm = nn.LayerNorm(dim); self.fn = fn

    def forward(self, x):
        return self.fn(self.norm(x))


class PreNormDrop(nn.Module):
    def __init__(self, dim, dropout_rate, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim); self.dropout = nn.Dropout(p=dropout_rate); self.fn = fn

    def forward(self, x):
        return self.dropout(self.fn(self.norm(x)))


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout_rate):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim), nn.GELU(), nn.Dropout(p=dropout_rate),
            nn.Linear(hidden_dim, dim), nn.Dropout(p=dropout_rate),
        )

    def forward(self, x):
        return self.net(x)


class Transformer(nn.Module):
    """Original Transformer: add pos at each layer, then attention+FFN."""
    def __init__(self, embedding_dim, depth, heads, mlp_dim, dropout_rate=0.1):
        super().__init__()
        self.depth = depth
        self.cross_attention_list = nn.ModuleList([
            Residual(PreNormDrop(embedding_dim, dropout_rate,
                                 SelfAttention(embedding_dim, heads=heads, dropout_rate=dropout_rate)))
            for _ in range(depth)
        ])
        self.cross_ffn_list = nn.ModuleList([
            Residual(PreNorm(embedding_dim, FeedForward(embedding_dim, mlp_dim, dropout_rate)))
            for _ in range(depth)
        ])

    def forward(self, x, pos):
        for j in range(self.depth):
            x = x + pos
            x = self.cross_attention_list[j](x)
            x = self.cross_ffn_list[j](x)
        return x


# ──────────────────────────── mmFormer head ──────────────────────────────
class MMFormerClassifier(nn.Module):
    def __init__(
        self,
        dim: int,                       # pretrained encoder dim (768)
        modalities: List[str],
        token_counts: Dict[str, int],
        num_classes: int = 2,
        transformer_dim: int = TRANSFORMER_DIM,
        mlp_dim: int = MLP_DIM,
        heads: int = NUM_HEADS,
        depth: int = DEPTH,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        self.modalities = list(modalities)
        self.td = transformer_dim

        # encoder-side: 768 → 512 projection (corresponds to the original encode_conv)
        self.encode_proj = nn.ModuleDict({m: nn.Linear(dim, transformer_dim) for m in self.modalities})

        # IntraFormer: per-modality pos + Transformer + auxiliary (sep) classifier
        self.pos = nn.ParameterDict()
        self.intra = nn.ModuleDict()
        self.sep_head = nn.ModuleDict()
        for m in self.modalities:
            self.pos[m] = nn.Parameter(torch.zeros(1, token_counts[m], transformer_dim))
            nn.init.trunc_normal_(self.pos[m], std=0.02)
            self.intra[m] = Transformer(transformer_dim, depth, heads, mlp_dim, dropout)
            self.sep_head[m] = nn.Linear(transformer_dim, num_classes)

        # InterFormer: self-attention over concatenated tokens
        self.inter = Transformer(transformer_dim, depth, heads, mlp_dim, dropout)
        self.fuse_head = nn.Linear(transformer_dim, num_classes)

    @staticmethod
    def _masked_mean(tokens, valid):
        pooled = tokens.mean(dim=1)
        return pooled * valid.float().unsqueeze(-1)

    def forward(self, feats: Dict[str, torch.Tensor], labels: Optional[torch.Tensor] = None):
        B = feats[f"{self.modalities[0]}_tokens"].size(0)
        device = feats[f"{self.modalities[0]}_tokens"].device

        intra_tokens, pos_list, valid_list = [], [], []
        aux_losses: Dict[str, torch.Tensor] = {}

        for m in self.modalities:
            tok = self.encode_proj[m](feats[f"{m}_tokens"])     # (B,N,512)
            valid = feats[f"valid_{m}"]

            h = self.intra[m](tok, self.pos[m])                 # IntraFormer
            h = h * valid.float().view(B, 1, 1)                 # MaskModal (missing → 0)

            # deep supervision (sep loss): present samples only
            if labels is not None and valid.any():
                idx = torch.where(valid)[0]
                pooled = self._masked_mean(h, valid)[idx]
                aux_losses[f"sep_{m}"] = F.cross_entropy(self.sep_head[m](pooled), labels[idx])

            intra_tokens.append(h)
            pos_list.append(self.pos[m].expand(B, -1, -1))
            valid_list.append(valid.view(B, 1).expand(B, tok.size(1)))

        # InterFormer: concat tokens + concat pos
        tokens = torch.cat(intra_tokens, dim=1)                 # (B,T,512)
        pos = torch.cat(pos_list, dim=1)                        # (B,T,512)
        token_valid = torch.cat(valid_list, dim=1)              # (B,T)

        h = self.inter(tokens, pos)                             # (B,T,512)
        # modality-invariant representation → mean pool over valid tokens
        vf = token_valid.float().unsqueeze(-1)
        pooled = (h * vf).sum(dim=1) / vf.sum(dim=1).clamp(min=1e-6)
        logits = self.fuse_head(pooled)                         # (B,C)
        return logits, aux_losses
