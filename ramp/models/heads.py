# ramp/models/heads.py
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F

class ProjectionHead(nn.Module):
    """
    Projection head for contrastive learning (simple 2-layer MLP).
    """
    def __init__(self, in_dim: int, out_dim: int = 256):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, in_dim)
        self.fc2 = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        x = F.gelu(self.fc1(x))
        x = self.fc2(x)
        x = F.normalize(x, dim=-1)
        return x

class ClassifierHead(nn.Module):
    """
    Head for downstream classification.
    - For binary labels, use out_dim=1 followed by sigmoid/BCE
    - For multi-class, use out_dim=K followed by softmax/CE
    """
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        return self.fc(x)


class VarLenTransformerClassifier(nn.Module):
    """
    Small Transformer-based classifier that takes variable-length modality tokens.
    Can predict using only the representations of present modalities even when some are missing.
    - Input: tokens (B, M, D), valid_mask (B, M) True = modality present
    - Excludes missing positions via key_padding_mask during attention, then mean-pools only valid tokens -> linear
    """
    def __init__(
        self,
        embed_dim: int,
        num_modalities: int,
        num_classes: int,
        depth: int = 2,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        drop: float = 0.1,
    ):
        super().__init__()
        self.num_modalities = num_modalities
        self.embed_dim = embed_dim

        self.mod_embed = nn.Embedding(num_modalities, embed_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            batch_first=True,
            activation="gelu",
            dropout=drop,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=depth)
        self.pool_drop = nn.Dropout(drop)
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(
        self,
        tokens: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        tokens: (B, M, D), valid_mask: (B, M) True = modality present
        key_padding_mask: positions that are True are excluded from attention (missing = True)
        """
        B, M, D = tokens.shape
        device = tokens.device

        mod_ids = torch.arange(M, device=device).unsqueeze(0).expand(B, M)
        x = tokens + self.mod_embed(mod_ids)  # (B, M, D)

        # key_padding_mask: (B, M), True = ignore
        key_padding_mask = ~valid_mask  # True = missing -> ignore

        h = self.transformer(x, src_key_padding_mask=key_padding_mask)  # (B, M, D)

        # mean pool only valid positions (per sample)
        valid_float = valid_mask.float().unsqueeze(-1)  # (B, M, 1)
        denom = valid_float.sum(dim=1).clamp(min=1e-6)  # (B, 1)
        pooled = (h * valid_float).sum(dim=1) / denom   # (B, D)

        pooled = self.pool_drop(pooled)
        logits = self.fc(pooled)  # (B, num_classes)
        return logits


class MAEOutputClassifier(nn.Module):
    """
    Classifier that takes the Latent MAE encoder output (reconstructed tokens) as input.
    - Input: mae_pred (B, M, D) -> flatten -> linear
    """
    def __init__(self, embed_dim: int, num_modalities: int, num_classes: int):
        super().__init__()
        self.fc = nn.Linear(num_modalities * embed_dim, num_classes)

    def forward(self, mae_pred: torch.Tensor) -> torch.Tensor:
        """mae_pred: (B, M, D)"""
        B = mae_pred.size(0)
        feat = mae_pred.flatten(1)  # (B, M*D)
        return self.fc(feat)  # (B, num_classes)

