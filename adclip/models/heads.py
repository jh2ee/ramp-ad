# adclip/models/heads.py
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F

class ProjectionHead(nn.Module):
    """
    contrastive용 projection head (간단한 2-layer MLP).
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
    다운스트림 분류용 head.
    - label이 binary면 out_dim=1 후 sigmoid/BCE
    - multi-class면 out_dim=K 후 softmax/CE
    """
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        return self.fc(x)


class VarLenTransformerClassifier(nn.Module):
    """
    가변 길이 모달리티 토큰을 입력받는 소형 Transformer 기반 분류기.
    일부 모달리티가 누락되어도 존재하는 모달리티의 표현만으로 예측 가능.
    - 입력: tokens (B, M, D), valid_mask (B, M) True = 해당 모달 존재
    - key_padding_mask로 누락 위치를 제외하고 attention 후, valid 토큰만 mean pool -> linear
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
        tokens: (B, M, D), valid_mask: (B, M) True = 모달리티 존재
        key_padding_mask: True인 위치는 attention에서 제외 (누락 = True)
        """
        B, M, D = tokens.shape
        device = tokens.device

        mod_ids = torch.arange(M, device=device).unsqueeze(0).expand(B, M)
        x = tokens + self.mod_embed(mod_ids)  # (B, M, D)

        # key_padding_mask: (B, M), True = ignore
        key_padding_mask = ~valid_mask  # True = missing -> ignore

        h = self.transformer(x, src_key_padding_mask=key_padding_mask)  # (B, M, D)

        # valid 위치만 mean pool (샘플별)
        valid_float = valid_mask.float().unsqueeze(-1)  # (B, M, 1)
        denom = valid_float.sum(dim=1).clamp(min=1e-6)  # (B, 1)
        pooled = (h * valid_float).sum(dim=1) / denom   # (B, D)

        pooled = self.pool_drop(pooled)
        logits = self.fc(pooled)  # (B, num_classes)
        return logits


class MAEOutputClassifier(nn.Module):
    """
    Latent MAE encoder의 출력(복원된 토큰)을 입력으로 하는 분류기.
    - 입력: mae_pred (B, M, D) -> flatten -> linear
    """
    def __init__(self, embed_dim: int, num_modalities: int, num_classes: int):
        super().__init__()
        self.fc = nn.Linear(num_modalities * embed_dim, num_classes)

    def forward(self, mae_pred: torch.Tensor) -> torch.Tensor:
        """mae_pred: (B, M, D)"""
        B = mae_pred.size(0)
        feat = mae_pred.flatten(1)  # (B, M*D)
        return self.fc(feat)  # (B, num_classes)

