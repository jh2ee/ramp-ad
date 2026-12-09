"""
Three types of modality embeddings used in 3MT (Section 3.2):

1. CategoricalEmbedding  – lookup table for non-ordinal categorical data
                           (e.g. Gender: 0/1, APOE4 genotype: 0/1/2)
2. OrdinalEmbedding      – fully-connected linear layer for ordinal scalars
                           (e.g. Age, MMSE, ADAS scores)
3. ImageEmbedding        – CNN+Transformer encoder for 3D MRI volumes
                           wraps ImageEncoder with an optional MDrop
"""
import torch
import torch.nn as nn

from .image_encoder import ImageEncoder
from .mdrop import MDrop


class CategoricalEmbedding(nn.Module):
    """
    Embed a categorical (integer-coded) scalar into a 512-D vector.

    Args:
        num_categories: number of distinct category values
        embed_dim:      output embedding dimension (default 512)
        p_mdrop:        modality dropout probability
    """

    def __init__(self, num_categories: int, embed_dim: int = 512, p_mdrop: float = 0.5):
        super().__init__()
        self.embedding = nn.Embedding(num_categories, embed_dim)
        self.mdrop     = MDrop(p=p_mdrop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B,) long tensor of category indices
        Returns:
            (B, embed_dim)
        """
        e = self.embedding(x)   # (B, embed_dim)
        return self.mdrop(e)


class OrdinalEmbedding(nn.Module):
    """
    Embed an ordinal scalar (or small 1-D feature vector) into 512-D.

    Args:
        in_features:  dimensionality of the raw input (default 1 for a scalar)
        embed_dim:    output embedding dimension (default 512)
        p_mdrop:      modality dropout probability
    """

    def __init__(self, in_features: int = 1, embed_dim: int = 512, p_mdrop: float = 0.5):
        super().__init__()
        self.linear = nn.Linear(in_features, embed_dim)
        self.mdrop  = MDrop(p=p_mdrop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B,) or (B, in_features) float tensor
        Returns:
            (B, embed_dim)
        """
        if x.dim() == 1:
            x = x.unsqueeze(-1)   # (B, 1)
        e = self.linear(x)        # (B, embed_dim)
        return self.mdrop(e)


class ImageEmbedding(nn.Module):
    """
    Embed a 3D MRI volume (B, 1, D, H, W) into a 512-D vector.

    Wraps ImageEncoder and adds modality dropout.

    Args:
        embed_dim:   CNN/transformer intermediate dimension (default 256)
        out_dim:     final embedding dimension (default 512)
        nhead:       transformer heads (default 8)
        num_layers:  transformer encoder layers (default 1)
        p_mdrop:     modality dropout probability
    """

    def __init__(
        self,
        embed_dim: int = 256,
        out_dim:   int = 512,
        nhead:     int = 8,
        num_layers: int = 1,
        dropout:   float = 0.1,
        p_mdrop:   float = 0.5,
    ):
        super().__init__()
        self.encoder = ImageEncoder(
            in_channels=1,
            embed_dim=embed_dim,
            out_dim=out_dim,
            nhead=nhead,
            num_transformer_layers=num_layers,
            dropout=dropout,
        )
        self.mdrop = MDrop(p=p_mdrop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 1, D, H, W)
        Returns:
            (B, out_dim)
        """
        e = self.encoder(x)
        return self.mdrop(e)
