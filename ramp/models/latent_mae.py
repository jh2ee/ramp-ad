# ramp/models/latent_mae.py
# -*- coding: utf-8 -*-

from typing import Optional
import torch
import torch.nn as nn

class LatentMAE(nn.Module):
    """
    MAE that reconstructs the latent vectors (tokens) themselves.
      - Input: tokens (B,M,D)  (e.g., 3 CLS tokens, or concatenated patch/sequence tokens)
      - Mask: mask (B,M,D)  True = masked (reconstruction target)
      - For real-missing cases, the trainer may set mask=True but still exclude them from the loss
    """

    def __init__(
        self,
        dim: int = 768,
        depth: int = 4,
        enc_depth: int = None,
        dec_depth: int = None,
        heads: int = 8,
        mlp_ratio: float = 4.0,
        num_modalities: int = 3,
    ):
        super().__init__()

        # Fall back to depth when enc_depth / dec_depth are unspecified (backward compatibility)
        enc_depth = enc_depth if enc_depth is not None else depth
        dec_depth = dec_depth if dec_depth is not None else depth

        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads,
            dim_feedforward=int(dim * mlp_ratio),
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=enc_depth)

        dec_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads,
            dim_feedforward=int(dim * mlp_ratio),
            batch_first=True,
            activation="gelu",
        )
        self.decoder = nn.TransformerEncoder(dec_layer, num_layers=dec_depth)

        # Modality embedding (0:t1, 1:pet, 2:snp)
        self.num_modalities = num_modalities
        self.mod_embed = nn.Embedding(num_modalities, dim)

        # Learnable vector used to replace dim-wise masked entries
        self.mask_embed = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.mask_embed, std=0.02)

        # Final prediction (reconstruction) head
        self.pred = nn.Linear(dim, dim)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor, mod_ids: Optional[torch.Tensor] = None):
        """
        tokens: (B,M,D)
        mask:   (B,M,D) where True replaces that dim with mask_embed
        mod_ids: (B,M) modality id of each token (0..num_modalities-1)
                - If None, assumes (M == num_modalities) and uses 0..M-1
        """
        B, M, D = tokens.shape
        if mod_ids is None:
            if M != self.num_modalities:
                raise ValueError(f"mod_ids is required when M({M}) != num_modalities({self.num_modalities})")
            mod_ids = torch.arange(M, device=tokens.device).unsqueeze(0).expand(B, M)

        x = tokens + self.mod_embed(mod_ids)

        # dim-wise masking: replace only masked dims with the mask_embed value
        x = torch.where(mask, self.mask_embed.expand(B, M, D), x)

        h = self.encoder(x)
        h = self.decoder(h)

        pred = self.pred(h)
        return pred
