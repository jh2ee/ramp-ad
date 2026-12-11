# ramp/models/patch_feature_mae.py
# -*- coding: utf-8 -*-
"""
Patch-level intermediate feature reconstruction MAE.

Design principles:
  - Independent ModalityDecoder for each of T1/PET (modality-specific)
  - SNP: not a reconstruction target. Used only for FiLM conditioning.
  - Reconstruction target: patch features from an intermediate encoder layer (target_layer)
    -> a representation richer in spatial locality than the final-layer CLS
  - loss: MSE computed only at masked patch positions (visible positions excluded)

SNP FiLM conditioning (snp_conditioning=True):
  z_snp -> (gamma, beta) -> x' = (1 + gamma) * x + beta
  Conditions T1/PET reconstruction on the disease prior.

Extensibility (future):
  - cross-modal conditional reconstruction
  - ROI-weighted loss (hippocampus, temporal, etc.)
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn


class ModalityDecoder(nn.Module):
    """
    Lightweight Transformer decoder — used by T1 or PET alone.

    Intentionally shallow with depth=2.
    A deep decoder can reconstruct even when the encoder does not learn good
    representations, which is inefficient (it weakens the encoder regularization effect).

    norm_first=True (Pre-LN): more stable training at shallow depth.
    """

    def __init__(
        self,
        dim: int = 768,
        depth: int = 2,
        heads: int = 4,
        mlp_ratio: float = 2.0,
    ):
        super().__init__()
        dec_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=int(dim * mlp_ratio),
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(dec_layer, num_layers=depth)
        self.pred = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, N, D) -> (B, N, D)"""
        return self.pred(self.blocks(x))


class PatchFeatureMAE(nn.Module):
    """
    Modality-specific decoder MAE for patch feature reconstruction.

    Args:
        dim:               encoder hidden dim (default 768)
        decoder_depth:     decoder transformer depth (default 2, intentionally shallow)
        decoder_heads:     decoder attention heads
        decoder_mlp_ratio: decoder FFN ratio
        snp_conditioning:  SNP CLS -> FiLM conditioning on/off
        shared_decoder:    use the same decoder for T1/PET (for ablation)
    """

    def __init__(
        self,
        dim: int = 768,
        decoder_depth: int = 2,
        decoder_heads: int = 4,
        decoder_mlp_ratio: float = 2.0,
        snp_conditioning: bool = False,
        shared_decoder: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.snp_conditioning = snp_conditioning

        # Learnable mask token (shared across modalities)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        # Decoder positional embedding
        # mask_token has no positional information, so it must be added to the decoder input
        self._max_patches = 2048  # max patch count of 3D ViT (729) + headroom
        self.dec_pos_embed = nn.Parameter(torch.zeros(1, self._max_patches, dim))
        nn.init.trunc_normal_(self.dec_pos_embed, std=0.02)

        # Modality-specific decoders
        if shared_decoder:
            _shared = ModalityDecoder(dim, decoder_depth, decoder_heads, decoder_mlp_ratio)
            self.t1_decoder = _shared
            self.pet_decoder = _shared
        else:
            self.t1_decoder = ModalityDecoder(dim, decoder_depth, decoder_heads, decoder_mlp_ratio)
            self.pet_decoder = ModalityDecoder(dim, decoder_depth, decoder_heads, decoder_mlp_ratio)

        # SNP FiLM conditioning (optional)
        if snp_conditioning:
            self.snp_gamma = nn.Linear(dim, dim, bias=False)
            self.snp_beta  = nn.Linear(dim, dim, bias=False)
        else:
            self.snp_gamma = None
            self.snp_beta  = None

    def _apply_film(self, x: torch.Tensor, snp_feat: torch.Tensor) -> torch.Tensor:
        """
        FiLM: x = (1 + gamma(snp)) * x + beta(snp)
        snp_feat: (B, D) -> gamma/beta: (B, 1, D) for broadcasting
        """
        gamma = self.snp_gamma(snp_feat).unsqueeze(1)  # (B, 1, D)
        beta  = self.snp_beta(snp_feat).unsqueeze(1)   # (B, 1, D)
        return (1.0 + gamma) * x + beta

    def _decode_one(
        self,
        patches:  torch.Tensor,            # (B, N, D) final-layer patch tokens
        mask:     torch.Tensor,            # (B, N) bool — True = masked
        decoder:  ModalityDecoder,
        snp_feat: Optional[torch.Tensor],  # (B, D) or None
    ) -> torch.Tensor:
        """
        Replace masked positions with mask_token, then pass through the decoder.
        Returns: (B, N, D) — predictions for all positions (loss uses masked positions only)
        """
        B, N, D = patches.shape
        mask_exp = mask.unsqueeze(-1)               # (B, N, 1)
        mask_tok = self.mask_token.expand(B, N, D)  # (B, N, D)

        # Replace masked positions
        x = torch.where(mask_exp, mask_tok, patches)

        # Decoder positional embedding
        x = x + self.dec_pos_embed[:, :N, :]

        # SNP conditioning
        if self.snp_conditioning and snp_feat is not None:
            x = self._apply_film(x, snp_feat)

        return decoder(x)

    def forward(
        self,
        t1_input:  torch.Tensor,                      # (B, N_t1, D) final-layer
        pet_input: torch.Tensor,                      # (B, N_pet, D) final-layer
        t1_mask:   torch.Tensor,                      # (B, N_t1) bool
        pet_mask:  torch.Tensor,                      # (B, N_pet) bool
        snp_feat:  Optional[torch.Tensor] = None,     # (B, D) SNP CLS
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            t1_pred:  (B, N_t1, D)
            pet_pred: (B, N_pet, D)
        """
        t1_pred  = self._decode_one(t1_input,  t1_mask,  self.t1_decoder,  snp_feat)
        pet_pred = self._decode_one(pet_input, pet_mask, self.pet_decoder, snp_feat)
        return t1_pred, pet_pred
