# ramp/models/raw_pixel_mae.py
# -*- coding: utf-8 -*-
"""
Raw pixel patch reconstruction MAE.

Same structure as PatchFeatureMAE but with a different reconstruction target:
  - PatchFeatureMAE: encoder intermediate-layer features (768-dim)
  - RawPixelMAE:     raw pixel patches (patch_h x patch_w x in_chans dim)

Design:
  - Independent decoder for each of T1/PET (modality-specific, output dim = patch_dim)
  - SNP: not a reconstruction target, used only for FiLM conditioning
  - Always processed per-slice (raw pixels are slice-specific)
  - per-patch normalization (as in the MAE paper): normalize the target per patch
    -> prevents the loss from being dominated by high-intensity patches
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn


class RawPixelDecoder(nn.Module):
    """
    Lightweight Transformer decoder for raw pixel reconstruction.

    Same structure as PatchFeatureMAE's ModalityDecoder, except the
    pred head output dim is changed to patch_dim (the pixel dimension).
    """

    def __init__(
        self,
        dim: int = 768,
        out_dim: int = 256,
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
        self.pred = nn.Linear(dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, N, D) -> (B, N, out_dim)"""
        return self.pred(self.blocks(x))


class RawPixelMAE(nn.Module):
    """
    Modality-specific decoder MAE for raw pixel reconstruction.

    Args:
        dim:               encoder hidden dim (default 768)
        t1_patch_size:     T1 encoder's 2D patch size (e.g., 16 for BioMedCLIP)
        pet_patch_size:    PET encoder's 2D patch size
        in_chans:          number of input image channels (usually 1 for medical images)
        decoder_depth:     decoder transformer depth
        decoder_heads:     decoder attention heads
        decoder_mlp_ratio: decoder FFN ratio
        snp_conditioning:  SNP CLS -> FiLM conditioning on/off
        shared_decoder:    use the same decoder for T1/PET (for ablation)
        per_patch_norm:    normalize the target per-patch (as in the MAE paper)
    """

    def __init__(
        self,
        dim: int = 768,
        t1_patch_size: int = 16,
        pet_patch_size: int = 16,
        in_chans: int = 1,
        decoder_depth: int = 2,
        decoder_heads: int = 4,
        decoder_mlp_ratio: float = 2.0,
        snp_conditioning: bool = False,
        shared_decoder: bool = False,
        per_patch_norm: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.t1_patch_size = t1_patch_size
        self.pet_patch_size = pet_patch_size
        self.in_chans = in_chans
        self.per_patch_norm = per_patch_norm
        self.snp_conditioning = snp_conditioning

        t1_patch_dim = t1_patch_size * t1_patch_size * in_chans
        pet_patch_dim = pet_patch_size * pet_patch_size * in_chans

        # Learnable mask token (shared across modalities)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        # Decoder positional embedding
        self._max_patches = 2048
        self.dec_pos_embed = nn.Parameter(torch.zeros(1, self._max_patches, dim))
        nn.init.trunc_normal_(self.dec_pos_embed, std=0.02)

        # Modality-specific decoders (output dim = pixel patch dim)
        if shared_decoder:
            assert t1_patch_dim == pet_patch_dim, \
                f"shared_decoder requires same patch_dim: t1={t1_patch_dim} != pet={pet_patch_dim}"
            _shared = RawPixelDecoder(dim, t1_patch_dim, decoder_depth, decoder_heads, decoder_mlp_ratio)
            self.t1_decoder = _shared
            self.pet_decoder = _shared
        else:
            self.t1_decoder = RawPixelDecoder(dim, t1_patch_dim, decoder_depth, decoder_heads, decoder_mlp_ratio)
            self.pet_decoder = RawPixelDecoder(dim, pet_patch_dim, decoder_depth, decoder_heads, decoder_mlp_ratio)

        # SNP FiLM conditioning (optional)
        if snp_conditioning:
            self.snp_gamma = nn.Linear(dim, dim, bias=False)
            self.snp_beta = nn.Linear(dim, dim, bias=False)
        else:
            self.snp_gamma = None
            self.snp_beta = None

    def _apply_film(self, x: torch.Tensor, snp_feat: torch.Tensor) -> torch.Tensor:
        gamma = self.snp_gamma(snp_feat).unsqueeze(1)
        beta = self.snp_beta(snp_feat).unsqueeze(1)
        return (1.0 + gamma) * x + beta

    def _decode_one(
        self,
        patches: torch.Tensor,
        mask: torch.Tensor,
        decoder: RawPixelDecoder,
        snp_feat: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        Replace masked positions with mask_token, then pass through the decoder.
        Returns: (B, N, patch_dim) — predictions for all positions (loss uses masked positions only)
        """
        B, N, D = patches.shape
        mask_exp = mask.unsqueeze(-1)
        mask_tok = self.mask_token.expand(B, N, D)

        x = torch.where(mask_exp, mask_tok, patches)
        x = x + self.dec_pos_embed[:, :N, :]

        if self.snp_conditioning and snp_feat is not None:
            x = self._apply_film(x, snp_feat)

        return decoder(x)

    @staticmethod
    def patchify(img: torch.Tensor, patch_size: int) -> torch.Tensor:
        """
        Split the image into non-overlapping patches, then flatten.

        Args:
            img: (B_eff, C, H, W) — per-slice 2D image
            patch_size: 2D patch size (square)

        Returns:
            (B_eff, N, patch_size*patch_size*C)
        """
        B, C, H, W = img.shape
        p = patch_size
        # drop the leftover pixels the encoder does not process
        H_trim = (H // p) * p
        W_trim = (W // p) * p
        img = img[:, :, :H_trim, :W_trim]

        gh, gw = H_trim // p, W_trim // p
        # (B, C, gh, p, gw, p) -> (B, gh, gw, p, p, C) -> (B, N, patch_dim)
        x = img.reshape(B, C, gh, p, gw, p)
        x = x.permute(0, 2, 4, 3, 5, 1).reshape(B, gh * gw, -1)
        return x

    def normalize_target(self, target: torch.Tensor) -> torch.Tensor:
        """
        Per-patch normalization (as in the MAE paper).

        target: (B, N, patch_dim)
        returns: (target - mean) / std, per patch
        """
        mean = target.mean(dim=-1, keepdim=True)
        var = target.var(dim=-1, keepdim=True)
        return (target - mean) / (var + 1e-6).sqrt()

    def forward(
        self,
        t1_input: torch.Tensor,
        pet_input: torch.Tensor,
        t1_mask: torch.Tensor,
        pet_mask: torch.Tensor,
        snp_feat: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        t1_pred = self._decode_one(t1_input, t1_mask, self.t1_decoder, snp_feat)
        pet_pred = self._decode_one(pet_input, pet_mask, self.pet_decoder, snp_feat)
        return t1_pred, pet_pred
