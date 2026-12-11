# ramp/models/cross_modal_mae.py
# -*- coding: utf-8 -*-
"""
Cross-Modal Patch MAE: shared encoder + split decoder.

Based on LatentMAE, but only the decoder branches per modality:
  - Shared encoder: concat T1+PET(+SNP) tokens, then self-attention
  - Split decoder: independent transformer decoder + prediction head for each of T1/PET
  - SNP: not a reconstruction target (used only as a disease prior)

Warmup (cross_modal=False):
  - only T1+PET tokens are fed to the encoder (SNP excluded)
  - block-diagonal attention mask -> T1 attends only to T1, PET only to PET
  - each decoder develops its own intra-modal reconstruction ability

Post-warmup (cross_modal=True):
  - all T1+PET+SNP tokens are fed to the encoder
  - full attention -> T1/PET attend to SNP -> leverages the disease prior
  - SNP is not a reconstruction target (excluded from pred, not in loss)
"""

import math
from typing import Optional
import torch
import torch.nn as nn


def _sincos_pos_embed_1d(length: int, dim: int) -> torch.Tensor:
    """Standard 1D sinusoidal positional embedding, shape (length, dim)."""
    if dim % 2 != 0:
        raise ValueError(f"dim must be even for sin/cos pos_embed, got {dim}")
    position = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim)
    )
    pe = torch.zeros(length, dim)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


class CrossModalPatchMAE(nn.Module):
    """
    Shared encoder + split decoder MAE.

    SNP is used only as a disease prior:
      - warmup: excluded from the encoder sequence
      - post-warmup: added to the encoder sequence but not a reconstruction target
      - only T1/PET are reconstructed via the split decoder
    """

    def __init__(
        self,
        dim: int = 768,
        depth: int = 4,
        enc_depth: Optional[int] = None,
        dec_depth: Optional[int] = None,
        heads: int = 8,
        mlp_ratio: float = 4.0,
        num_modalities: int = 3,
        dec_heads: Optional[int] = None,
        dec_mlp_ratio: Optional[float] = None,
        shared_decoder: bool = False,
        use_dec_pos_embed: bool = False,
        dec_pos_embed_max_len: int = 2048,
        decoder_context: str = "own",
        decoder_arch: str = "split",
        dec_mod_embed: bool = False,
    ):
        super().__init__()

        enc_depth = enc_depth if enc_depth is not None else depth
        dec_depth = dec_depth if dec_depth is not None else depth
        dec_heads = dec_heads or heads
        dec_mlp_ratio = dec_mlp_ratio or mlp_ratio

        # ── Decoder design flags (ablation A/B/C) ──
        #   decoder_context: "own"  = each decoder sees only its own modality subsequence (A)
        #                    "full" = decoder sees the entire encoded sequence (B/C)
        #   decoder_arch:    "split" = separate decoders for T1/PET (A/B)
        #                    "joint" = single decoder + per-modality head (C)
        #   dec_mod_embed:   re-inject modality embedding into decoder input (recommended for B/C)
        assert decoder_context in ("own", "full")
        assert decoder_arch in ("split", "joint")
        self.decoder_context = decoder_context
        self.decoder_arch = decoder_arch
        self.dec_mod_embed = dec_mod_embed

        # ── Shared encoder ──
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads,
            dim_feedforward=int(dim * mlp_ratio),
            batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=enc_depth)

        # Modality embedding (0=T1, 1=PET, 2=SNP)
        self.num_modalities = num_modalities
        self.mod_embed = nn.Embedding(num_modalities, dim)
        self.mask_embed = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.mask_embed, std=0.02)

        # ── Split decoders (T1/PET only, no SNP reconstruction) ──
        def _make_decoder():
            layer = nn.TransformerEncoderLayer(
                d_model=dim, nhead=dec_heads,
                dim_feedforward=int(dim * dec_mlp_ratio),
                batch_first=True, activation="gelu",
            )
            return nn.TransformerEncoder(layer, num_layers=dec_depth)

        if decoder_arch == "joint":
            # C: a single joint decoder processes the whole sequence (M3AE/CAV-MAE style)
            self.joint_decoder = _make_decoder()
            self.t1_decoder = None
            self.pet_decoder = None
        elif shared_decoder:
            _shared = _make_decoder()
            self.t1_decoder = _shared
            self.pet_decoder = _shared
        else:
            self.t1_decoder = _make_decoder()
            self.pet_decoder = _make_decoder()

        # per-modality prediction heads (shared by joint/split)
        self.t1_pred = nn.Linear(dim, dim)
        self.pet_pred = nn.Linear(dim, dim)

        # ── Decoder positional embedding (sin/cos, per-modality) ──
        # Re-inject positional signal into the decoder input, as in the original MAE (He et al. 2022).
        # Registered as a buffer, so it is not a learnable parameter and does not affect loading existing checkpoints.
        self.use_dec_pos_embed = use_dec_pos_embed
        if use_dec_pos_embed:
            pe = _sincos_pos_embed_1d(dec_pos_embed_max_len, dim)
            self.register_buffer("dec_pos_embed", pe, persistent=False)

    def forward(
        self,
        t1_tokens: torch.Tensor,
        pet_tokens: torch.Tensor,
        t1_mask: torch.Tensor,
        pet_mask: torch.Tensor,
        t1_mod_ids: torch.Tensor,
        pet_mod_ids: torch.Tensor,
        snp_tokens: Optional[torch.Tensor] = None,
        snp_mod_ids: Optional[torch.Tensor] = None,
        cross_modal: bool = True,
    ):
        """
        Args:
            t1_tokens:   (B, N_t1, D) — T1 patch tokens
            pet_tokens:  (B, N_pet, D) — PET patch tokens
            t1_mask:     (B, N_t1, D) — T1 dim-wise mask
            pet_mask:    (B, N_pet, D) — PET dim-wise mask
            t1_mod_ids:  (B, N_t1) — T1 modality ids (all 0)
            pet_mod_ids: (B, N_pet) — PET modality ids (all 1)
            snp_tokens:  (B, N_snp, D) — SNP tokens (prior, not a reconstruction target)
            snp_mod_ids: (B, N_snp) — SNP modality ids (all 2)
            cross_modal: False=warmup (T1+PET only, intra-modal),
                         True=T1+PET+SNP, full attention

        Returns:
            t1_pred:  (B, N_t1, D) — T1 reconstruction
            pet_pred: (B, N_pet, D) — PET reconstruction
        """
        B = t1_tokens.size(0)
        D = t1_tokens.size(2)
        n_t1 = t1_tokens.size(1)
        n_pet = pet_tokens.size(1)

        # ── Build encoder input ──
        t1_x = t1_tokens + self.mod_embed(t1_mod_ids)
        t1_x = torch.where(t1_mask, self.mask_embed.expand_as(t1_x), t1_x)

        pet_x = pet_tokens + self.mod_embed(pet_mod_ids)
        pet_x = torch.where(pet_mask, self.mask_embed.expand_as(pet_x), pet_x)

        use_snp = cross_modal and (snp_tokens is not None)
        if use_snp:
            # Post-warmup: T1 + PET + SNP (SNP is a prior, no masking)
            snp_x = snp_tokens + self.mod_embed(snp_mod_ids)
            enc_input = torch.cat([t1_x, pet_x, snp_x], dim=1)
            h = self.encoder(enc_input)
            n_snp = snp_tokens.size(1)
        else:
            # Warmup: T1 + PET only (SNP excluded)
            enc_input = torch.cat([t1_x, pet_x], dim=1)
            # block-diagonal: T1 attends only to T1, PET only to PET
            all_ids = torch.cat([t1_mod_ids, pet_mod_ids], dim=1)
            attn_mask = self._build_intra_modal_mask(all_ids)
            h = self.encoder(enc_input, mask=attn_mask)
            n_snp = 0

        # ── decoder_context == "own" (Variant A): per-modality subsequence ──
        if self.decoder_context == "own":
            h_t1 = h[:, :n_t1, :]
            h_pet = h[:, n_t1:n_t1 + n_pet, :]
            # re-inject sin/cos positional embedding before decoder input (optional)
            if self.use_dec_pos_embed:
                h_t1 = h_t1 + self.dec_pos_embed[:n_t1].unsqueeze(0)
                h_pet = h_pet + self.dec_pos_embed[:n_pet].unsqueeze(0)
            t1_pred = self.t1_pred(self.t1_decoder(h_t1))
            pet_pred = self.pet_pred(self.pet_decoder(h_pet))
            return t1_pred, pet_pred

        # ── decoder_context == "full" (Variant B/C): decoder processes the whole sequence ──
        # Use the entire h = [t1, pet, (snp)] as decoder input.
        dec_in = h
        # re-inject modality embedding (separate from the one added in the encoder; MultiMAE/CAV-MAE convention)
        if self.dec_mod_embed:
            if use_snp:
                all_mod_ids = torch.cat([t1_mod_ids, pet_mod_ids, snp_mod_ids], dim=1)
            else:
                all_mod_ids = torch.cat([t1_mod_ids, pet_mod_ids], dim=1)
            dec_in = dec_in + self.mod_embed(all_mod_ids)
        # re-inject positional embedding (per per-modality segment)
        if self.use_dec_pos_embed:
            pos = torch.zeros_like(dec_in)
            pos[:, :n_t1, :] = self.dec_pos_embed[:n_t1].unsqueeze(0)
            pos[:, n_t1:n_t1 + n_pet, :] = self.dec_pos_embed[:n_pet].unsqueeze(0)
            if use_snp:
                pos[:, n_t1 + n_pet:, :] = self.dec_pos_embed[:n_snp].unsqueeze(0)
            dec_in = dec_in + pos

        if self.decoder_arch == "joint":
            # C: single decoder -> slice into per-modality heads
            dec_out = self.joint_decoder(dec_in)
            t1_pred = self.t1_pred(dec_out[:, :n_t1, :])
            pet_pred = self.pet_pred(dec_out[:, n_t1:n_t1 + n_pet, :])
        else:
            # B: split decoder; each self-attends over full context, then slices its own modality
            t1_out = self.t1_decoder(dec_in)
            pet_out = self.pet_decoder(dec_in)
            t1_pred = self.t1_pred(t1_out[:, :n_t1, :])
            pet_pred = self.pet_pred(pet_out[:, n_t1:n_t1 + n_pet, :])

        return t1_pred, pet_pred

    def _build_intra_modal_mask(self, mod_ids: torch.Tensor) -> torch.Tensor:
        """Block-diagonal attention mask. True = block attention."""
        ids = mod_ids[0]
        return ids.unsqueeze(0) != ids.unsqueeze(1)
