# adclip/models/cross_modal_mae.py
# -*- coding: utf-8 -*-
"""
Cross-Modal Patch MAE: shared encoder + split decoder.

LatentMAE 구조에서 decoder만 모달리티별로 분기:
  - Shared encoder: T1+PET(+SNP) 토큰을 concat 후 self-attention
  - Split decoder: T1/PET 각각 독립 transformer decoder + prediction head
  - SNP: reconstruction 대상 아님 (disease prior로만 사용)

Warmup (cross_modal=False):
  - encoder에 T1+PET 토큰만 입력 (SNP 미참여)
  - block-diagonal attention mask → T1은 T1만, PET는 PET만 attend
  - 각 decoder가 자체 intra-modal reconstruction 능력 확보

Post-warmup (cross_modal=True):
  - encoder에 T1+PET+SNP 토큰 모두 입력
  - full attention → T1/PET가 SNP에 attend → disease prior 활용
  - SNP는 복원 대상 아님 (pred에서 제외, loss 미포함)
"""

from typing import Optional
import torch
import torch.nn as nn


class CrossModalPatchMAE(nn.Module):
    """
    Shared encoder + split decoder MAE.

    SNP는 disease prior로만 사용:
      - warmup: encoder 시퀀스에서 제외
      - post-warmup: encoder 시퀀스에 추가되나 복원 대상 아님
      - T1/PET만 split decoder로 복원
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
    ):
        super().__init__()

        enc_depth = enc_depth if enc_depth is not None else depth
        dec_depth = dec_depth if dec_depth is not None else depth
        dec_heads = dec_heads or heads
        dec_mlp_ratio = dec_mlp_ratio or mlp_ratio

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

        # ── Split decoders (T1/PET만, SNP 복원 없음) ──
        def _make_decoder():
            layer = nn.TransformerEncoderLayer(
                d_model=dim, nhead=dec_heads,
                dim_feedforward=int(dim * dec_mlp_ratio),
                batch_first=True, activation="gelu",
            )
            return nn.TransformerEncoder(layer, num_layers=dec_depth)

        if shared_decoder:
            _shared = _make_decoder()
            self.t1_decoder = _shared
            self.pet_decoder = _shared
        else:
            self.t1_decoder = _make_decoder()
            self.pet_decoder = _make_decoder()

        self.t1_pred = nn.Linear(dim, dim)
        self.pet_pred = nn.Linear(dim, dim)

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
            snp_tokens:  (B, N_snp, D) — SNP tokens (prior, 복원 대상 아님)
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

        # ── Encoder input 구성 ──
        t1_x = t1_tokens + self.mod_embed(t1_mod_ids)
        t1_x = torch.where(t1_mask, self.mask_embed.expand_as(t1_x), t1_x)

        pet_x = pet_tokens + self.mod_embed(pet_mod_ids)
        pet_x = torch.where(pet_mask, self.mask_embed.expand_as(pet_x), pet_x)

        if cross_modal and snp_tokens is not None:
            # Post-warmup: T1 + PET + SNP (SNP는 prior, masking 없음)
            snp_x = snp_tokens + self.mod_embed(snp_mod_ids)
            enc_input = torch.cat([t1_x, pet_x, snp_x], dim=1)
            h = self.encoder(enc_input)
            # T1/PET portion만 추출 (SNP는 버림)
            h_t1 = h[:, :n_t1, :]
            h_pet = h[:, n_t1:n_t1 + n_pet, :]
        else:
            # Warmup: T1 + PET only (SNP 미참여)
            enc_input = torch.cat([t1_x, pet_x], dim=1)
            # block-diagonal: T1은 T1만, PET는 PET만 attend
            all_ids = torch.cat([t1_mod_ids, pet_mod_ids], dim=1)
            attn_mask = self._build_intra_modal_mask(all_ids)
            h = self.encoder(enc_input, mask=attn_mask)
            h_t1 = h[:, :n_t1, :]
            h_pet = h[:, n_t1:, :]

        # ── Split decoder (T1/PET만 복원) ──
        t1_pred = self.t1_pred(self.t1_decoder(h_t1))
        pet_pred = self.pet_pred(self.pet_decoder(h_pet))

        return t1_pred, pet_pred

    def _build_intra_modal_mask(self, mod_ids: torch.Tensor) -> torch.Tensor:
        """Block-diagonal attention mask. True = attend 차단."""
        ids = mod_ids[0]
        return ids.unsqueeze(0) != ids.unsqueeze(1)
