# adclip/models/cross_modal_mae.py
# -*- coding: utf-8 -*-
"""
Cross-Modal Patch MAE: shared encoder + split decoder.

LatentMAE 구조에서 decoder만 모달리티별로 분기:
  - Shared encoder: T1+PET+SNP 토큰을 concat 후 cross-modal self-attention
  - Split decoder: T1/PET 각각 독립 transformer decoder + prediction head
  - SNP: encoder에서 cross-modal attention 참여, decoder는 simple linear

Warmup attention masking:
  - warmup 동안 encoder에 block-diagonal attention mask 적용
    → 각 모달리티는 자기 자신의 토큰만 attend (intra-modal only)
  - warmup 이후 mask 제거 → 전체 cross-modal attention 활성화
    → missing T1을 PET+SNP 정보로 복원 가능 (cross-modal reconstruction)
"""

from typing import Optional
import torch
import torch.nn as nn


class CrossModalPatchMAE(nn.Module):
    """
    Shared encoder + split decoder MAE.

    Args:
        dim:            embedding dimension (768)
        enc_depth:      shared encoder depth
        dec_depth:      per-modality decoder depth
        heads:          encoder attention heads
        mlp_ratio:      encoder FFN expansion ratio
        num_modalities: modality 수 (기본 3: T1, PET, SNP)
        dec_heads:      decoder attention heads (미지정 시 heads 사용)
        dec_mlp_ratio:  decoder FFN expansion ratio (미지정 시 mlp_ratio 사용)
        shared_decoder: True이면 T1/PET 동일 decoder 사용 (ablation)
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

        # ── Shared encoder (LatentMAE와 동일) ──
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads,
            dim_feedforward=int(dim * mlp_ratio),
            batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=enc_depth)

        # Modality embedding + mask token
        self.num_modalities = num_modalities
        self.mod_embed = nn.Embedding(num_modalities, dim)
        self.mask_embed = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.mask_embed, std=0.02)

        # ── Split decoders (모달리티별) ──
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

        # Prediction heads
        self.t1_pred = nn.Linear(dim, dim)
        self.pet_pred = nn.Linear(dim, dim)
        self.snp_pred = nn.Linear(dim, dim)

    def forward(
        self,
        tokens: torch.Tensor,
        mask: torch.Tensor,
        mod_ids: Optional[torch.Tensor] = None,
        n_t1: Optional[int] = None,
        n_pet: Optional[int] = None,
        cross_modal: bool = True,
    ):
        """
        Args:
            tokens:       (B, T, D) — concat된 [T1; PET; SNP] 토큰
            mask:         (B, T, D) — True=masked (dim-wise, LatentMAE와 동일 형식)
            mod_ids:      (B, T) — 각 토큰의 모달리티 id (0=T1, 1=PET, 2=SNP)
            n_t1:         T1 토큰 수 (patch/slice 모드에서 split 기준)
            n_pet:        PET 토큰 수
            cross_modal:  False=warmup (intra-modal attention only),
                          True=full cross-modal attention

        Returns:
            pred: (B, T, D) — LatentMAE와 동일한 출력 형식
        """
        B, T, D = tokens.shape

        if mod_ids is None:
            if T != self.num_modalities:
                raise ValueError(
                    f"mod_ids required when T({T}) != num_modalities({self.num_modalities})"
                )
            mod_ids = torch.arange(T, device=tokens.device).unsqueeze(0).expand(B, T)

        # ── Shared encoder ──
        x = tokens + self.mod_embed(mod_ids)
        x = torch.where(mask, self.mask_embed.expand(B, T, D), x)

        if cross_modal:
            h = self.encoder(x)
        else:
            attn_mask = self._build_intra_modal_mask(mod_ids)
            h = self.encoder(x, mask=attn_mask)

        # ── Split decoder ──
        if n_t1 is not None and n_pet is not None:
            # patch / slice 모드: 토큰 수로 분할
            h_t1  = h[:, :n_t1, :]
            h_pet = h[:, n_t1:n_t1 + n_pet, :]
            h_snp = h[:, n_t1 + n_pet:, :]

            pred_t1  = self.t1_pred(self.t1_decoder(h_t1))
            pred_pet = self.pet_pred(self.pet_decoder(h_pet))
            pred_snp = self.snp_pred(h_snp)

            return torch.cat([pred_t1, pred_pet, pred_snp], dim=1)

        # cls 모드: (B, 3, D) — 토큰 1개씩
        pred_t1  = self.t1_pred(self.t1_decoder(h[:, :1, :]))
        pred_pet = self.pet_pred(self.pet_decoder(h[:, 1:2, :]))
        pred_snp = self.snp_pred(h[:, 2:, :])

        return torch.cat([pred_t1, pred_pet, pred_snp], dim=1)

    def _build_intra_modal_mask(self, mod_ids: torch.Tensor) -> torch.Tensor:
        """
        Block-diagonal attention mask: 동일 모달리티 내에서만 attend.

        Returns:
            (T, T) bool — True = attend 차단
        """
        ids = mod_ids[0]  # (T,) — batch 내 구조 동일
        return ids.unsqueeze(0) != ids.unsqueeze(1)  # (T, T)
