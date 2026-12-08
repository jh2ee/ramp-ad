# adclip/models/patch_feature_mae.py
# -*- coding: utf-8 -*-
"""
Patch-level intermediate feature reconstruction MAE.

설계 원칙:
  - T1/PET 각각 독립 ModalityDecoder (modality-specific)
  - SNP: reconstruction 대상 아님. FiLM conditioning으로만 사용.
  - 복원 target: encoder 중간 layer(target_layer)의 patch features
    → final-layer CLS보다 공간 지역성이 풍부한 표현
  - loss: masked patch 위치에서만 MSE 계산 (visible 위치 제외)

SNP FiLM conditioning (snp_conditioning=True):
  z_snp → (gamma, beta) → x' = (1 + gamma) * x + beta
  disease prior로 T1/PET 복원을 조건화.

Extensibility (향후):
  - cross-modal conditional reconstruction
  - ROI-weighted loss (hippocampus, temporal 등)
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn


class ModalityDecoder(nn.Module):
    """
    경량 Transformer decoder — T1 또는 PET 단독 사용.

    depth=2로 의도적으로 얕게 설계.
    깊은 decoder는 encoder가 좋은 표현을 학습하지 않아도
    복원이 가능하게 하므로 비효율적 (encoder regularization 효과 감소).

    norm_first=True (Pre-LN): 깊이가 얕을 때 더 안정적인 학습.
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
        """x: (B, N, D) → (B, N, D)"""
        return self.pred(self.blocks(x))


class PatchFeatureMAE(nn.Module):
    """
    Modality-specific decoder MAE for patch feature reconstruction.

    Args:
        dim:               encoder hidden dim (default 768)
        decoder_depth:     decoder transformer depth (default 2, 의도적으로 얕게)
        decoder_heads:     decoder attention heads
        decoder_mlp_ratio: decoder FFN 비율
        snp_conditioning:  SNP CLS → FiLM conditioning on/off
        shared_decoder:    T1/PET 동일 decoder 사용 (ablation용)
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

        # Learnable mask token (모달리티 공유)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        # Decoder 위치 임베딩
        # mask_token에는 위치 정보가 없으므로 decoder input에 반드시 추가
        self._max_patches = 2048  # 3D ViT 최대 patch 수 (729) + 여유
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
        snp_feat: (B, D) → gamma/beta: (B, 1, D) for broadcasting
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
        Masked 위치를 mask_token으로 치환 후 decoder 통과.
        반환: (B, N, D) — 전체 위치에 대한 예측 (loss는 masked 위치만)
        """
        B, N, D = patches.shape
        mask_exp = mask.unsqueeze(-1)               # (B, N, 1)
        mask_tok = self.mask_token.expand(B, N, D)  # (B, N, D)

        # Masked 위치 치환
        x = torch.where(mask_exp, mask_tok, patches)

        # Decoder 위치 임베딩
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
