# adclip/models/latent_mae.py
# -*- coding: utf-8 -*-

from typing import Optional
import torch
import torch.nn as nn

class LatentMAE(nn.Module):
    """
    latent vector(토큰) 자체를 복원하는 MAE
      - 입력: tokens (B,M,D)  (CLS 3개 또는 patch/sequence 토큰 concat 등)
      - 마스크: mask (B,M,D)  True=가림(복원 대상)
      - real missing은 trainer에서 mask는 True로 주더라도 loss에서 제외 가능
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

        # enc_depth / dec_depth 미지정 시 depth로 fallback (하위 호환)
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

        # 모달리티 임베딩 (0:t1, 1:pet, 2:snp)
        self.num_modalities = num_modalities
        self.mod_embed = nn.Embedding(num_modalities, dim)

        # dim-wise 마스크 치환용 learnable 벡터
        self.mask_embed = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.mask_embed, std=0.02)

        # 최종 예측(복원) 헤드
        self.pred = nn.Linear(dim, dim)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor, mod_ids: Optional[torch.Tensor] = None):
        """
        tokens: (B,M,D)
        mask:   (B,M,D) True면 해당 dim을 mask_embed로 치환
        mod_ids: (B,M) 각 토큰의 모달리티 id (0..num_modalities-1)
                - None이면 (M == num_modalities)라고 가정하고 0..M-1을 사용
        """
        B, M, D = tokens.shape
        if mod_ids is None:
            if M != self.num_modalities:
                raise ValueError(f"mod_ids is required when M({M}) != num_modalities({self.num_modalities})")
            mod_ids = torch.arange(M, device=tokens.device).unsqueeze(0).expand(B, M)

        x = tokens + self.mod_embed(mod_ids)

        # dim-wise masking: masked dim만 mask_embed 값으로 치환
        x = torch.where(mask, self.mask_embed.expand(B, M, D), x)

        h = self.encoder(x)
        h = self.decoder(h)

        pred = self.pred(h)
        return pred
