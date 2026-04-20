# adclip/models/pretrain_stage1.py
# -*- coding: utf-8 -*-
"""
Stage 1 SSL Pretrain: MIM (Masked Image Modeling) for 3D-ViT, MLM (Masked Language Modeling) for BERT.
- Image: patch 마스킹 후 복원 손실 (patch embedding 예측).
- Text: BERT 표준 MLM (Masked LM).
"""

from typing import Dict, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from .vit3d import ViT3D
from transformers import BertForMaskedLM


class MIM3D(nn.Module):
    """
    3D-ViT용 MIM (Masked Image Modeling).
    - 입력 볼륨을 패치로 나누고, mask_ratio 비율만큼 랜덤 마스킹.
    - 마스크된 위치에 [MASK] 토큰 삽입 후 ViT 통과 → decoder로 마스크 위치 patch embedding 예측.
    - Target: 원본 patch embedding (stop_gradient).
    """

    def __init__(
        self,
        vit: ViT3D,
        embed_dim: int = 768,
        mask_ratio: float = 0.75,
    ):
        super().__init__()
        self.vit = vit
        self.embed_dim = embed_dim
        self.default_mask_ratio = mask_ratio

        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.decoder = nn.Linear(embed_dim, embed_dim)

    def forward(
        self,
        x: torch.Tensor,
        mask_ratio: Optional[float] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (B, C, H, W, D) 3D volume
        mask_ratio: 마스킹 비율 (None이면 self.default_mask_ratio)
        mask: (B, N) bool, True=마스크. 제공 시 mask_ratio 무시.

        Returns:
            loss: MSE on masked patch embeddings (scalar)
            num_masked: 마스크된 패치 수 (로깅용)
        """
        B = x.size(0)
        ratio = mask_ratio if mask_ratio is not None else self.default_mask_ratio

        # (B, N, D)
        patch_embeds = self.vit.patch_embed(x)

        N = patch_embeds.size(1)
        device = x.device

        if mask is None:
            mask = torch.rand(B, N, device=device) < ratio  # (B, N)

        # target: 원본 patch embedding (detach)
        target = patch_embeds.detach()  # (B, N, D)

        # 마스크된 위치에 [MASK] 토큰으로 대체
        mask_token = self.mask_token.expand(B, N, -1)  # (B, N, D)
        masked_embeds = torch.where(
            mask.unsqueeze(-1).expand_as(patch_embeds),
            mask_token,
            patch_embeds,
        )

        # ViT encoder (CLS + pos + blocks + norm)
        out = self.vit.forward_patch_embeds(masked_embeds)  # (B, 1+N, D)
        patch_out = out[:, 1:, :]  # (B, N, D)

        # 마스크 위치만 예측
        pred = self.decoder(patch_out[mask])  # (num_masked, D)
        target_masked = target[mask]  # (num_masked, D)

        num_masked = pred.size(0)
        if num_masked == 0:
            return pred.new_tensor(0.0), num_masked

        loss = F.mse_loss(pred, target_masked)
        return loss, num_masked


class MLMWrapper(nn.Module):
    """
    BERT base MLM. BertForMaskedLM 래퍼.
    - forward 시 input_ids, attention_mask, labels 받음.
    - labels는 마스크된 위치에만 정답 token id, 나머지 -100 (ignore).
    """

    def __init__(self, bert_name: str = "bert-base-uncased"):
        super().__init__()
        self.model = BertForMaskedLM.from_pretrained(bert_name)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if labels is None:
            labels = input_ids.clone()
            labels[labels == 0] = -100  # pad 제외
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        return out.loss


class Stage1PretrainModel(nn.Module):
    """
    Stage 1 SSL Pretrain 통합 모델.
    - Image: MIM (3D-ViT T1, optional PET)
    - Text: MLM (BERT)
    - 배치별로 존재하는 모달리티만 loss에 포함 (missing 플래그 존중).
    """

    def __init__(
        self,
        mim_t1: MIM3D,
        mim_pet: Optional[MIM3D] = None,
        mlm: Optional[MLMWrapper] = None,
        w_mim: float = 1.0,
        w_mlm: float = 1.0,
    ):
        super().__init__()
        self.mim_t1 = mim_t1
        self.mim_pet = mim_pet
        self.mlm = mlm
        self.w_mim = w_mim
        self.w_mlm = w_mlm

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        mask_ratio: Optional[float] = None,
        mlm_labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        batch: t1, pet(optional), missing_t1, missing_pet, missing_snp,
               snp_input_ids, snp_attention_mask
        mlm_labels: (B, L) 마스크된 위치만 정답 id, 나머지 -100. None이면 trainer에서 생성한 값 사용 시 별도 호출.
        """
        B = batch["t1"].size(0)
        device = batch["t1"].device
        total_loss = batch["t1"].new_tensor(0.0)
        losses_out = {}

        # -------- MIM T1 --------
        valid_t1 = ~batch["missing_t1"]
        if valid_t1.any():
            t1_valid = batch["t1"][valid_t1]
            loss_t1, n_t1 = self.mim_t1(t1_valid, mask_ratio=mask_ratio)
            if n_t1 > 0:
                total_loss = total_loss + self.w_mim * loss_t1
            losses_out["loss_mim_t1"] = loss_t1

        # -------- MIM PET --------
        if self.mim_pet is not None and "pet" in batch:
            valid_pet = ~batch["missing_pet"]
            if valid_pet.any():
                pet_valid = batch["pet"][valid_pet]
                loss_pet, n_pet = self.mim_pet(pet_valid, mask_ratio=mask_ratio)
                if n_pet > 0:
                    total_loss = total_loss + self.w_mim * loss_pet
                losses_out["loss_mim_pet"] = loss_pet

        # -------- MLM --------
        if self.mlm is not None:
            valid_snp = ~batch["missing_snp"]
            if valid_snp.any() and mlm_labels is not None:
                # valid한 샘플만 MLM (다른 샘플은 loss 0으로 스킵하려면 마스크를 전부 -100으로 두거나 배치 분리)
                loss_mlm = self.mlm(
                    batch["snp_input_ids"],
                    batch["snp_attention_mask"],
                    labels=mlm_labels,
                )
                total_loss = total_loss + self.w_mlm * loss_mlm
                losses_out["loss_mlm"] = loss_mlm

        losses_out["loss"] = total_loss
        return losses_out
