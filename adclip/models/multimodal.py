# adclip/models/multimodal.py
# -*- coding: utf-8 -*-

from typing import List, Dict, Optional
import torch
import torch.nn as nn

from .encoders import ImageEncoderDistanceLoss3D, ImageEncoderBioMedCLIP2D, TextEncoderDNABERTLSTM
from .latent_mae import LatentMAE
from .heads import ProjectionHead, ClassifierHead, VarLenTransformerClassifier, MAEOutputClassifier

class MultiModalStage2Model(nn.Module):
    """
    Stage2 모델(업데이트)
      - recon_branch="cls": 각 모달 12층 CLS 3개를 (B,3,D)로 모아 latent MAE 복원
      - recon_branch="patch": 각 모달의 patch/sequence 토큰을 concat해 (B,T,D)로 latent MAE 복원
    """
    def __init__(
        self,
        t1_encoder: ImageEncoderDistanceLoss3D,
        pet_encoder: ImageEncoderBioMedCLIP2D,
        snp_encoder: TextEncoderDNABERTLSTM,
        hook_layers: List[int],
        proj_dim: int,
        temperature: float,
        latent_mae: Optional[LatentMAE] = None,
        embed_dim: int = 768,
        snp_contrastive: bool = False,
    ):
        super().__init__()
        self.t1_encoder = t1_encoder
        self.pet_encoder = pet_encoder
        self.snp_encoder = snp_encoder

        self.hook_layers = list(hook_layers)
        self.temperature = temperature
        self.snp_contrastive = snp_contrastive

        contrastive_mods = ["t1", "pet"]
        if snp_contrastive:
            contrastive_mods.append("snp")
        self.proj = nn.ModuleDict({
            mod: ProjectionHead(in_dim=embed_dim, out_dim=proj_dim)
            for mod in contrastive_mods
        })

        self.latent_mae = latent_mae

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        input_mask: Optional[torch.Tensor] = None,
        recon_branch: str = "cls",
        patch_mask: Optional[torch.Tensor] = None,
    ):
        """
        input_mask: (B,3,D) recon_branch="cls"에서 사용. True 위치는 latent_mae 입력에서 mask 처리
        patch_mask: (B,T,D) recon_branch="patch"에서 사용. True 위치는 latent_mae 입력에서 mask 처리
        """
        t1_out = self.t1_encoder(batch["t1"], return_layers=self.hook_layers)
        pet_out = self.pet_encoder(batch["pet"], return_layers=self.hook_layers)
        snp_out = self.snp_encoder(batch["snp_input_ids"], batch["snp_attention_mask"], return_layers=self.hook_layers)

        feats = {}
        for i, L in enumerate(self.hook_layers):
            feats[f"t1_L{L}"] = self.proj["t1"](t1_out.cls_feats[i])
            feats[f"pet_L{L}"] = self.proj["pet"](pet_out.cls_feats[i])
            if self.snp_contrastive:
                feats[f"snp_L{L}"] = self.proj["snp"](snp_out.cls_feats[i])

        # 가장 마지막 hook layer의 CLS를 latent token으로 사용
        idx_last = len(self.hook_layers) - 1
        t1_cls12 = t1_out.cls_feats[idx_last]
        pet_cls12 = pet_out.cls_feats[idx_last]
        snp_cls12 = snp_out.cls_feats[idx_last]
        cls_tokens = torch.stack([t1_cls12, pet_cls12, snp_cls12], dim=1)  # (B,3,D)

        # --no-recon 모드: latent MAE 없이 contrastive features만 반환
        if self.latent_mae is None:
            return feats, cls_tokens, None

        if recon_branch == "patch":
            if patch_mask is None:
                raise ValueError("patch_mask must be provided when recon_branch='patch'")

            # ViT: (B, 1+N, D) -> CLS 제외 patch 토큰 (B, N, D)
            t1_patch = t1_out.last_hidden[:, 1:, :]
            pet_patch = pet_out.last_hidden[:, 1:, :]

            # SNP: (B, G, D) -> per-gene 임베딩 (CLS 없음, 전체 사용)
            snp_seq = snp_out.last_hidden

            tokens = torch.cat([t1_patch, pet_patch, snp_seq], dim=1)  # (B, T, D)

            # 모달리티 id: 0=t1, 1=pet, 2=snp (각 토큰별)
            B = tokens.size(0)
            n_t1 = t1_patch.size(1)
            n_pet = pet_patch.size(1)
            n_snp = snp_seq.size(1)
            device = tokens.device
            mod_ids = torch.cat(
                [
                    torch.zeros((B, n_t1), dtype=torch.long, device=device),
                    torch.ones((B, n_pet), dtype=torch.long, device=device),
                    torch.full((B, n_snp), 2, dtype=torch.long, device=device),
                ],
                dim=1,
            )  # (B, T)

            mae_pred = self.latent_mae(tokens=tokens, mask=patch_mask, mod_ids=mod_ids)  # (B, T, D)
            return feats, tokens, mae_pred

        mae_pred = self.latent_mae(tokens=cls_tokens, mask=input_mask)  # (B,3,D)
        return feats, cls_tokens, mae_pred


class MultiModalStage3Classifier(nn.Module):
    """
    Stage2 모델 위에 올리는 분류기. 진단(이진 분류) 파인튜닝용.

    - mode "transformer": 각 인코더 12층 CLS 토큰을 입력으로, 가변 길이(누락 모달 제외) Transformer
                         → 일부 모달리티 누락 시에도 존재하는 모달만으로 예측
    - mode "mae": Latent MAE 복원 출력(mae_pred)을 flatten 후 linear로 분류
    - mode "concat": 인코더 12층 CLS 토큰(tokens)을 concat 후 linear (기존 호환)
    """

    def __init__(
        self,
        stage2_model: MultiModalStage2Model,
        mode: str = "mae",
        num_classes: int = 1,
        embed_dim: int = 768,
        num_modalities: int = 3,
        transformer_depth: int = 2,
        transformer_heads: int = 4,
    ):
        super().__init__()
        self.stage2 = stage2_model
        self.mode = mode
        self.num_modalities = num_modalities
        self.embed_dim = embed_dim

        if mode == "transformer":
            self.head = VarLenTransformerClassifier(
                embed_dim=embed_dim,
                num_modalities=num_modalities,
                num_classes=num_classes,
                depth=transformer_depth,
                num_heads=transformer_heads,
            )
        elif mode == "mae":
            self.head = MAEOutputClassifier(
                embed_dim=embed_dim,
                num_modalities=num_modalities,
                num_classes=num_classes,
            )
        else:
            # concat
            feat_dim = num_modalities * embed_dim
            self.head = ClassifierHead(in_dim=feat_dim, out_dim=num_classes)

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        mask_tokens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        mask_tokens: (B, 3, D) True=해당 위치 마스크(실제 missing 반영).
                     None이면 batch의 missing 플래그로 생성.
        반환: logits (B, num_classes)
        """
        B = batch["t1"].size(0)
        D = self.embed_dim
        device = batch["t1"].device

        if mask_tokens is None:
            real_missing = torch.stack(
                [batch["missing_t1"], batch["missing_pet"], batch["missing_snp"]],
                dim=1,
            )
            mask_tokens = real_missing.unsqueeze(-1).expand(B, self.num_modalities, D).to(device)

        _, tokens, mae_pred = self.stage2(batch, input_mask=mask_tokens)

        if self.mode == "transformer":
            valid_mask = ~torch.stack(
                [batch["missing_t1"], batch["missing_pet"], batch["missing_snp"]],
                dim=1,
            )
            logits = self.head(tokens, valid_mask)
        elif self.mode == "mae":
            logits = self.head(mae_pred)
        else:
            feat = tokens.flatten(1)
            logits = self.head(feat)
        return logits
