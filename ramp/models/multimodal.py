# ramp/models/multimodal.py
# -*- coding: utf-8 -*-

from typing import List, Dict, Optional
import torch
import torch.nn as nn

from .encoders import ImageEncoderDistanceLoss3D, ImageEncoderBioMedCLIP2D, TextEncoderDNABERTLSTM
from .latent_mae import LatentMAE
from .patch_feature_mae import PatchFeatureMAE
from .raw_pixel_mae import RawPixelMAE
from .cross_modal_mae import CrossModalPatchMAE
from .heads import ProjectionHead, ClassifierHead, VarLenTransformerClassifier, MAEOutputClassifier

class MultiModalStage2Model(nn.Module):
    """
    Stage2 model (updated)
      - recon_branch="cls":  gather each modality's last hook-layer CLS (3 of them) into (B,3,D) for latent MAE reconstruction
      - recon_branch="patch": concat each modality's patch/sequence tokens into (B,T,D) for latent MAE reconstruction
      - patch_feature_mae:  reconstruct intermediate-layer patch features with per-modality independent decoders
                            active only when t1_token_mask / pet_token_mask are provided
      - raw_pixel_mae:      reconstruct raw pixel patches with per-modality independent decoders
                            active when recon_branch="raw" + t1_token_mask/pet_token_mask are provided
    """
    def __init__(
        self,
        t1_encoder: ImageEncoderDistanceLoss3D,
        pet_encoder: ImageEncoderBioMedCLIP2D,
        snp_encoder=None,
        hook_layers: List[int] = [6, 9, 12],
        proj_dim: int = 256,
        temperature: float = 0.07,
        latent_mae: Optional[LatentMAE] = None,
        patch_feature_mae: Optional[PatchFeatureMAE] = None,
        raw_pixel_mae: Optional[RawPixelMAE] = None,
        cross_modal_mae: Optional[CrossModalPatchMAE] = None,
        target_layer: int = 6,
        embed_dim: int = 768,
        snp_contrastive: bool = False,
        detach_recon_target: bool = False,
    ):
        super().__init__()
        self.t1_encoder = t1_encoder
        self.pet_encoder = pet_encoder
        self.snp_encoder = snp_encoder  # None when --no-snp
        self.use_snp = snp_encoder is not None

        self.hook_layers = list(hook_layers)
        self.temperature = temperature
        self.snp_contrastive = snp_contrastive and self.use_snp
        self.num_modalities = 3 if self.use_snp else 2

        contrastive_mods = ["t1", "pet"]
        if self.snp_contrastive:
            contrastive_mods.append("snp")
        self.proj = nn.ModuleDict({
            mod: ProjectionHead(in_dim=embed_dim, out_dim=proj_dim)
            for mod in contrastive_mods
        })

        self.latent_mae = latent_mae
        self.patch_feature_mae = patch_feature_mae
        self.raw_pixel_mae = raw_pixel_mae
        self.cross_modal_mae = cross_modal_mae
        self.target_layer = target_layer
        self.detach_recon_target = detach_recon_target

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        input_mask: Optional[torch.Tensor] = None,
        recon_branch: str = "cls",
        patch_mask: Optional[torch.Tensor] = None,
        t1_token_mask: Optional[torch.Tensor] = None,   # (B, N_t1) bool, for PatchFeatureMAE
        pet_token_mask: Optional[torch.Tensor] = None,  # (B, N_pet) bool, for PatchFeatureMAE
        cross_modal: bool = True,                        # CrossModalPatchMAE: warmup=False
    ):
        """
        input_mask:     (B,3,D)  used with recon_branch="cls"
        patch_mask:     (B,T,D)  used with recon_branch="patch"/"slice"
        t1_token_mask:  (B,N_t1) PatchFeatureMAE — active only when both masks are provided
        pet_token_mask: (B,N_pet) PatchFeatureMAE

        Returns:
          - (feats, cls_tokens, None)          — no-recon mode
          - (feats, cls_tokens, mae_pred)      — latent MAE mode (legacy)
          - (feats, cls_tokens, mae_output_dict) — patch_feature_mae / raw_pixel_mae mode
        """
        return_slices = (recon_branch in ("slice", "raw"))

        # if patch_feature_mae exists, also extract target_layer patch tokens
        # raw_pixel_mae needs no intermediate feature → return_patch_at=None
        return_patch_at = (
            self.target_layer
            if (self.patch_feature_mae is not None
                and recon_branch != "raw"
                and t1_token_mask is not None
                and pet_token_mask is not None)
            else None
        )

        t1_out = self.t1_encoder(batch["t1"], return_layers=self.hook_layers,
                                  return_patch_at=return_patch_at,
                                  return_slices=return_slices)
        pet_out = self.pet_encoder(batch["pet"], return_layers=self.hook_layers,
                                    return_patch_at=return_patch_at,
                                    return_slices=return_slices)
        snp_out = (
            self.snp_encoder(batch["snp_input_ids"], batch["snp_attention_mask"],
                             return_layers=self.hook_layers)
            if self.use_snp else None
        )

        feats = {}
        for i, L in enumerate(self.hook_layers):
            feats[f"t1_L{L}"] = self.proj["t1"](t1_out.cls_feats[i])
            feats[f"pet_L{L}"] = self.proj["pet"](pet_out.cls_feats[i])
            if self.snp_contrastive:
                feats[f"snp_L{L}"] = self.proj["snp"](snp_out.cls_feats[i])

        # use the CLS of the very last hook layer as the latent token
        idx_last = len(self.hook_layers) - 1
        t1_cls12 = t1_out.cls_feats[idx_last]
        pet_cls12 = pet_out.cls_feats[idx_last]
        cls_list = [t1_cls12, pet_cls12]
        if self.use_snp:
            cls_list.append(snp_out.cls_feats[idx_last])
        cls_tokens = torch.stack(cls_list, dim=1)  # (B, 2or3, D)

        # ── RawPixelMAE branch (recon_branch="raw") ─────────────────────
        # always per-slice processing. uses raw pixel patches as target.
        if (
            self.raw_pixel_mae is not None
            and recon_branch == "raw"
            and t1_token_mask is not None
            and pet_token_mask is not None
        ):
            if t1_out.last_hidden_slices is None or pet_out.last_hidden_slices is None:
                raise RuntimeError(
                    "last_hidden_slices is None — recon_branch='raw' "
                    "is only usable with 2D encoders (BioMedCLIP2D, DINOv2_2D) that support return_slices=True."
                )

            B = t1_out.last_hidden.size(0)
            D_t1 = t1_out.num_slices
            D_pet = pet_out.num_slices

            # Decoder input: final-layer per-slice tokens (NOT detached)
            t1_input = t1_out.last_hidden_slices       # (B*D_t1, N_t1, 768)
            pet_input = pet_out.last_hidden_slices      # (B*D_pet, N_pet, 768)
            t1_mask_used = t1_token_mask                # (B*D_t1, N_t1)
            pet_mask_used = pet_token_mask              # (B*D_pet, N_pet)

            # Raw pixel targets: patchify input images
            t1_slices = batch["t1"].permute(0, 2, 1, 3, 4).reshape(
                B * D_t1, batch["t1"].size(1), batch["t1"].size(3), batch["t1"].size(4),
            )  # (B*D_t1, C, H, W)
            pet_slices = batch["pet"].permute(0, 2, 1, 3, 4).reshape(
                B * D_pet, batch["pet"].size(1), batch["pet"].size(3), batch["pet"].size(4),
            )  # (B*D_pet, C, H, W)

            t1_target = RawPixelMAE.patchify(t1_slices, self.raw_pixel_mae.t1_patch_size)
            pet_target = RawPixelMAE.patchify(pet_slices, self.raw_pixel_mae.pet_patch_size)

            if self.raw_pixel_mae.per_patch_norm:
                t1_target = self.raw_pixel_mae.normalize_target(t1_target)
                pet_target = self.raw_pixel_mae.normalize_target(pet_target)

            t1_target = t1_target.detach()
            pet_target = pet_target.detach()

            # SNP conditioning: (B, D) → (B*D_mod, D) (only when SNP available)
            snp_t1 = snp_pet = None
            if self.use_snp:
                snp_cls = snp_out.cls_feats[idx_last]
                snp_t1 = snp_cls.unsqueeze(1).expand(B, D_t1, -1).reshape(B * D_t1, -1)
                snp_pet = snp_cls.unsqueeze(1).expand(B, D_pet, -1).reshape(B * D_pet, -1)

            t1_pred = self.raw_pixel_mae._decode_one(
                t1_input, t1_mask_used, self.raw_pixel_mae.t1_decoder, snp_t1,
            )
            pet_pred = self.raw_pixel_mae._decode_one(
                pet_input, pet_mask_used, self.raw_pixel_mae.pet_decoder, snp_pet,
            )

            mae_output = {
                "t1_pred": t1_pred,
                "pet_pred": pet_pred,
                "t1_target": t1_target,
                "pet_target": pet_target,
                "t1_mask": t1_mask_used,
                "pet_mask": pet_mask_used,
            }
            return feats, cls_tokens, mae_output

        # ── PatchFeatureMAE branch ──────────────────────────────────────
        # active only when both t1_token_mask / pet_token_mask are provided.
        # with --no-recon or no mask, fall through to the legacy latent MAE branch below.
        if (
            self.patch_feature_mae is not None
            and t1_token_mask is not None
            and pet_token_mask is not None
        ):
            if t1_out.patch_hidden is None or pet_out.patch_hidden is None:
                raise RuntimeError(
                    f"patch_hidden is None — return_patch_at={self.target_layer} was "
                    "not passed to the encoder. Check that target_layer is within the encoder depth range."
                )

            B = t1_out.last_hidden.size(0)  # original batch size (always B)

            if recon_branch == "slice" and t1_out.last_hidden_slices is not None:
                # per-slice: (B*D, N, 768) — each slice processed independently
                # _build_token_masks() already returns (B*D, N) masks, so no expansion needed
                t1_input     = t1_out.last_hidden_slices    # (B*D_t1, N_t1, 768)
                t1_target    = t1_out.patch_hidden_slices   # (B*D_t1, N_t1, 768) detached
                t1_mask_used = t1_token_mask                # (B*D_t1, N_t1)
                D_t1 = t1_out.num_slices
            else:
                # averaged (default): (B, N, 768)
                t1_input    = t1_out.last_hidden[:, 1:, :]
                t1_target   = t1_out.patch_hidden[:, 1:, :]
                t1_mask_used = t1_token_mask

            if recon_branch == "slice" and pet_out.last_hidden_slices is not None:
                pet_input     = pet_out.last_hidden_slices   # (B*D_pet, N_pet, 768)
                pet_target    = pet_out.patch_hidden_slices  # (B*D_pet, N_pet, 768) detached
                pet_mask_used = pet_token_mask                # (B*D_pet, N_pet)
                D_pet = pet_out.num_slices
            else:
                pet_input    = pet_out.last_hidden[:, 1:, :]
                pet_target   = pet_out.patch_hidden[:, 1:, :]
                pet_mask_used = pet_token_mask

            snp_cls = snp_out.cls_feats[idx_last] if self.use_snp else None

            if recon_branch == "slice" and t1_out.last_hidden_slices is not None:
                # D_t1 ≠ D_pet possible → call _decode_one per modality separately
                snp_t1 = snp_pet = None
                if snp_cls is not None:
                    snp_t1 = snp_cls.unsqueeze(1).expand(B, D_t1, -1).reshape(B * D_t1, -1)
                    snp_pet = snp_cls.unsqueeze(1).expand(B, D_pet, -1).reshape(B * D_pet, -1)
                t1_pred = self.patch_feature_mae._decode_one(
                    t1_input, t1_mask_used, self.patch_feature_mae.t1_decoder, snp_t1,
                )
                pet_pred = self.patch_feature_mae._decode_one(
                    pet_input, pet_mask_used, self.patch_feature_mae.pet_decoder, snp_pet,
                )
            else:
                t1_pred, pet_pred = self.patch_feature_mae(
                    t1_input=t1_input,
                    pet_input=pet_input,
                    t1_mask=t1_mask_used,
                    pet_mask=pet_mask_used,
                    snp_feat=snp_cls,
                )

            mae_output = {
                "t1_pred":   t1_pred,
                "pet_pred":  pet_pred,
                "t1_target": t1_target,
                "pet_target": pet_target,
                "t1_mask":   t1_mask_used,
                "pet_mask":  pet_mask_used,
            }
            return feats, cls_tokens, mae_output

        # ── CrossModalPatchMAE branch (shared encoder + split decoder) ──
        # SNP is a prior: excluded during warmup (cross_modal=False), participates only post-warmup
        # only T1/PET are reconstruction targets
        if self.cross_modal_mae is not None:
            if recon_branch in ("patch", "slice"):
                if patch_mask is None:
                    raise ValueError(f"patch_mask required for recon_branch='{recon_branch}'")

                B = t1_out.last_hidden.size(0)
                device = t1_out.last_hidden.device

                if recon_branch == "slice" and t1_out.last_hidden_slices is not None:
                    D_t1  = t1_out.num_slices
                    D_pet = pet_out.num_slices
                    t1_patch = t1_out.last_hidden_slices.reshape(B, D_t1 * t1_out.last_hidden_slices.size(1), -1)
                    pet_patch = pet_out.last_hidden_slices.reshape(B, D_pet * pet_out.last_hidden_slices.size(1), -1)
                else:
                    t1_patch = t1_out.last_hidden[:, 1:, :]
                    pet_patch = pet_out.last_hidden[:, 1:, :]

                n_t1 = t1_patch.size(1)
                n_pet = pet_patch.size(1)

                # patch_mask: (B, T, D) where T = n_t1 + n_pet (+ n_snp for LatentMAE)
                # CrossModalMAE reconstructs only T1/PET → split out just the T1/PET parts of the mask
                t1_mask = patch_mask[:, :n_t1, :]
                pet_mask = patch_mask[:, n_t1:n_t1 + n_pet, :]

                t1_mod_ids = torch.zeros((B, n_t1), dtype=torch.long, device=device)
                pet_mod_ids = torch.ones((B, n_pet), dtype=torch.long, device=device)

                # SNP prior (used only when cross_modal=True)
                snp_tokens = snp_mod_ids = None
                if self.use_snp and snp_out is not None:
                    snp_tokens = snp_out.last_hidden
                    snp_mod_ids = torch.full((B, snp_tokens.size(1)), 2, dtype=torch.long, device=device)

                t1_pred, pet_pred = self.cross_modal_mae(
                    t1_tokens=t1_patch, pet_tokens=pet_patch,
                    t1_mask=t1_mask, pet_mask=pet_mask,
                    t1_mod_ids=t1_mod_ids, pet_mod_ids=pet_mod_ids,
                    snp_tokens=snp_tokens, snp_mod_ids=snp_mod_ids,
                    cross_modal=cross_modal,
                )

                # return as T1+PET concat (dimwise_recon_loss compatible)
                recon_tokens = torch.cat([t1_patch, pet_patch], dim=1)
                # decoder forward already done above with non-detached input → encoder gradient flows through the decoder input path
                if self.detach_recon_target:
                    recon_tokens = recon_tokens.detach()
                mae_pred = torch.cat([t1_pred, pet_pred], dim=1)
                loss_mask = torch.cat([t1_mask, pet_mask], dim=1)
                return feats, recon_tokens, mae_pred, loss_mask

            # cls mode
            n_img = 2  # T1 + PET
            t1_cls = cls_tokens[:, :1, :]
            pet_cls = cls_tokens[:, 1:2, :]
            t1_mask_cls = input_mask[:, :1, :] if input_mask is not None else torch.zeros_like(t1_cls, dtype=torch.bool)
            pet_mask_cls = input_mask[:, 1:2, :] if input_mask is not None else torch.zeros_like(pet_cls, dtype=torch.bool)
            t1_mod = torch.zeros((cls_tokens.size(0), 1), dtype=torch.long, device=cls_tokens.device)
            pet_mod = torch.ones((cls_tokens.size(0), 1), dtype=torch.long, device=cls_tokens.device)

            snp_tokens = snp_mod_ids = None
            if self.use_snp and cls_tokens.size(1) > 2:
                snp_tokens = cls_tokens[:, 2:, :]
                snp_mod_ids = torch.full((cls_tokens.size(0), 1), 2, dtype=torch.long, device=cls_tokens.device)

            t1_pred, pet_pred = self.cross_modal_mae(
                t1_tokens=t1_cls, pet_tokens=pet_cls,
                t1_mask=t1_mask_cls, pet_mask=pet_mask_cls,
                t1_mod_ids=t1_mod, pet_mod_ids=pet_mod,
                snp_tokens=snp_tokens, snp_mod_ids=snp_mod_ids,
                cross_modal=cross_modal,
            )
            recon_tokens = torch.cat([t1_cls, pet_cls], dim=1)
            if self.detach_recon_target:
                recon_tokens = recon_tokens.detach()
            mae_pred = torch.cat([t1_pred, pet_pred], dim=1)
            loss_mask = torch.cat([t1_mask_cls, pet_mask_cls], dim=1)
            return feats, recon_tokens, mae_pred, loss_mask

        # ── legacy: --no-recon mode ──────────────────────────────────────
        if self.latent_mae is None and self.cross_modal_mae is None:
            return feats, cls_tokens, None

        if recon_branch in ("patch", "slice"):
            if patch_mask is None:
                raise ValueError(f"patch_mask must be provided when recon_branch='{recon_branch}'")

            B = t1_out.last_hidden.size(0)
            device = t1_out.last_hidden.device

            if recon_branch == "slice" and t1_out.last_hidden_slices is not None:
                D_t1  = t1_out.num_slices
                D_pet = pet_out.num_slices
                t1_patch  = t1_out.last_hidden_slices.reshape(B, D_t1 * t1_out.last_hidden_slices.size(1), -1)
                pet_patch = pet_out.last_hidden_slices.reshape(B, D_pet * pet_out.last_hidden_slices.size(1), -1)
            else:
                t1_patch  = t1_out.last_hidden[:, 1:, :]
                pet_patch = pet_out.last_hidden[:, 1:, :]

            tok_list = [t1_patch, pet_patch]
            id_list = [
                torch.zeros((B, t1_patch.size(1)), dtype=torch.long, device=device),
                torch.ones((B, pet_patch.size(1)), dtype=torch.long, device=device),
            ]
            if self.use_snp:
                snp_seq = snp_out.last_hidden
                tok_list.append(snp_seq)
                id_list.append(torch.full((B, snp_seq.size(1)), 2, dtype=torch.long, device=device))

            tokens = torch.cat(tok_list, dim=1)
            mod_ids = torch.cat(id_list, dim=1)

            mae_pred = self.latent_mae(tokens=tokens, mask=patch_mask, mod_ids=mod_ids)  # (B, T, D)
            # decoder already forwarded with non-detached tokens → encoder gradient flows through the decoder input path
            # if detach_recon_target=True, only the target path (second MSE argument) is stop-gradient → prevents collapse
            tokens_target = tokens.detach() if self.detach_recon_target else tokens
            return feats, tokens_target, mae_pred

        mae_pred = self.latent_mae(tokens=cls_tokens, mask=input_mask)  # (B,3,D)
        cls_target = cls_tokens.detach() if self.detach_recon_target else cls_tokens
        return feats, cls_target, mae_pred


class MultiModalStage3Classifier(nn.Module):
    """
    Classifier placed on top of the Stage2 model. For diagnosis (binary classification) finetuning.

    - mode "transformer": takes each encoder's 12th-layer CLS tokens as input, variable-length (missing modalities excluded) Transformer
                         → predicts from available modalities only, even when some are missing
    - mode "mae": flatten the Latent MAE reconstruction output (mae_pred) then classify with a linear layer
    - mode "concat": concat the encoders' 12th-layer CLS tokens then linear (legacy compatible)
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
        mask_tokens: (B, 3, D) True=mask at that position (reflects actual missing).
                     If None, generated from the batch's missing flags.
        Returns: logits (B, num_classes)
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
