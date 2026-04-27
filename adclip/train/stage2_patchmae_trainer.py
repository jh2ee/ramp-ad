# adclip/train/stage2_patchmae_trainer.py
# -*- coding: utf-8 -*-
"""
PatchFeatureMAE 전용 trainer 확장.

Stage2Trainer에서 추가/변경:
  - patch_feature_recon_loss(): masked patch MSE (모달리티별, 가려진 위치만)
  - Stage2PatchMAETrainer._build_token_masks(): T1/PET 토큰 단위 마스크 (SNP 제외)
  - Stage2PatchMAETrainer._collect_features(): 마스크 없이 contrastive features 수집 (visualization용)

Stage2Trainer에서 그대로 상속:
  - _mask_ratio(), _pick_synth_full()  — mask ratio schedule + modality drop
  - visualize_epoch(), _compute_retrieval_metrics(), _vis_*  — 전체 visualization
  - _subset_batch()  — 배치 분할 유틸
"""

from typing import Dict, List, Optional
import torch

from adclip.train.stage2_trainer import Stage2Trainer


# ─────────────────────────────────────────────────────────────────────
# Loss
# ─────────────────────────────────────────────────────────────────────

def patch_feature_recon_loss(
    pred:      torch.Tensor,  # (B, N, D) decoder output
    target:    torch.Tensor,  # (B, N, D) intermediate-layer patch features (stop_gradient)
    loss_mask: torch.Tensor,  # (B, N) bool — True = loss 계산 (masked 위치만)
) -> torch.Tensor:
    """
    Masked patch feature reconstruction loss (element-wise MSE).

    - Masked 위치(loss_mask=True)에서만 MSE 계산.
    - Visible 위치는 loss에서 완전 제외.
    - target은 이미 detach된 상태로 전달됨 (encoder의 patch_hidden에서 detach).
    """
    if not loss_mask.any():
        return pred.sum() * 0.0

    mask = loss_mask.unsqueeze(-1).float()  # (B, N, 1) — feature dim으로 broadcast
    diff = (pred - target) ** 2             # (B, N, D)
    diff = diff * mask                      # masked 위치만 남김

    # 평균: masked element 수 × feature dim
    denom = (loss_mask.float().sum() * pred.size(-1)).clamp(min=1.0)
    return diff.sum() / denom


# ─────────────────────────────────────────────────────────────────────
# Trainer
# ─────────────────────────────────────────────────────────────────────

class Stage2PatchMAETrainer(Stage2Trainer):
    """
    PatchFeatureMAE용 Stage2Trainer 확장.

    핵심 변경:
      _build_token_masks() — T1/PET 각각의 토큰 단위 mask 생성 (SNP 제외)
      _collect_features()  — mask 없이 contrastive features만 수집 (vis용)

    기존 Stage2Trainer에서 그대로 사용:
      _mask_ratio(), _pick_synth_full()
      visualize_epoch(), _compute_retrieval_metrics(), _vis_similarity_matrix(),
      _vis_tsne_modality(), _subset_batch()
    """

    def _build_token_masks(
        self,
        model,
        batch: Dict[str, torch.Tensor],
        epoch: int,
    ):
        """
        T1/PET 토큰 단위 마스크 생성. SNP는 reconstruction 대상이 아니므로 mask 없음.

        recon_branch == "slice" 일 때:
          각 slice를 독립 처리 → mask shape (B*D, N_t1) / (B*D, N_pet)
          missing/synth 플래그는 sample 단위(B)에서 slice 단위(B*D)로 확장
        recon_branch != "slice" (기본, "patch") 일 때:
          averaged 복원 → mask shape (B, N_t1) / (B, N_pet)

        반환:
          t1_input_mask, pet_input_mask, t1_loss_mask, pet_loss_mask, synth_full, ratio
        """
        B      = batch["t1"].size(0)
        device = batch["t1"].device
        ratio  = self._mask_ratio(epoch)

        n_t1  = int(model.t1_encoder.vit.pos_embed.size(1) - 1)
        n_pet = int(model.pet_encoder.vit.pos_embed.size(1) - 1)

        real_missing = torch.stack(
            [batch["missing_t1"], batch["missing_pet"], batch["missing_snp"]], dim=1
        )  # (B, 3)
        synth_full = self._pick_synth_full(real_missing, epoch)  # (B, 3)

        use_slice = getattr(self, "recon_branch", "patch") in ("slice", "raw")

        if use_slice:
            # slice 모드: mask shape (B*D, N)
            D_t1  = batch["t1"].size(2)   # (B, C, D, H, W)
            D_pet = batch["pet"].size(2)

            def _tok_mask_slice(n_tok: int, D_mod: int,
                                missing_flag: torch.Tensor, synth_flag: torch.Tensor):
                """
                missing/synth 플래그를 (B,) → (B*D,)로 확장 후 (B*D, n_tok) 마스크 생성.
                """
                BD = B * D_mod
                # sample 단위 플래그 → slice 단위로 확장
                missing_exp = missing_flag.unsqueeze(1).expand(B, D_mod).reshape(BD)
                synth_exp   = synth_flag.unsqueeze(1).expand(B, D_mod).reshape(BD)
                valid_exp   = ~missing_exp

                rand = torch.rand((BD, n_tok), device=device)
                base = (rand < ratio) & valid_exp.unsqueeze(1)

                input_m = base | missing_exp.unsqueeze(1).expand(BD, n_tok)
                input_m = input_m | synth_exp.unsqueeze(1).expand(BD, n_tok)

                loss_m = input_m.clone()
                loss_m = loss_m & (~missing_exp.unsqueeze(1).expand(BD, n_tok))
                loss_m = loss_m | synth_exp.unsqueeze(1).expand(BD, n_tok)

                return input_m, loss_m

            t1_in,  t1_loss  = _tok_mask_slice(n_t1,  D_t1,  batch["missing_t1"],  synth_full[:, 0])
            pet_in, pet_loss = _tok_mask_slice(n_pet, D_pet, batch["missing_pet"], synth_full[:, 1])

        else:
            # averaged 모드(기본): mask shape (B, N)
            def _tok_mask(n_tok: int, missing_flag: torch.Tensor, synth_flag: torch.Tensor):
                valid_tok = ~missing_flag  # (B,)
                rand = torch.rand((B, n_tok), device=device)
                base = (rand < ratio) & valid_tok.unsqueeze(1)

                input_m = base | missing_flag.unsqueeze(1).expand(B, n_tok)
                input_m = input_m | synth_flag.unsqueeze(1).expand(B, n_tok)

                loss_m = input_m.clone()
                loss_m = loss_m & (~missing_flag.unsqueeze(1).expand(B, n_tok))
                loss_m = loss_m | synth_flag.unsqueeze(1).expand(B, n_tok)

                return input_m, loss_m

            t1_in,  t1_loss  = _tok_mask(n_t1,  batch["missing_t1"],  synth_full[:, 0])
            pet_in, pet_loss = _tok_mask(n_pet, batch["missing_pet"], synth_full[:, 1])

        return t1_in, pet_in, t1_loss, pet_loss, synth_full, ratio

    def _collect_features(self, model, loader, n_samples: int):
        """
        Override: PatchFeatureMAE 시각화용 feature 수집.

        마스크 없이 model(batch)를 호출 → contrastive features(feats)만 반환.
        patch_feature_mae 분기는 t1_token_mask/pet_token_mask가 없으면 실행되지 않음.
        """
        all_t1:  Dict[int, List[torch.Tensor]] = {L: [] for L in self.hook_layers}
        all_pet: Dict[int, List[torch.Tensor]] = {L: [] for L in self.hook_layers}
        all_valid_t1, all_valid_pet = [], []
        all_ptids:  List[str] = []
        all_labels: List[torch.Tensor] = []
        collected = 0

        model.eval()
        with torch.no_grad():
            for batch in loader:
                for k, v in batch.items():
                    if torch.is_tensor(v):
                        batch[k] = v.to(self.device)

                B = batch["t1"].size(0)
                try:
                    # 마스크 미전달 → patch_feature_mae 분기 skip → (feats, cls_tokens, None)
                    feats, _, _ = model(batch)
                except Exception as e:
                    self.logger.warning(f"[vis] forward 오류 건너뜀: {e}")
                    continue

                for L in self.hook_layers:
                    all_t1[L].append(feats[f"t1_L{L}"].cpu())
                    all_pet[L].append(feats[f"pet_L{L}"].cpu())
                all_valid_t1.append((~batch["missing_t1"]).cpu())
                all_valid_pet.append((~batch["missing_pet"]).cpu())
                all_labels.append(batch["label"].cpu())
                all_ptids.extend(batch.get("ptid", [""] * B))
                collected += B
                if collected >= n_samples:
                    break

        model.train()
        if not all_valid_t1:
            return None

        import numpy as np
        return dict(
            t1_feats  = {L: torch.cat(all_t1[L],  dim=0)[:n_samples] for L in self.hook_layers},
            pet_feats = {L: torch.cat(all_pet[L], dim=0)[:n_samples] for L in self.hook_layers},
            valid_t1  = torch.cat(all_valid_t1,  dim=0)[:n_samples].numpy().astype(bool),
            valid_pet = torch.cat(all_valid_pet, dim=0)[:n_samples].numpy().astype(bool),
            labels    = torch.cat(all_labels,    dim=0)[:n_samples].numpy(),
            ptids     = all_ptids[:n_samples],
        )
