# ramp/train/stage2_trainer.py
# -*- coding: utf-8 -*-

import os
from typing import Dict, List, Optional
import numpy as np
import torch
from torch.cuda.amp import autocast

from ramp.train.base_trainer import BaseTrainer
from ramp.utils.losses import masked_info_nce_loss, asymmetric_info_nce_loss


def dimwise_recon_loss(pred: torch.Tensor, target: torch.Tensor, loss_mask: torch.Tensor):
    """
    pred/target: (B,M,D)
    loss_mask:   (B,M,D) compute MSE only at True positions
    """
    diff = (pred - target) ** 2  # (B,M,D)
    diff = diff * loss_mask.float()
    denom = loss_mask.float().sum().clamp(min=1.0)
    return diff.sum() / denom


def patch_feature_recon_loss(
    pred:      torch.Tensor,
    target:    torch.Tensor,
    loss_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Masked patch reconstruction loss (element-wise MSE).
    Shared by PatchFeatureMAE / RawPixelMAE.

    pred/target: (B, N, D)
    loss_mask:   (B, N) bool -- True = position where loss is computed
    """
    if not loss_mask.any():
        return pred.sum() * 0.0
    mask = loss_mask.unsqueeze(-1).float()
    diff = (pred - target) ** 2 * mask
    denom = (loss_mask.float().sum() * pred.size(-1)).clamp(min=1.0)
    return diff.sum() / denom


class Stage2Trainer(BaseTrainer):
    """
    Update points:
      - latent dim-wise masking ratio schedule:
          start: 0.50 -> 0.75 by the end of warmup
          after: 0.75 -> linearly increases up to mask_end
      - after warmup: add modality full masking (synth missing)
      - real missing: excluded from recon loss, and that pair is also excluded from contrastive
      - synth full masking (masking an existing modality): included in recon loss
      - synth_missing_warmup_epochs: epoch at which synth missing starts (separate from warmup_epochs)
    """
    def __init__(
        self,
        logger,
        device,
        amp: bool,
        grad_clip_norm: float,
        hook_layers,
        temperature: float,

        # masking schedule
        mask_start: float,
        mask_mid: float,
        mask_end: float,
        warmup_epochs: int,
        max_epochs: int,

        # synth missing
        synth_missing_prob: float,
        synth_missing_warmup_epochs: int = None,  # if None, same as warmup_epochs

        # reconstruction branch (cls -> dimension-wise, patch/slice -> token-wise automatically)
        recon_branch: str = "cls",  # "cls", "patch", "slice"

        # whether to include SNP in the contrastive pairs
        snp_contrastive: bool = False,

        # per-layer contrastive loss weights (corresponding to hook_layers order)
        contrastive_weights: "list[float] | None" = None,

        # reconstruction loss weight: loss = c_loss + recon_weight * r_loss
        recon_weight: float = 1.0,

        # whether to use the reconstruction module (if False, contrastive only, without LatentMAE)
        use_recon: bool = True,

        # visualization interval (0 to disable)
        vis_interval: int = 10,

        # TensorBoard writer (optional)
        writer=None,
    ):
        super().__init__(logger, device, amp=amp, grad_clip_norm=grad_clip_norm)
        self.hook_layers = list(hook_layers)
        self.temperature = temperature

        self.mask_start = mask_start
        self.mask_mid = mask_mid
        self.mask_end = mask_end
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs

        self.synth_missing_prob = synth_missing_prob
        # if synth_missing_warmup_epochs is None, behave the same as warmup_epochs
        self.synth_missing_warmup_epochs = (
            synth_missing_warmup_epochs if synth_missing_warmup_epochs is not None
            else warmup_epochs
        )
        self.recon_branch = recon_branch
        self.snp_contrastive = snp_contrastive

        if contrastive_weights is None:
            contrastive_weights = [0.01, 0.05, 0.1]
        assert len(contrastive_weights) == len(self.hook_layers), \
            f"contrastive_weights({len(contrastive_weights)}) and hook_layers({len(self.hook_layers)}) have different lengths."
        self.contrastive_weights = contrastive_weights
        self.recon_weight = recon_weight
        self.use_recon = use_recon

        self.vis_interval = vis_interval
        self.writer = writer
        self.global_step = 0  # TensorBoard x-axis

    @staticmethod
    def _subset_batch(batch: Dict[str, torch.Tensor], keep_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Shrink the batch, keeping only samples where keep_mask=True.
        Subset only batch-first tensors; leave the rest unchanged.
        """
        new_batch = {}
        B = int(keep_mask.numel())
        for k, v in batch.items():
            if torch.is_tensor(v) and v.dim() > 0 and int(v.size(0)) == B:
                new_batch[k] = v[keep_mask]
            else:
                new_batch[k] = v
        return new_batch

    def _pick_synth_full(self, real_missing: torch.Tensor, epoch: int) -> torch.Tensor:
        """
        real_missing: (B, M) True=actually missing (M=2 or 3)
        Returns: synth_full (B, M)
        """
        B, M = real_missing.shape
        device = real_missing.device
        synth_full = torch.zeros((B, M), dtype=torch.bool, device=device)
        if epoch < self.synth_missing_warmup_epochs or self.synth_missing_prob <= 0.0:
            return synth_full

        full_real = (~real_missing).all(dim=1)
        if not bool(full_real.any()):
            return synth_full

        do = (torch.rand((B,), device=device) < self.synth_missing_prob) & full_real
        choice = torch.randint(0, M, size=(B,), device=device)
        rows = torch.nonzero(do, as_tuple=False).flatten()
        if rows.numel() > 0:
            synth_full[rows, choice[rows]] = True
        return synth_full

    def _mask_ratio(self, epoch: int) -> float:
        """
        Return the dim-wise mask ratio as a function of epoch
          - epoch < warmup: start -> mid
          - epoch >= warmup: mid -> end
        """
        if self.max_epochs <= 1:
            return self.mask_end

        if epoch < self.warmup_epochs:
            t = epoch / max(1, self.warmup_epochs)
            return self.mask_start + (self.mask_mid - self.mask_start) * t
        else:
            t = (epoch - self.warmup_epochs) / max(1, (self.max_epochs - self.warmup_epochs - 1))
            t = min(max(t, 0.0), 1.0)
            return self.mask_mid + (self.mask_end - self.mask_mid) * t

    def _build_cls_masks(self, batch: Dict[str, torch.Tensor], epoch: int, D: int):
        """
        Returns:
          - input_mask: (B,M,D)  True=masked in the MAE input (M=2 or 3)
          - loss_mask:  (B,M,D)  True=included in the reconstruction loss
          - synth_full: (B,M)    True=that modality is full-masked (masking an existing modality)
        """
        B = batch["t1"].size(0)
        device = batch["t1"].device
        use_snp = getattr(self, "use_snp", True)

        # real missing flags (per modality token)
        missing_list = [batch["missing_t1"], batch["missing_pet"]]
        if use_snp:
            missing_list.append(batch["missing_snp"])
        real_missing = torch.stack(missing_list, dim=1)  # (B, M)

        # -------- CLS always uses dimension-wise masking (ratio applied) --------
        M = real_missing.size(1)  # 2 or 3
        ratio = self._mask_ratio(epoch)
        rand = torch.rand((B, M, D), device=device)
        input_mask = rand < ratio

        input_mask = input_mask | real_missing.unsqueeze(-1).expand(B, M, D)

        # -------- synth full masking (after synth_missing_warmup) --------
        synth_full = self._pick_synth_full(real_missing, epoch)
        input_mask = input_mask | synth_full.unsqueeze(-1).expand(B, M, D)

        # -------- build loss mask --------
        loss_mask = input_mask.clone()
        loss_mask = loss_mask & (~real_missing.unsqueeze(-1).expand(B, M, D))
        loss_mask = loss_mask | synth_full.unsqueeze(-1).expand(B, M, D)

        return input_mask, loss_mask, synth_full, ratio

    def _build_patch_masks(self, model, batch: Dict[str, torch.Tensor], epoch: int, D: int):
        """
        Build masks for patch/sequence token reconstruction.
        - ViT: N patch tokens excluding CLS
        - BERT: L-1 sequence tokens excluding CLS (padding excluded)

        Returns:
          - input_mask: (B,T,D)
          - loss_mask:  (B,T,D)
          - synth_full: (B,3)
          - ratio: float
        """
        B = batch["t1"].size(0)
        device = batch["t1"].device

        # compute token lengths
        n_t1 = int(model.t1_encoder.vit.pos_embed.size(1) - 1)
        n_pet = int(model.pet_encoder.vit.pos_embed.size(1) - 1)
        # snp_input_ids: (B, G, L) -- G genes. SNP encoder output has no CLS, use all G
        n_snp = int(batch["snp_input_ids"].size(1))

        ratio = self._mask_ratio(epoch)

        # real missing (per modality)
        real_missing = torch.stack([batch["missing_t1"], batch["missing_pet"], batch["missing_snp"]], dim=1)  # (B,3)
        synth_full = self._pick_synth_full(real_missing, epoch)  # (B,3)

        # -------- valid token masks --------
        valid_t1_tok = (~batch["missing_t1"]).unsqueeze(1).expand(B, n_t1)  # (B,n_t1)
        valid_pet_tok = (~batch["missing_pet"]).unsqueeze(1).expand(B, n_pet)  # (B,n_pet)

        # gene-level validity: only genes with at least 1 real token are valid (empty-string genes excluded)
        # snp_attention_mask: (B, G, L) -> valid if the per-gene sum > 1 (there are non-CLS tokens)
        if n_snp > 0:
            gene_valid = (batch["snp_attention_mask"].sum(dim=-1) > 1).bool()  # (B, G)
            attn = gene_valid  # (B, G) = (B, n_snp), no CLS so use all
        else:
            attn = batch["snp_attention_mask"].new_zeros((B, 0), dtype=torch.bool)
        valid_snp_tok = ((~batch["missing_snp"]).unsqueeze(1).expand(B, n_snp)) & attn  # (B,n_snp)

        def _token_mask(n_tok: int, valid_tok: torch.Tensor, missing_flag: torch.Tensor, synth_flag: torch.Tensor):
            if n_tok == 0:
                empty = batch["t1"].new_zeros((B, 0, D), dtype=torch.bool)
                return empty, empty

            rand = torch.rand((B, n_tok, 1), device=device)
            base = ((rand < ratio) & valid_tok.unsqueeze(-1)).expand(B, n_tok, D)  # (B,n_tok,D)

            # input: real missing / synth full mask all tokens and all dims
            input_m = base | missing_flag.view(B, 1, 1).expand(B, n_tok, D) | synth_flag.view(B, 1, 1).expand(B, n_tok, D)

            # loss: by default only the positions masked in input
            loss_m = input_m.clone()
            # exclude real missing
            loss_m = loss_m & (~missing_flag.view(B, 1, 1).expand(B, n_tok, D))
            # include synth full
            loss_m = loss_m | synth_flag.view(B, 1, 1).expand(B, n_tok, D)

            return input_m, loss_m

        input_t1, loss_t1 = _token_mask(n_t1, valid_t1_tok, batch["missing_t1"], synth_full[:, 0])
        input_pet, loss_pet = _token_mask(n_pet, valid_pet_tok, batch["missing_pet"], synth_full[:, 1])
        input_snp, loss_snp = _token_mask(n_snp, valid_snp_tok, batch["missing_snp"], synth_full[:, 2])

        # text padding must be excluded from the loss
        if n_snp > 0:
            pad_mask = attn.unsqueeze(-1).expand(B, n_snp, D)
            loss_snp = loss_snp & pad_mask

        input_mask = torch.cat([input_t1, input_pet, input_snp], dim=1)  # (B,T,D)
        loss_mask = torch.cat([loss_t1, loss_pet, loss_snp], dim=1)  # (B,T,D)

        return input_mask, loss_mask, synth_full, ratio

    def _build_slice_masks(self, model, batch: Dict[str, torch.Tensor], epoch: int, D: int):
        """
        Build masks for slice-mode reconstruction.
        Treat T1/PET as a per-slice (B*D_t1*N_t1 + D_pet*N_pet + G) sequence.

        Returns:
          - input_mask: (B, D_t1*N_t1 + D_pet*N_pet + G, D)
          - loss_mask:  (B, D_t1*N_t1 + D_pet*N_pet + G, D)
          - synth_full: (B, 3)
          - ratio: float
          - n_t1_total: int  (D_t1 * N_t1, T1 split boundary)
          - n_pet_total: int (D_pet * N_pet, PET split boundary)
        """
        B = batch["t1"].size(0)
        device = batch["t1"].device

        # number of slices
        D_t1 = batch["t1"].size(2)   # (B, C, D, H, W) -> dim 2 = depth
        D_pet = batch["pet"].size(2)

        # number of patches per slice
        n_t1  = int(model.t1_encoder.vit.pos_embed.size(1) - 1)
        n_pet = int(model.pet_encoder.vit.pos_embed.size(1) - 1)
        n_snp = int(batch["snp_input_ids"].size(1))

        n_t1_total  = n_t1 * D_t1
        n_pet_total = n_pet * D_pet

        ratio = self._mask_ratio(epoch)

        real_missing = torch.stack(
            [batch["missing_t1"], batch["missing_pet"], batch["missing_snp"]], dim=1
        )
        synth_full = self._pick_synth_full(real_missing, epoch)

        # valid token masks (treat all slices as one sample unit)
        valid_t1_tok  = (~batch["missing_t1"]).unsqueeze(1).expand(B, n_t1_total)
        valid_pet_tok = (~batch["missing_pet"]).unsqueeze(1).expand(B, n_pet_total)

        if n_snp > 0:
            gene_valid = (batch["snp_attention_mask"].sum(dim=-1) > 1).bool()
            attn = gene_valid
        else:
            attn = batch["snp_attention_mask"].new_zeros((B, 0), dtype=torch.bool)
        valid_snp_tok = ((~batch["missing_snp"]).unsqueeze(1).expand(B, n_snp)) & attn

        def _token_mask(n_tok, valid_tok, missing_flag, synth_flag):
            if n_tok == 0:
                empty = batch["t1"].new_zeros((B, 0, D), dtype=torch.bool)
                return empty, empty
            rand = torch.rand((B, n_tok, 1), device=device)
            base = ((rand < ratio) & valid_tok.unsqueeze(-1)).expand(B, n_tok, D)
            input_m = (base
                       | missing_flag.view(B, 1, 1).expand(B, n_tok, D)
                       | synth_flag.view(B, 1, 1).expand(B, n_tok, D))
            loss_m = input_m.clone()
            loss_m = loss_m & (~missing_flag.view(B, 1, 1).expand(B, n_tok, D))
            loss_m = loss_m | synth_flag.view(B, 1, 1).expand(B, n_tok, D)
            return input_m, loss_m

        input_t1,  loss_t1  = _token_mask(n_t1_total,  valid_t1_tok,  batch["missing_t1"],  synth_full[:, 0])
        input_pet, loss_pet = _token_mask(n_pet_total, valid_pet_tok, batch["missing_pet"], synth_full[:, 1])
        input_snp, loss_snp = _token_mask(n_snp,       valid_snp_tok, batch["missing_snp"], synth_full[:, 2])

        if n_snp > 0:
            pad_mask = attn.unsqueeze(-1).expand(B, n_snp, D)
            loss_snp = loss_snp & pad_mask

        input_mask = torch.cat([input_t1, input_pet, input_snp], dim=1)
        loss_mask  = torch.cat([loss_t1,  loss_pet,  loss_snp],  dim=1)

        return input_mask, loss_mask, synth_full, ratio, n_t1_total, n_pet_total

    def _build_raw_token_masks(self, model, batch: Dict[str, torch.Tensor], epoch: int):
        """
        Per-slice token masks for raw pixel reconstruction.
        Same logic as PatchMAETrainer._build_token_masks() (always per-slice).

        Returns:
          t1_input_mask, pet_input_mask, t1_loss_mask, pet_loss_mask, synth_full, ratio
          - mask shape: (B*D_mod, N_mod) bool
        """
        B = batch["t1"].size(0)
        device = batch["t1"].device
        ratio = self._mask_ratio(epoch)

        n_t1  = int(model.t1_encoder.vit.pos_embed.size(1) - 1)
        n_pet = int(model.pet_encoder.vit.pos_embed.size(1) - 1)

        D_t1  = batch["t1"].size(2)
        D_pet = batch["pet"].size(2)

        real_missing = torch.stack(
            [batch["missing_t1"], batch["missing_pet"], batch["missing_snp"]], dim=1
        )
        synth_full = self._pick_synth_full(real_missing, epoch)

        def _tok_mask_slice(n_tok, D_mod, missing_flag, synth_flag):
            BD = B * D_mod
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

        return t1_in, pet_in, t1_loss, pet_loss, synth_full, ratio

    def _split_patch_recon_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        loss_mask: torch.Tensor,
        n_t1: int,
        n_pet: int,
    ):
        """In patch mode, compute recon loss separately for T1/PET/SNP."""
        def _modal_loss(start, end):
            p = pred[:, start:end, :]
            t = target[:, start:end, :]
            m = loss_mask[:, start:end, :]
            denom = m.float().sum().clamp(min=1.0)
            return ((p - t) ** 2 * m.float()).sum() / denom

        r_t1  = _modal_loss(0, n_t1)
        r_pet = _modal_loss(n_t1, n_t1 + n_pet)
        r_snp = _modal_loss(n_t1 + n_pet, pred.size(1))
        return r_t1, r_pet, r_snp

    def train_one_epoch(self, model, loader, optimizer, epoch: int):
        model.train()
        total_loss   = 0.0
        total_c_loss = 0.0
        total_r_loss = 0.0
        total_r_t1   = 0.0
        total_r_pet  = 0.0
        total_r_snp  = 0.0
        processed_steps = 0
        skipped_steps = 0

        D = 768
        n_steps = len(loader)
        phase = "warmup" if epoch < self.warmup_epochs else "train "

        # in patch mode, n_t1/n_pet are fixed on the first batch
        _n_t1 = _n_pet = None

        use_snp = getattr(self, "use_snp", True)

        for step, batch in enumerate(loader):
            for k, v in batch.items():
                if torch.is_tensor(v):
                    batch[k] = v.to(self.device)

            # --no-snp: inject dummy SNP fields so mask/synth logic works unchanged
            if not use_snp:
                B = batch["t1"].size(0)
                batch.setdefault("missing_snp", torch.zeros(B, dtype=torch.bool, device=self.device))
                batch.setdefault("snp_input_ids", torch.zeros(B, 0, dtype=torch.long, device=self.device))
                batch.setdefault("snp_attention_mask", torch.zeros(B, 0, dtype=torch.long, device=self.device))

            if self.use_recon:
                _rb = getattr(self, "recon_branch", "cls")
                if _rb == "raw":
                    t1_in, pet_in, t1_loss, pet_loss, synth_full, ratio = \
                        self._build_raw_token_masks(model, batch, epoch)
                    recon_branch = "raw"
                elif _rb == "patch":
                    patch_input_mask, patch_loss_mask, synth_full, ratio = self._build_patch_masks(model, batch, epoch, D)
                    B = batch["t1"].size(0)
                    dummy_cls_mask = batch["t1"].new_zeros((B, 2 if not use_snp else 3, D), dtype=torch.bool)
                    input_mask = patch_input_mask
                    loss_mask = patch_loss_mask
                    recon_branch = "patch"
                    if _n_t1 is None:
                        _n_t1 = int(model.t1_encoder.vit.pos_embed.size(1) - 1)
                        _n_pet = int(model.pet_encoder.vit.pos_embed.size(1) - 1)
                elif _rb == "slice":
                    patch_input_mask, patch_loss_mask, synth_full, ratio, _n_t1, _n_pet = \
                        self._build_slice_masks(model, batch, epoch, D)
                    B = batch["t1"].size(0)
                    dummy_cls_mask = batch["t1"].new_zeros((B, 2 if not use_snp else 3, D), dtype=torch.bool)
                    input_mask = patch_input_mask
                    loss_mask = patch_loss_mask
                    recon_branch = "slice"
                else:
                    input_mask, loss_mask, synth_full, ratio = self._build_cls_masks(batch, epoch, D)
                    recon_branch = "cls"
            else:
                recon_branch = "none"
                ratio = 0.0

            with autocast(enabled=self.amp):
                if self.use_recon:
                    cross_modal = getattr(self, "cross_modal", True)
                    if recon_branch == "raw":
                        feats, tokens, mae_output = model(
                            batch, recon_branch="raw",
                            t1_token_mask=t1_in, pet_token_mask=pet_in,
                        )
                    elif recon_branch in ("patch", "slice"):
                        result = model(batch, input_mask=dummy_cls_mask, recon_branch=recon_branch, patch_mask=input_mask, cross_modal=cross_modal)
                        if len(result) == 4:
                            # CrossModalPatchMAE: returns (feats, tokens, mae_pred, cm_loss_mask)
                            feats, tokens, mae_pred, loss_mask = result
                        else:
                            feats, tokens, mae_pred = result
                    else:
                        result = model(batch, input_mask=input_mask, recon_branch="cls", cross_modal=cross_modal)
                        if len(result) == 4:
                            feats, tokens, mae_pred, loss_mask = result
                        else:
                            feats, tokens, mae_pred = result
                else:
                    feats, *_ = model(batch)

                # ---------- Contrastive ----------
                c_loss = 0.0
                valid_t1 = ~batch["missing_t1"]
                valid_pet = ~batch["missing_pet"]
                n_pairs = 3 if self.snp_contrastive else 1

                layer_c_vals = {}
                for layer_idx, L in enumerate(self.hook_layers):
                    w = self.contrastive_weights[layer_idx]
                    z_t1 = feats[f"t1_L{L}"]
                    z_pet = feats[f"pet_L{L}"]
                    # positive: valid_t1 & valid_pet (same-subject pairs)
                    # negative pool: all of valid_t1 / all of valid_pet (including partial-modal)
                    layer_c = asymmetric_info_nce_loss(z_t1, z_pet, valid_t1, valid_pet, temperature=self.temperature)

                    if self.snp_contrastive:
                        valid_snp = ~batch["missing_snp"]
                        z_snp = feats[f"snp_L{L}"]
                        layer_c = layer_c + asymmetric_info_nce_loss(z_t1, z_snp, valid_t1, valid_snp, temperature=self.temperature)
                        layer_c = layer_c + asymmetric_info_nce_loss(z_pet, z_snp, valid_pet, valid_snp, temperature=self.temperature)

                    c_loss = c_loss + w * (layer_c / n_pairs)
                    layer_c_vals[L] = (layer_c / n_pairs).item() if torch.is_tensor(layer_c) else layer_c

                # ---------- Recon ----------
                r_t1_val = r_pet_val = r_snp_val = 0.0
                if self.use_recon:
                    if recon_branch == "raw":
                        r_t1 = patch_feature_recon_loss(
                            mae_output["t1_pred"], mae_output["t1_target"], t1_loss)
                        r_pet = patch_feature_recon_loss(
                            mae_output["pet_pred"], mae_output["pet_target"], pet_loss)
                        r_loss = 0.5 * (r_t1 + r_pet)
                        r_t1_val  = r_t1.item()
                        r_pet_val = r_pet.item()
                    else:
                        r_loss = dimwise_recon_loss(mae_pred, tokens, loss_mask)
                    loss = c_loss + self.recon_weight * r_loss
                else:
                    r_loss = torch.zeros(1, device=self.device).squeeze()
                    loss = c_loss

                # per-modality recon (patch/slice mode)
                if self.use_recon and recon_branch in ("patch", "slice") and _n_t1 is not None:
                    with torch.no_grad():
                        r_t1_t, r_pet_t, r_snp_t = self._split_patch_recon_loss(
                            mae_pred, tokens, loss_mask, _n_t1, _n_pet
                        )
                    r_t1_val  = r_t1_t.item()
                    r_pet_val = r_pet_t.item()
                    r_snp_val = r_snp_t.item()

            optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), self.grad_clip_norm)
            self.scaler.step(optimizer)
            self.scaler.update()

            c_val = c_loss.item() if torch.is_tensor(c_loss) else float(c_loss)
            r_val = r_loss.item()
            l_val = loss.item()

            # skip NaN/Inf batch (guards against forward NaN from e.g. empty slices)
            if not (torch.isfinite(loss)):
                self.logger.warning(
                    f"  [!] NaN/Inf loss at E{epoch} step {step} "
                    f"(c={c_val:.4f} r={r_val:.4f}) -- batch skipped"
                )
                optimizer.zero_grad(set_to_none=True)
                continue

            total_loss   += l_val
            total_c_loss += c_val
            total_r_loss += r_val
            total_r_t1   += r_t1_val
            total_r_pet  += r_pet_val
            total_r_snp  += r_snp_val
            processed_steps += 1

            # ---------- TensorBoard (step) ----------
            if self.writer is not None:
                self.writer.add_scalar("step/loss",       l_val, self.global_step)
                self.writer.add_scalar("step/loss_c",     c_val, self.global_step)
                self.writer.add_scalar("step/loss_r",     r_val, self.global_step)
                self.writer.add_scalar("step/mask_ratio", ratio, self.global_step)
                if self.use_recon and recon_branch in ("patch", "slice", "raw"):
                    self.writer.add_scalar("step/loss_r_t1",  r_t1_val,  self.global_step)
                    self.writer.add_scalar("step/loss_r_pet", r_pet_val, self.global_step)
                    if recon_branch != "raw":
                        self.writer.add_scalar("step/loss_r_snp", r_snp_val, self.global_step)
                for L, lc in layer_c_vals.items():
                    self.writer.add_scalar(f"step/contrastive_L{L}", lc, self.global_step)
            self.global_step += 1

            # ---------- Console log (step) ----------
            if step % 20 == 0:
                pct = 100.0 * step / n_steps
                self.logger.info(
                    f"[{phase}] E{epoch:>3d} | {step:>4d}/{n_steps} ({pct:5.1f}%) | "
                    f"loss {l_val:.4f}  c {c_val:.4f}  r {r_val:.4f} | mask {ratio:.3f}"
                )

        # ---------- Epoch aggregation ----------
        avg_loss = total_loss   / max(1, processed_steps)
        avg_c    = total_c_loss / max(1, processed_steps)
        avg_r    = total_r_loss / max(1, processed_steps)
        avg_r_t1  = total_r_t1  / max(1, processed_steps)
        avg_r_pet = total_r_pet / max(1, processed_steps)
        avg_r_snp = total_r_snp / max(1, processed_steps)

        if self.writer is not None:
            self.writer.add_scalar("epoch/loss",          avg_loss, epoch)
            self.writer.add_scalar("epoch/loss_c",        avg_c,    epoch)
            self.writer.add_scalar("epoch/loss_r",        avg_r,    epoch)
            self.writer.add_scalar("epoch/loss_r_t1",     avg_r_t1,  epoch)
            self.writer.add_scalar("epoch/loss_r_pet",    avg_r_pet, epoch)
            self.writer.add_scalar("epoch/loss_r_snp",    avg_r_snp, epoch)
            self.writer.add_scalar("epoch/skipped_steps", skipped_steps, epoch)
            self.writer.flush()

        if skipped_steps > 0:
            self.logger.info(
                f"[{phase}] E{epoch:>3d} | skipped {skipped_steps} batch(es) (no full-modality samples)"
            )

        return avg_loss

    # ──────────────────────────────────────────────────────────────
    # Visualization
    # ──────────────────────────────────────────────────────────────

    @staticmethod
    def _unpatchify_2d(
        patches: torch.Tensor,
        patch_size: int,
        out_hw,
        in_chans: int = 1,
    ) -> torch.Tensor:
        """
        Reconstruct a flattened 2D patch tensor back into an image.

        Args:
            patches: (N, patch_dim)
            patch_size: 2D square patch size
            out_hw: original (H, W). Uses only the evenly divisible region, same as patchify
        Returns:
            (C, H_trim, W_trim)
        """
        if patches.dim() != 2:
            raise ValueError(f"patches must be 2D, got shape={tuple(patches.shape)}")

        H, W = int(out_hw[0]), int(out_hw[1])
        p = int(patch_size)
        H_trim = (H // p) * p
        W_trim = (W // p) * p
        gh, gw = H_trim // p, W_trim // p
        expected = gh * gw
        if patches.size(0) != expected:
            raise ValueError(
                f"patch count mismatch: got {patches.size(0)}, expected {expected} "
                f"for out_hw={out_hw}, patch_size={patch_size}"
            )

        x = patches.reshape(gh, gw, p, p, in_chans)
        x = x.permute(4, 0, 2, 1, 3).reshape(in_chans, H_trim, W_trim)
        return x

    @staticmethod
    def _denormalize_raw_patch_prediction(
        pred: torch.Tensor,
        raw_target: torch.Tensor,
        per_patch_norm: bool,
    ) -> torch.Tensor:
        if not per_patch_norm:
            return pred
        mean = raw_target.mean(dim=-1, keepdim=True)
        var = raw_target.var(dim=-1, keepdim=True)
        return pred * (var + 1e-6).sqrt() + mean

    def _build_raw_recon_panel(
        self,
        model,
        batch: Dict[str, torch.Tensor],
        mae_output: Dict[str, torch.Tensor],
        sample_idx: int,
        mod_key: str,
    ):
        from ramp.models.raw_pixel_mae import RawPixelMAE

        if mod_key not in ("t1", "pet"):
            raise ValueError(f"Unsupported modality for raw recon panel: {mod_key}")

        img = batch[mod_key][sample_idx].detach()
        n_slices = int(img.size(1))
        patch_size = (
            model.raw_pixel_mae.t1_patch_size
            if mod_key == "t1" else model.raw_pixel_mae.pet_patch_size
        )

        all_masks = mae_output[f"{mod_key}_mask"]
        slice_masks = all_masks[sample_idx * n_slices:(sample_idx + 1) * n_slices]
        slice_idx = int(slice_masks.float().sum(dim=1).argmax().item())

        slice_img = img[:, slice_idx, :, :].unsqueeze(0).float()
        raw_target = RawPixelMAE.patchify(slice_img, patch_size)[0].float()
        pred_norm = mae_output[f"{mod_key}_pred"][sample_idx * n_slices + slice_idx].detach().float()
        pred = self._denormalize_raw_patch_prediction(
            pred_norm,
            raw_target,
            per_patch_norm=model.raw_pixel_mae.per_patch_norm,
        )
        patch_mask = slice_masks[slice_idx].detach().bool()

        recon = torch.where(patch_mask.unsqueeze(-1), pred, raw_target)
        diff = (recon - raw_target).abs() * patch_mask.unsqueeze(-1).float()

        target_img = self._unpatchify_2d(raw_target, patch_size, slice_img.shape[-2:], int(slice_img.size(1)))
        recon_img = self._unpatchify_2d(recon, patch_size, slice_img.shape[-2:], int(slice_img.size(1)))
        diff_img = self._unpatchify_2d(diff, patch_size, slice_img.shape[-2:], int(slice_img.size(1)))

        masked_ratio = float(patch_mask.float().mean().item())
        masked_mae = float((pred[patch_mask] - raw_target[patch_mask]).abs().mean().item()) if patch_mask.any() else 0.0

        return {
            "name": mod_key.upper(),
            "slice_idx": slice_idx,
            "masked_ratio": masked_ratio,
            "masked_mae": masked_mae,
            "target": target_img[0].cpu().numpy(),
            "recon": recon_img[0].cpu().numpy(),
            "diff": diff_img[0].cpu().numpy(),
        }

    def _vis_raw_reconstruction(
        self,
        model,
        loader,
        epoch: int,
        vis_dir: str,
    ):
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            return

        if (
            not self.use_recon
            or getattr(self, "recon_branch", "cls") != "raw"
            or not hasattr(model, "raw_pixel_mae")
            or model.raw_pixel_mae is None
        ):
            return

        use_snp = getattr(self, "use_snp", True)
        was_training = model.training
        vis_rows = None
        vis_ratio = None
        vis_ptid = ""
        vis_sample_idx = None

        model.eval()
        with torch.no_grad():
            for batch in loader:
                for k, v in batch.items():
                    if torch.is_tensor(v):
                        batch[k] = v.to(self.device)

                B = batch["t1"].size(0)
                if not use_snp:
                    batch.setdefault("missing_snp", torch.zeros(B, dtype=torch.bool, device=self.device))
                    batch.setdefault("snp_input_ids", torch.zeros(B, 0, dtype=torch.long, device=self.device))
                    batch.setdefault("snp_attention_mask", torch.zeros(B, 0, dtype=torch.long, device=self.device))

                valid_pair = (~batch["missing_t1"]) & (~batch["missing_pet"])
                if not bool(valid_pair.any()):
                    continue

                try:
                    t1_in, pet_in, _, _, _, ratio = self._build_raw_token_masks(model, batch, epoch)
                    with autocast(enabled=self.amp):
                        _, _, mae_output = model(
                            batch,
                            recon_branch="raw",
                            t1_token_mask=t1_in,
                            pet_token_mask=pet_in,
                        )
                except Exception as e:
                    self.logger.warning(f"[vis] raw reconstruction forward error, skipping: {e}")
                    continue

                D_t1 = batch["t1"].size(2)
                D_pet = batch["pet"].size(2)
                cand_idx = torch.nonzero(valid_pair, as_tuple=False).flatten()
                best_score = -1
                sample_idx = int(cand_idx[0].item())
                for idx in cand_idx.tolist():
                    t1_score = int(mae_output["t1_mask"][idx * D_t1:(idx + 1) * D_t1].sum().item())
                    pet_score = int(mae_output["pet_mask"][idx * D_pet:(idx + 1) * D_pet].sum().item())
                    if (t1_score + pet_score) > best_score:
                        best_score = t1_score + pet_score
                        sample_idx = idx

                try:
                    vis_rows = [
                        self._build_raw_recon_panel(model, batch, mae_output, sample_idx, "t1"),
                        self._build_raw_recon_panel(model, batch, mae_output, sample_idx, "pet"),
                    ]
                except Exception as e:
                    self.logger.warning(f"[vis] failed to build raw reconstruction panel: {e}")
                    continue

                vis_ratio = float(ratio)
                vis_sample_idx = sample_idx
                ptids = batch.get("ptid", None)
                if ptids is not None and len(ptids) > sample_idx:
                    vis_ptid = str(ptids[sample_idx])
                break

        if was_training:
            model.train()

        if vis_rows is None:
            self.logger.warning("[vis] could not find a valid T1/PET sample for raw reconstruction visualization.")
            return

        fig, axes = plt.subplots(len(vis_rows), 3, figsize=(10, 6))
        if len(vis_rows) == 1:
            axes = np.expand_dims(axes, axis=0)

        for row_idx, row in enumerate(vis_rows):
            base_vals = np.concatenate([row["target"].ravel(), row["recon"].ravel()])
            vmin = float(np.percentile(base_vals, 1))
            vmax = float(np.percentile(base_vals, 99))
            if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
                vmin = float(base_vals.min())
                vmax = float(base_vals.max() + 1e-6)
            diff_max = float(np.percentile(row["diff"], 99)) if np.any(row["diff"] > 0) else 1e-6

            panels = [
                (row["target"], "Target", "gray", vmin, vmax),
                (row["recon"], "Pred(masked)", "gray", vmin, vmax),
                (row["diff"], "Abs Diff(masked)", "inferno", 0.0, diff_max),
            ]
            for col_idx, (img, title, cmap, pmin, pmax) in enumerate(panels):
                ax = axes[row_idx, col_idx]
                ax.imshow(img, cmap=cmap, vmin=pmin, vmax=pmax)
                ax.set_title(title, fontsize=9)
                ax.axis("off")

            axes[row_idx, 0].set_ylabel(
                f"{row['name']} | slice={row['slice_idx']}\n"
                f"mask={row['masked_ratio']:.2f}  mae={row['masked_mae']:.4f}",
                fontsize=9,
            )

        title = f"Raw reconstruction epoch={epoch}"
        if vis_ptid:
            title += f" | ptid={vis_ptid}"
        if vis_sample_idx is not None:
            title += f" | batch_idx={vis_sample_idx}"
        if vis_ratio is not None:
            title += f" | mask_ratio={vis_ratio:.3f}"
        fig.suptitle(title, fontsize=10)
        plt.tight_layout(rect=(0, 0, 1, 0.96))

        path = os.path.join(vis_dir, f"raw_recon_epoch{epoch:04d}.png")
        fig.savefig(path, dpi=120, bbox_inches="tight")
        if self.writer is not None:
            import torchvision.transforms.functional as TF
            import PIL.Image as PILImage
            img = PILImage.open(path).convert("RGB")
            self.writer.add_image("vis/raw_recon", TF.to_tensor(img), epoch)
        plt.close(fig)
        self.logger.info(f"[vis] raw reconstruction saved -> {path}")

    def _collect_features(self, model, loader, n_samples: int):
        """
        Iterate over the loader and collect projection features + metadata for all hook layers.
        Returned dict:
          t1_feats  : {L: (N, D) tensor}  -- per hook layer
          pet_feats : {L: (N, D) tensor}
          valid_t1  : (N,) bool ndarray
          valid_pet : (N,) bool ndarray
          ptids     : list[str]
          labels    : (N,) int ndarray
        """
        D = 768

        all_t1:  Dict[int, List[torch.Tensor]] = {L: [] for L in self.hook_layers}
        all_pet: Dict[int, List[torch.Tensor]] = {L: [] for L in self.hook_layers}
        all_valid_t1, all_valid_pet = [], []
        all_ptids: List[str] = []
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
                    use_snp = getattr(self, "use_snp", True)
                    M = 2 if not use_snp else 3
                    if not self.use_recon:
                        feats, *_ = model(batch)
                    elif self.recon_branch == "patch":
                        n_t1 = int(model.t1_encoder.vit.pos_embed.size(1) - 1)
                        n_pet = int(model.pet_encoder.vit.pos_embed.size(1) - 1)
                        n_snp = int(batch["snp_input_ids"].size(1)) if use_snp else 0
                        T = n_t1 + n_pet + n_snp
                        no_patch = torch.zeros((B, T, D), dtype=torch.bool, device=self.device)
                        dummy_cls = torch.zeros((B, M, D), dtype=torch.bool, device=self.device)
                        feats, *_ = model(batch, input_mask=dummy_cls,
                                            recon_branch="patch", patch_mask=no_patch)
                    else:
                        dummy_cls = torch.zeros((B, M, D), dtype=torch.bool, device=self.device)
                        feats, *_ = model(batch, input_mask=dummy_cls)
                except Exception as e:
                    self.logger.warning(f"[vis] forward error, skipping: {e}")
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

        return dict(
            t1_feats  = {L: torch.cat(all_t1[L],  dim=0)[:n_samples] for L in self.hook_layers},
            pet_feats = {L: torch.cat(all_pet[L], dim=0)[:n_samples] for L in self.hook_layers},
            valid_t1  = torch.cat(all_valid_t1,  dim=0)[:n_samples].numpy().astype(bool),
            valid_pet = torch.cat(all_valid_pet, dim=0)[:n_samples].numpy().astype(bool),
            labels    = torch.cat(all_labels, dim=0)[:n_samples].numpy(),
            ptids     = all_ptids[:n_samples],
        )

    def visualize_epoch(
        self,
        model,
        loader,
        epoch: int,
        out_dir: str,
        n_samples: int = 300,
    ):
        """
        Called every vis_interval epochs.
        [Direct measurement of SSL training quality]
        1. Retrieval metric  : R@1, R@5, MedR  (T1->PET cross-modal retrieval)
        2. Similarity matrix : T1-PET cosine sim, diagonal vs off-diagonal
        3. t-SNE (modality)  : T1(circle)/PET(triangle) colors, matched-pair connecting lines
        [Additional auxiliary info]
        4. Feature norm      : detect representation collapse
        5. Raw reconstruction: when recon_branch='raw', save target / prediction / diff panels
        """
        try:
            import matplotlib
            matplotlib.use("Agg")
        except ImportError:
            self.logger.warning("[vis] matplotlib not available -- skipping visualization")
            return

        vis_dir = os.path.join(out_dir, "vis")
        os.makedirs(vis_dir, exist_ok=True)

        data = self._collect_features(model, loader, n_samples)
        if data is None:
            return

        t1_feats  = data["t1_feats"]   # {L: (N,D)}
        pet_feats = data["pet_feats"]  # {L: (N,D)}
        valid_t1  = data["valid_t1"]
        valid_pet = data["valid_pet"]
        labels    = data.get("labels", None)
        ptids     = data["ptids"]
        last_L    = self.hook_layers[-1]

        # -- 1. Retrieval metric & Similarity matrix (based on the last layer) --
        full_mask = valid_t1 & valid_pet
        n_full = int(full_mask.sum())
        if n_full >= 4:
            idx_full = np.where(full_mask)[0]
            r1, r5, medr, diag_mean, offdiag_mean = self._compute_retrieval_metrics(
                t1_feats[last_L][idx_full], pet_feats[last_L][idx_full]
            )
            self.logger.info(
                f"[vis] E{epoch:>3d} | retrieval (L{last_L})  "
                f"R@1={r1:.3f}  R@5={r5:.3f}  MedR={medr:.1f}  (N={n_full})"
            )
            if self.writer is not None:
                self.writer.add_scalar("vis/retrieval_R1",        r1,           epoch)
                self.writer.add_scalar("vis/retrieval_R5",        r5,           epoch)
                self.writer.add_scalar("vis/retrieval_MedR",      medr,         epoch)
                self.writer.add_scalar("vis/align_diag_mean",     diag_mean,    epoch)
                self.writer.add_scalar("vis/align_offdiag_mean",  offdiag_mean, epoch)

            self._vis_similarity_matrix(
                t1_feats[last_L][idx_full[:48]], pet_feats[last_L][idx_full[:48]],
                r1, r5, medr, epoch, vis_dir
            )

        # -- 2. t-SNE: each hook layer arranged horizontally --
        self._vis_tsne_modality(
            t1_feats, pet_feats, valid_t1, valid_pet, ptids,
            epoch, vis_dir, labels=labels,
        )

        # -- 3. Feature norm --
        t1_f   = t1_feats[last_L]
        pet_f  = pet_feats[last_L]
        t1_norm  = t1_f[valid_t1].norm(dim=-1).mean().item()  if valid_t1.sum()  > 0 else 0.0
        pet_norm = pet_f[valid_pet].norm(dim=-1).mean().item() if valid_pet.sum() > 0 else 0.0
        self.logger.info(
            f"[vis] E{epoch:>3d} | feat_norm  t1={t1_norm:.3f}  pet={pet_norm:.3f}"
        )
        if self.writer is not None:
            self.writer.add_scalar("vis/t1_feat_norm",  t1_norm,  epoch)
            self.writer.add_scalar("vis/pet_feat_norm", pet_norm, epoch)
            self.writer.flush()

        if self.use_recon and self.recon_branch == "raw":
            self._vis_raw_reconstruction(model, loader, epoch, vis_dir)

        if self.writer is not None:
            self.writer.flush()

    @staticmethod
    def _compute_retrieval_metrics(t1_f: torch.Tensor, pet_f: torch.Tensor):
        """
        Compute T1->PET cross-modal retrieval metrics.
        Input: T1/PET features (N, D) of full-modality samples.
        Returns: R@1, R@5, MedR, diag_mean, offdiag_mean
        """
        t1_n  = torch.nn.functional.normalize(t1_f,  dim=-1)
        pet_n = torch.nn.functional.normalize(pet_f, dim=-1)
        sim   = (t1_n @ pet_n.T).numpy()          # (N, N)
        N     = sim.shape[0]

        ranks = []
        for i in range(N):
            # sort all PETs in descending order for the i-th T1
            order = np.argsort(-sim[i])            # descending
            rank  = int(np.where(order == i)[0][0]) + 1   # 1-based
            ranks.append(rank)

        ranks   = np.array(ranks, dtype=float)
        r1      = float((ranks <= 1).mean())
        r5      = float((ranks <= 5).mean())
        medr    = float(np.median(ranks))

        diag_mean    = float(np.diag(sim).mean())
        offdiag_mean = float((sim.sum() - np.trace(sim)) / max(1, N * (N - 1)))
        return r1, r5, medr, diag_mean, offdiag_mean

    def _vis_similarity_matrix(
        self,
        t1_f: torch.Tensor,
        pet_f: torch.Tensor,
        r1: float,
        r5: float,
        medr: float,
        epoch: int,
        vis_dir: str,
    ):
        """
        T1-PET cosine similarity matrix.
        Diagonal = matched pair. The better training goes, the brighter the diagonal.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            return

        t1_n  = torch.nn.functional.normalize(t1_f,  dim=-1)
        pet_n = torch.nn.functional.normalize(pet_f, dim=-1)
        sim   = (t1_n @ pet_n.T).numpy()
        N     = sim.shape[0]
        diag_mean    = float(np.diag(sim).mean())
        offdiag_mean = float((sim.sum() - np.trace(sim)) / max(1, N * (N - 1)))

        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(sim, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
        plt.colorbar(im, ax=ax)

        # highlight the diagonal
        diag_x = diag_y = np.arange(N)
        ax.scatter(diag_x, diag_y, s=8, c="lime", marker=".", zorder=5, label="matched pair")
        ax.legend(fontsize=7, loc="upper right")

        ax.set_title(
            f"T1–PET cosine sim  epoch={epoch}  N={N}\n"
            f"diag={diag_mean:.3f}  off-diag={offdiag_mean:.3f}  "
            f"R@1={r1:.2f}  R@5={r5:.2f}  MedR={medr:.0f}",
            fontsize=8,
        )
        ax.set_xlabel("PET index"); ax.set_ylabel("T1 index")
        plt.tight_layout()

        path = os.path.join(vis_dir, f"simmat_epoch{epoch:04d}.png")
        fig.savefig(path, dpi=120)
        if self.writer is not None:
            import torchvision.transforms.functional as TF
            import PIL.Image as PILImage
            img = PILImage.open(path).convert("RGB")
            self.writer.add_image("vis/simmat", TF.to_tensor(img), epoch)
        plt.close(fig)
        self.logger.info(f"[vis] sim-matrix saved -> {path}")

    def _vis_tsne_modality(
        self,
        t1_feats: Dict[int, torch.Tensor],
        pet_feats: Dict[int, torch.Tensor],
        valid_t1: np.ndarray,
        valid_pet: np.ndarray,
        ptids: List[str],
        epoch: int,
        vis_dir: str,
        labels: "np.ndarray | None" = None,
        max_lines: int = 40,
    ):
        """
        Arrange each hook layer's t-SNE horizontally in a single image.

        If labels are given and at least 2 classes exist:
          color = class (AD=red, CN=blue),  marker = modality (T1=circle, PET=triangle)
        If labels are absent or there is a single class (SSL-only fallback):
          color = modality (T1=blue, PET=red)

        Gray line: connects a same-subject T1-PET pair (shorter = better alignment)
        """
        try:
            import matplotlib.pyplot as plt
            from sklearn.manifold import TSNE
        except ImportError:
            return

        idx_t1  = np.where(valid_t1)[0]
        idx_pet = np.where(valid_pet)[0]
        if len(idx_t1) < 5 or len(idx_pet) < 5:
            return

        # determine whether classes can be distinguished
        use_class_color = (
            labels is not None
            and len(np.unique(labels[np.concatenate([idx_t1, idx_pet])])) >= 2
        )

        layers = self.hook_layers
        n_layers = len(layers)
        fig, axes = plt.subplots(1, n_layers, figsize=(7 * n_layers, 6))
        if n_layers == 1:
            axes = [axes]

        for ax, L in zip(axes, layers):
            t1_f  = t1_feats[L]
            pet_f = pet_feats[L]

            # build vectors
            vecs, tags, sample_labels, sample_ptids = [], [], [], []
            for i in idx_t1:
                vecs.append(t1_f[i].numpy())
                tags.append(0)  # T1
                sample_labels.append(int(labels[i]) if labels is not None else -1)
                sample_ptids.append(ptids[i])
            t1_count = len(idx_t1)
            for i in idx_pet:
                vecs.append(pet_f[i].numpy())
                tags.append(1)  # PET
                sample_labels.append(int(labels[i]) if labels is not None else -1)
                sample_ptids.append(ptids[i])

            vecs_arr = np.stack(vecs, axis=0)
            tags_arr = np.array(tags)
            labels_arr = np.array(sample_labels)

            if len(vecs_arr) < 10:
                ax.set_title(f"L{L}: insufficient samples")
                continue

            perp = min(30, len(vecs_arr) - 1)
            try:
                vecs_arr = vecs_arr.astype(np.float64)
                if np.any(~np.isfinite(vecs_arr)):
                    vecs_arr = np.nan_to_num(vecs_arr, nan=0.0, posinf=1.0, neginf=-1.0)
                vecs_arr = vecs_arr + np.random.default_rng(42).normal(0, 1e-4, vecs_arr.shape)
                emb = TSNE(
                    n_components=2, perplexity=perp,
                    random_state=42, max_iter=500
                ).fit_transform(vecs_arr)
            except Exception as e:
                self.logger.warning(f"[vis] t-SNE L{L} failed: {e}")
                ax.set_title(f"L{L}: t-SNE failed")
                continue
            if np.any(np.isnan(emb)) or np.any(np.isinf(emb)):
                ax.set_title(f"L{L}: t-SNE NaN (features collapsed)")
                continue

            # matched-pair connecting lines
            ptid_to_t1_emb = {sample_ptids[i]: emb[i] for i in range(t1_count)}
            line_pairs = []
            for j in range(t1_count, len(sample_ptids)):
                pid = sample_ptids[j]
                if pid and pid in ptid_to_t1_emb:
                    line_pairs.append((ptid_to_t1_emb[pid], emb[j]))

            for t1_pt, pet_pt in line_pairs[:max_lines]:
                ax.plot(
                    [t1_pt[0], pet_pt[0]], [t1_pt[1], pet_pt[1]],
                    color="gray", alpha=0.25, linewidth=0.7, zorder=1,
                )

            if use_class_color:
                # color=class, marker=modality
                combos = [
                    (0, 0, "#4C9BE8", "o",  "CN-T1"),
                    (0, 1, "#4C9BE8", "^",  "CN-PET"),
                    (1, 0, "#E84C4C", "o",  "AD-T1"),
                    (1, 1, "#E84C4C", "^",  "AD-PET"),
                ]
                for cls_val, mod_val, color, marker, lbl in combos:
                    sel = (labels_arr == cls_val) & (tags_arr == mod_val)
                    n = sel.sum()
                    if n == 0:
                        continue
                    ax.scatter(
                        emb[sel, 0], emb[sel, 1],
                        c=color, marker=marker, s=25, alpha=0.75,
                        label=f"{lbl} (n={n})",
                        edgecolors="white", linewidths=0.3, zorder=2,
                    )
            else:
                # fallback: color=modality (legacy SSL behavior)
                sel_t1  = tags_arr == 0
                sel_pet = tags_arr == 1
                ax.scatter(
                    emb[sel_t1, 0], emb[sel_t1, 1],
                    c="#4C9BE8", marker="o", s=20, alpha=0.8,
                    label=f"T1 (n={sel_t1.sum()})", edgecolors="none", zorder=2,
                )
                ax.scatter(
                    emb[sel_pet, 0], emb[sel_pet, 1],
                    c="#E84C4C", marker="^", s=20, alpha=0.8,
                    label=f"PET (n={sel_pet.sum()})", edgecolors="none", zorder=2,
                )

            n_lines = min(len(line_pairs), max_lines)
            w = self.contrastive_weights[layers.index(L)]
            ax.set_title(
                f"Layer {L}  (w={w})\n"
                f"{n_lines} matched pairs | shorter=better alignment",
                fontsize=9,
            )
            ax.legend(fontsize=7, loc="best", markerscale=1.2)
            ax.set_xlabel("dim-0"); ax.set_ylabel("dim-1")

        if use_class_color:
            suptitle = (
                f"t-SNE per hook layer  epoch={epoch}\n"
                f"Color: AD=red, CN=blue  |  Marker: T1=●, PET=▲  |  Gray line: same subject"
            )
        else:
            suptitle = (
                f"t-SNE per hook layer  epoch={epoch}\n"
                f"● T1  ▲ PET  — gray line: matched subject pair"
            )
        fig.suptitle(suptitle, fontsize=10, y=1.02)
        plt.tight_layout()

        path = os.path.join(vis_dir, f"tsne_epoch{epoch:04d}.png")
        fig.savefig(path, dpi=120, bbox_inches="tight")
        if self.writer is not None:
            import torchvision.transforms.functional as TF
            import PIL.Image as PILImage
            img = PILImage.open(path).convert("RGB")
            self.writer.add_image("vis/tsne", TF.to_tensor(img), epoch)
        plt.close(fig)
        self.logger.info(f"[vis] t-SNE ({n_layers}layers) saved -> {path}")
