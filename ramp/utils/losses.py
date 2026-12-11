# ramp/utils/losses.py
# -*- coding: utf-8 -*-

from typing import Dict, Tuple

import torch
import torch.nn.functional as F


def modality_identity_supcon_loss(
    feats_by_mod: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    temperature: float = 0.07,
) -> torch.Tensor:
    """
    Inter-modal consistency loss (same modality → positive).

    SupCon where the "class label" is **modality identity**: within a batch, all
    features from the same modality are positives, features from different
    modalities are negatives.  Complements the existing cross-modal InfoNCE
    which uses subject identity instead.

    Args:
        feats_by_mod: ordered dict {modality_name: (z, valid)} where
            z     : (B, D) — projection features (L2-normalized recommended)
            valid : (B,) bool — True if sample is non-missing in that modality
        temperature: softmax temperature

    Returns:
        scalar loss. 0 (grad-safe) if < 2 modalities or no valid positives.
    """
    all_feats, all_mod_ids = [], []
    for mod_id, (_, (z, valid)) in enumerate(feats_by_mod.items()):
        idx = torch.where(valid)[0]
        if idx.numel() == 0:
            continue
        all_feats.append(z[idx])
        all_mod_ids.append(torch.full((idx.numel(),), mod_id,
                                       dtype=torch.long, device=z.device))
    if len(all_feats) < 2:
        return sum(z.sum() for _, (z, _) in feats_by_mod.items()) * 0.0
    feats = torch.cat(all_feats, dim=0)                        # (N, D)
    mod_ids = torch.cat(all_mod_ids, dim=0)                     # (N,)
    N = feats.size(0)
    if N < 2:
        return feats.sum() * 0.0

    # similarity (T^-1 scaled); subtract row-max for numerical stability
    sim = (feats @ feats.T) / temperature                       # (N, N)
    sim = sim - sim.max(dim=1, keepdim=True).values.detach()

    self_mask = torch.eye(N, device=feats.device, dtype=torch.bool)
    # positives: same modality, excluding self
    pos_mask = (mod_ids.unsqueeze(0) == mod_ids.unsqueeze(1)) & ~self_mask

    # denominator: all non-self pairs
    exp_sim = torch.exp(sim).masked_fill(self_mask, 0.0)
    log_denom = torch.log(exp_sim.sum(dim=1) + 1e-12)           # (N,)
    log_prob = sim - log_denom.unsqueeze(1)                    # (N, N)

    pos_count = pos_mask.sum(dim=1)                             # (N,)
    has_pos = pos_count > 0
    if not has_pos.any():
        return feats.sum() * 0.0

    per_anchor = -(log_prob * pos_mask.float()).sum(dim=1) \
                 / pos_count.clamp(min=1).float()
    return per_anchor[has_pos].mean()


def info_nce_loss(z_a: torch.Tensor, z_b: torch.Tensor, temperature: float = 0.07):
    logits = (z_a @ z_b.t()) / temperature
    labels = torch.arange(z_a.size(0), device=z_a.device)
    loss_a2b = F.cross_entropy(logits, labels)
    loss_b2a = F.cross_entropy(logits.t(), labels)
    return 0.5 * (loss_a2b + loss_b2a)

def masked_info_nce_loss(z_a: torch.Tensor, z_b: torch.Tensor, valid: torch.Tensor, temperature: float = 0.07):
    """
    valid: (B,) bool
      - include only True samples in the loss
      - used to exclude pairs that have a real missing modality
    """
    idx = torch.where(valid)[0]
    if idx.numel() < 2:
        # if there are too few samples, set loss to 0 (prevents training instability)
        # keep grad_fn: returning a detached 0 breaks backward under --no-recon
        return (z_a.sum() + z_b.sum()) * 0.0

    za = z_a[idx]
    zb = z_b[idx]
    return info_nce_loss(za, zb, temperature=temperature)

def asymmetric_info_nce_loss(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    valid_a: torch.Tensor,
    valid_b: torch.Tensor,
    temperature: float = 0.07,
):
    """
    Positive: valid_a & valid_b (same-subject pairs)
    Negative pool: all of valid_a / all of valid_b (including partial-modal)

    T1->PET direction: z_a_pos @ z_b_all  shape (N_pos, N_b)
    PET->T1 direction: z_b_pos @ z_a_all  shape (N_pos, N_a)

    During warmup, when the batch only has full-modal samples, this behaves the same as plain symmetric InfoNCE.
    Post-warmup, partial-modal samples serve as extra negatives, increasing N.
    """
    valid_pos = valid_a & valid_b
    pos_idx = torch.where(valid_pos)[0]
    if pos_idx.numel() < 1:
        # keep grad_fn: returning a detached 0 breaks backward under --no-recon
        return (z_a.sum() + z_b.sum()) * 0.0

    a_idx = torch.where(valid_a)[0]   # all available A (sorted)
    b_idx = torch.where(valid_b)[0]   # all available B (sorted)

    z_a_pos = z_a[pos_idx]   # (N_pos, D)
    z_b_pos = z_b[pos_idx]   # (N_pos, D)
    z_a_all = z_a[a_idx]     # (N_a, D)
    z_b_all = z_b[b_idx]     # (N_b, D)

    # since pos_idx is guaranteed to be a subset of a_idx and b_idx, searchsorted returns the exact position
    labels_a2b = torch.searchsorted(b_idx.contiguous(), pos_idx.contiguous())  # (N_pos,)
    labels_b2a = torch.searchsorted(a_idx.contiguous(), pos_idx.contiguous())  # (N_pos,)

    logits_a2b = (z_a_pos @ z_b_all.t()) / temperature  # (N_pos, N_b)
    logits_b2a = (z_b_pos @ z_a_all.t()) / temperature  # (N_pos, N_a)

    loss_a2b = F.cross_entropy(logits_a2b, labels_a2b)
    loss_b2a = F.cross_entropy(logits_b2a, labels_b2a)

    return 0.5 * (loss_a2b + loss_b2a)


def orthogonality_loss(common: torch.Tensor, specific: torch.Tensor,
                       valid: torch.Tensor = None, eps: float = 1e-6) -> torch.Tensor:
    """
    Cosine^2 orthogonality regularizer between common and specific representations
    within a single modality.

      L = mean_batch [ ( <c, s> / (||c|| * ||s||) )^2 ]

    Args:
        common:   (B, Dc)
        specific: (B, Ds)
                  Dc == Ds is not required -- internally zero-pads to max(Dc, Ds) before the dot product.
                  (this suppresses per-component correlation even when the two subspaces have different dims.)
        valid:    (B,) bool -- include only True samples in the loss
    """
    if valid is not None:
        idx = torch.where(valid)[0]
        if idx.numel() == 0:
            return (common.sum() + specific.sum()) * 0.0
        common = common[idx]
        specific = specific[idx]

    if common.size(-1) != specific.size(-1):
        m = max(common.size(-1), specific.size(-1))
        if common.size(-1) < m:
            common = F.pad(common, (0, m - common.size(-1)))
        if specific.size(-1) < m:
            specific = F.pad(specific, (0, m - specific.size(-1)))

    c = F.normalize(common, dim=-1, eps=eps)
    s = F.normalize(specific, dim=-1, eps=eps)
    cos = (c * s).sum(dim=-1)  # (B,)
    return (cos ** 2).mean()


def mse_recon_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor):
    """
    pred/target: (B,3,D)
    mask:        (B,3,D) include only True positions in the loss
    """
    diff = (pred - target) ** 2  # (B,3,D)
    diff = diff.mean(dim=-1)     # (B,3)
    # reduced (B,3,D) -> (B,3), so collapse mask to (B,3) as well
    mask_token = mask.any(dim=-1)  # include a token if any element within it is masked (simplification)
    diff = diff * mask_token.float()
    denom = mask_token.float().sum().clamp(min=1.0)
    return diff.sum() / denom
