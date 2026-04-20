# adclip/utils/losses.py
# -*- coding: utf-8 -*-

import torch
import torch.nn.functional as F

def info_nce_loss(z_a: torch.Tensor, z_b: torch.Tensor, temperature: float = 0.07):
    logits = (z_a @ z_b.t()) / temperature
    labels = torch.arange(z_a.size(0), device=z_a.device)
    loss_a2b = F.cross_entropy(logits, labels)
    loss_b2a = F.cross_entropy(logits.t(), labels)
    return 0.5 * (loss_a2b + loss_b2a)

def masked_info_nce_loss(z_a: torch.Tensor, z_b: torch.Tensor, valid: torch.Tensor, temperature: float = 0.07):
    """
    valid: (B,) bool
      - True인 샘플만 loss에 포함
      - real missing이 있는 pair는 제외하기 위해 사용
    """
    idx = torch.where(valid)[0]
    if idx.numel() < 2:
        # 샘플이 너무 적으면 loss를 0으로(학습 불안정 방지)
        # grad_fn 유지: detached 0을 반환하면 --no-recon 시 backward 불가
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
    Positive: valid_a & valid_b (동일 subject 쌍)
    Negative pool: valid_a 전체 / valid_b 전체 (partial-modal 포함)

    T1→PET 방향: z_a_pos @ z_b_all  shape (N_pos, N_b)
    PET→T1 방향: z_b_pos @ z_a_all  shape (N_pos, N_a)

    warmup 중 배치가 full-modal만 남아있을 때는 일반 symmetric InfoNCE와 동일하게 동작.
    post-warmup에서 partial-modal 샘플이 추가 negative로 활용되어 N이 커짐.
    """
    valid_pos = valid_a & valid_b
    pos_idx = torch.where(valid_pos)[0]
    if pos_idx.numel() < 1:
        # grad_fn 유지: detached 0을 반환하면 --no-recon 시 backward 불가
        return (z_a.sum() + z_b.sum()) * 0.0

    a_idx = torch.where(valid_a)[0]   # all available A (sorted)
    b_idx = torch.where(valid_b)[0]   # all available B (sorted)

    z_a_pos = z_a[pos_idx]   # (N_pos, D)
    z_b_pos = z_b[pos_idx]   # (N_pos, D)
    z_a_all = z_a[a_idx]     # (N_a, D)
    z_b_all = z_b[b_idx]     # (N_b, D)

    # pos_idx ⊆ a_idx, b_idx 가 보장되므로 searchsorted가 정확한 위치를 반환
    labels_a2b = torch.searchsorted(b_idx.contiguous(), pos_idx.contiguous())  # (N_pos,)
    labels_b2a = torch.searchsorted(a_idx.contiguous(), pos_idx.contiguous())  # (N_pos,)

    logits_a2b = (z_a_pos @ z_b_all.t()) / temperature  # (N_pos, N_b)
    logits_b2a = (z_b_pos @ z_a_all.t()) / temperature  # (N_pos, N_a)

    loss_a2b = F.cross_entropy(logits_a2b, labels_a2b)
    loss_b2a = F.cross_entropy(logits_b2a, labels_b2a)

    return 0.5 * (loss_a2b + loss_b2a)


def mse_recon_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor):
    """
    pred/target: (B,3,D)
    mask:        (B,3,D) True인 위치만 loss 포함
    """
    diff = (pred - target) ** 2  # (B,3,D)
    diff = diff.mean(dim=-1)     # (B,3)
    # (B,3,D) -> (B,3)로 줄였으니 mask도 (B,3)로 맞춰 사용
    mask_token = mask.any(dim=-1)  # 토큰 내 하나라도 masked이면 포함(단순화)
    diff = diff * mask_token.float()
    denom = mask_token.float().sum().clamp(min=1.0)
    return diff.sum() / denom
