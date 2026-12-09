"""
IMDL Loss Functions

Total loss (Eq. 12):
    L = L_base + α·L_cmc + β·L_lar + γ·L_imrh

Components:
    L_base = L_ce + L_vae_m + L_vae_p                    (Eq. 5)
    L_cmc  = L_cl + L_mse                                (Contrastive + Cross-recon)
    L_lar  = L_lac + L_mar                                (Eq. 10 + Eq. 11)
    L_imrh = L_rh1 + L_rh2                               (Eq. 9)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# VAE Reconstruction + KL Loss (Eq. 5)
# L_vae = MSE(Z, Z_hat) + λ·KL(N(μ,σ²) || N(0,1))
# ============================================================
def vae_loss(z, z_hat, mu, logvar, lambda_kl=0.01):
    recon_loss = F.mse_loss(z_hat, z)
    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + lambda_kl * kl_loss


# ============================================================
# Cross-Modality Contrastive Loss (Eq. 6)
# Positive pairs: shared features of same subject across modalities
# Negative pairs: all other combinations
# ============================================================
def contrastive_loss(f_m, f_p, tau=0.07):
    """
    Args:
        f_m: (B, C, H, W, D) MRI VAE features
        f_p: (B, C, H, W, D) PET VAE features
        tau: temperature parameter
    Returns:
        L_cl: scalar contrastive loss
    """
    B, C = f_m.shape[0], f_m.shape[1]
    half_c = C // 2

    # Split into shared (first C/2) and complementary (last C/2)
    fs_m = F.normalize(f_m[:, :half_c].reshape(B, -1), dim=1)
    fc_m = F.normalize(f_m[:, half_c:].reshape(B, -1), dim=1)
    fs_p = F.normalize(f_p[:, :half_c].reshape(B, -1), dim=1)
    fc_p = F.normalize(f_p[:, half_c:].reshape(B, -1), dim=1)

    # Pool all features: [fs_m, fc_m, fs_p, fc_p] → 4B vectors
    all_feats = torch.cat([fs_m, fc_m, fs_p, fc_p], dim=0)  # (4B, d)

    # Pairwise cosine similarity / tau
    sim = torch.mm(all_feats, all_feats.t()) / tau  # (4B, 4B)

    # For numerical stability
    sim_max, _ = sim.max(dim=1, keepdim=True)
    sim = sim - sim_max.detach()

    # Mask out self-similarity (diagonal)
    mask = ~torch.eye(4 * B, dtype=torch.bool, device=f_m.device)

    # For each subject b:
    #   anchor = fs_m[b] (index b)
    #   positive = fs_p[b] (index 2B + b)
    anchor_idx = torch.arange(B, device=f_m.device)
    positive_idx = anchor_idx + 2 * B

    # Numerator: exp(sim(anchor, positive))
    numerator = sim[anchor_idx, positive_idx]  # (B,)

    # Denominator: sum of exp(sim(anchor, all except self))
    denom = torch.logsumexp(
        sim[:B].masked_fill(~mask[:B], float('-inf')), dim=1
    )  # (B,)

    loss = (-numerator + denom).mean()
    return loss


# ============================================================
# Cross-Modality Reconstruction Loss (Eq. 7)
# Swap shared features across modalities and reconstruct
# L_mse = MSE(VAE_m^d(F_p^s ⊕ F_m^c), Z_m)
#       + MSE(VAE_p^d(F_m^s ⊕ F_p^c), Z_p)
# ============================================================
def cross_reconstruction_loss(f_m, f_p, z_m, z_p, vae_m_decoder, vae_p_decoder):
    """
    Args:
        f_m, f_p: (B, C, H, W, D) VAE features
        z_m, z_p: (B, 64, H, W, D) encoder outputs (reconstruction targets)
        vae_m_decoder, vae_p_decoder: decoder functions
    """
    C = f_m.shape[1]
    half_c = C // 2

    # Swap shared features, keep complementary
    cross_m = torch.cat([f_p[:, :half_c], f_m[:, half_c:]], dim=1)  # F_p^s ⊕ F_m^c
    cross_p = torch.cat([f_m[:, :half_c], f_p[:, half_c:]], dim=1)  # F_m^s ⊕ F_p^c

    z_hat_cross_m = vae_m_decoder(cross_m)
    z_hat_cross_p = vae_p_decoder(cross_p)

    loss = F.mse_loss(z_hat_cross_m, z_m) + F.mse_loss(z_hat_cross_p, z_p)
    return loss


# ============================================================
# Local Attention Alignment Loss (Eq. 10)
# Aligns inter-modality and intra-modality attention weights
# L_lac = MSE(A_mg, A_pg)
#       + Σ_{i,j∈{mm,mp,pm,pp}, i≠j} MSE(A_i, A_j)
# ============================================================
def local_attention_alignment_loss(attn, n_spatial=64):
    """
    Args:
        attn: (B, L, L) attention weights from Transformer
              L = 1 + 2*n_spatial (CLS + MRI tokens + PET tokens)
    """
    N = n_spatial

    # Extract attention sub-matrices
    # Token layout: [CLS(0), MRI(1..N), PET(N+1..2N)]
    A_mm = attn[:, 1:N+1, 1:N+1]         # MRI→MRI
    A_mp = attn[:, 1:N+1, N+1:2*N+1]     # MRI→PET
    A_pm = attn[:, N+1:2*N+1, 1:N+1]     # PET→MRI
    A_pp = attn[:, N+1:2*N+1, N+1:2*N+1] # PET→PET

    # Local-to-global attention
    A_mg = attn[:, 1:N+1, 0]             # MRI→CLS  (B, N)
    A_pg = attn[:, N+1:2*N+1, 0]         # PET→CLS  (B, N)

    # Local-to-global alignment
    loss = F.mse_loss(A_mg, A_pg)

    # Local-to-local alignment: MSE between all pairs of {mm, mp, pm, pp}
    local_maps = [A_mm, A_mp, A_pm, A_pp]
    for i in range(len(local_maps)):
        for j in range(i + 1, len(local_maps)):
            loss = loss + F.mse_loss(local_maps[i], local_maps[j])

    return loss


# ============================================================
# Multi-Instance Attention Rectification Loss (Eq. 11)
# Top-k attention pooling + CE with predicted probability
# ============================================================
def multi_instance_rectification_loss(attn, logits, labels, n_spatial=64,
                                       k=7, has_mri=True, has_pet=True):
    """
    Args:
        attn: (B, L, L) attention weights
        logits: (B, num_classes) classifier output
        labels: (B,) ground truth labels
        k: top-k hyper-parameter
        has_mri, has_pet: modality availability flags
    """
    N = n_spatial
    loss = torch.tensor(0.0, device=attn.device)

    # Use predicted probability as soft target (Eq. 11)
    pred_prob = F.softmax(logits, dim=-1)[:, 1].detach()  # P(positive class)

    if has_mri and has_pet:
        # Both modalities: CLS at 0, MRI at 1..N, PET at N+1..2N
        A_mg = attn[:, 1:N+1, 0]         # (B, N)
        A_pg = attn[:, N+1:2*N+1, 0]     # (B, N)

        topk_m, _ = torch.topk(A_mg, k, dim=-1)
        topk_p, _ = torch.topk(A_pg, k, dim=-1)
        score_m = topk_m.mean(dim=-1).clamp(1e-7, 1 - 1e-7)
        score_p = topk_p.mean(dim=-1).clamp(1e-7, 1 - 1e-7)

        loss = F.binary_cross_entropy(score_m, pred_prob) + \
               F.binary_cross_entropy(score_p, pred_prob)

    elif has_mri:
        # MRI only: CLS at 0, MRI at 1..N
        A_mg = attn[:, 1:N+1, 0]
        topk_m, _ = torch.topk(A_mg, k, dim=-1)
        score_m = topk_m.mean(dim=-1).clamp(1e-7, 1 - 1e-7)
        loss = F.binary_cross_entropy(score_m, pred_prob)

    elif has_pet:
        # PET only: CLS at 0, PET at 1..N
        A_pg = attn[:, 1:N+1, 0]
        topk_p, _ = torch.topk(A_pg, k, dim=-1)
        score_p = topk_p.mean(dim=-1).clamp(1e-7, 1 - 1e-7)
        loss = F.binary_cross_entropy(score_p, pred_prob)

    return loss


# ============================================================
# Representation Harmonization Loss (Eq. 9)
# Adversarial learning with two discriminators
# D_rh^1: distinguish F (multi-modal) vs F̄_m (MRI-only)
# D_rh^2: distinguish F (multi-modal) vs F̄_p (PET-only)
# ============================================================
def representation_harmonization_loss(disc_m, disc_p, cls_feat,
                                       cls_feat_m_only, cls_feat_p_only):
    """
    Args:
        disc_m, disc_p: discriminator modules
        cls_feat: (B, C) fused multi-modal CLS feature (Real)
        cls_feat_m_only: (B, C) MRI-only CLS feature (Fake for disc_m)
        cls_feat_p_only: (B, C) PET-only CLS feature (Fake for disc_p)

    Design:
        Real path:  detach cls_feat → GRL has no effect on encoder
                    Only discriminator weights are updated to recognize "real"
        Fake path:  cls_feat_m/p_only pass through GRL → reversed gradient
                    forces encoder to make single-modal look like multi-modal
    """
    B = cls_feat.shape[0]
    real_label = torch.ones(B, 1, device=cls_feat.device)
    fake_label = torch.zeros(B, 1, device=cls_feat.device)

    # Discriminator 1: F (real, detached) vs F̄_m (fake, with GRL)
    # detach real: only discriminator weights updated, encoder not harmed
    d1_real = disc_m(cls_feat.detach())
    d1_fake = disc_m(cls_feat_m_only)
    L_rh1 = F.binary_cross_entropy(d1_real, real_label) + \
             F.binary_cross_entropy(d1_fake, fake_label)

    # Discriminator 2: F (real, detached) vs F̄_p (fake, with GRL)
    d2_real = disc_p(cls_feat.detach())
    d2_fake = disc_p(cls_feat_p_only)
    L_rh2 = F.binary_cross_entropy(d2_real, real_label) + \
             F.binary_cross_entropy(d2_fake, fake_label)

    return L_rh1 + L_rh2


# ============================================================
# Total Loss Computation (Eq. 12)
# L = L_base + α·L_cmc + β·L_lar + γ·L_imrh
# ============================================================
def compute_total_loss(model, outputs_complete, incomplete_outputs_list,
                       labels_complete, incomplete_labels_list,
                       alpha=1.0, beta=1.0, gamma=1.0,
                       lambda_kl=0.01, tau=0.07, k=7):
    """
    Compute the total IMDL loss.

    Args:
        model: IMDL model
        outputs_complete: dict from model.forward() for complete subjects
        incomplete_outputs_list: list of dicts from model.forward() for
            each incomplete modality group (MRI-only, PET-only)
        labels_complete: (B_c,) labels for complete subjects
        incomplete_labels_list: list of (B_i,) labels matching each group
        alpha, beta, gamma: loss weights (default 1.0 each)
    Returns:
        total_loss: scalar
        loss_dict: dict of individual loss components for logging
    """
    loss_dict = {}
    N = model.n_spatial

    # ===== L_base (Eq. 5) =====
    # Cross-entropy loss on ALL subjects
    all_logits = [outputs_complete['logits']]
    all_labels = [labels_complete]
    for out_i, lab_i in zip(incomplete_outputs_list, incomplete_labels_list):
        all_logits.append(out_i['logits'])
        all_labels.append(lab_i)
    all_logits = torch.cat(all_logits, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    L_ce = F.cross_entropy(all_logits, all_labels)
    loss_dict['L_ce'] = L_ce.item()

    # VAE losses for complete subjects (both modalities)
    L_vae_m = vae_loss(
        outputs_complete['z_m'], outputs_complete['z_hat_m'],
        outputs_complete['mu_m'], outputs_complete['logvar_m'],
        lambda_kl=lambda_kl
    )
    L_vae_p = vae_loss(
        outputs_complete['z_p'], outputs_complete['z_hat_p'],
        outputs_complete['mu_p'], outputs_complete['logvar_p'],
        lambda_kl=lambda_kl
    )

    # VAE losses for incomplete subjects
    for out_i in incomplete_outputs_list:
        if out_i['has_mri']:
            L_vae_m = L_vae_m + vae_loss(
                out_i['z_m'], out_i['z_hat_m'],
                out_i['mu_m'], out_i['logvar_m'],
                lambda_kl=lambda_kl
            )
        if out_i['has_pet']:
            L_vae_p = L_vae_p + vae_loss(
                out_i['z_p'], out_i['z_hat_p'],
                out_i['mu_p'], out_i['logvar_p'],
                lambda_kl=lambda_kl
            )

    loss_dict['L_vae_m'] = L_vae_m.item()
    loss_dict['L_vae_p'] = L_vae_p.item()

    L_base = L_ce + L_vae_m + L_vae_p

    # ===== L_cmc (Cross-Modality Contrastive Learning) =====
    # Only for complete subjects
    L_cl = contrastive_loss(
        outputs_complete['f_m'], outputs_complete['f_p'], tau=tau
    )
    L_mse_cross = cross_reconstruction_loss(
        outputs_complete['f_m'], outputs_complete['f_p'],
        outputs_complete['z_m'], outputs_complete['z_p'],
        model.vae_m.decode, model.vae_p.decode
    )
    L_cmc = L_cl + L_mse_cross
    loss_dict['L_cl'] = L_cl.item()
    loss_dict['L_mse_cross'] = L_mse_cross.item()

    # ===== L_lar (Local Attention Rectification) =====
    # LAC: only for complete subjects
    L_lac = local_attention_alignment_loss(
        outputs_complete['attn'], n_spatial=N
    )
    loss_dict['L_lac'] = L_lac.item()

    # MAR: for all subjects
    L_mar = multi_instance_rectification_loss(
        outputs_complete['attn'], outputs_complete['logits'],
        labels_complete, n_spatial=N, k=k,
        has_mri=True, has_pet=True
    )
    for out_i, lab_i in zip(incomplete_outputs_list, incomplete_labels_list):
        L_mar = L_mar + multi_instance_rectification_loss(
            out_i['attn'], out_i['logits'],
            lab_i, n_spatial=N, k=k,
            has_mri=out_i['has_mri'],
            has_pet=out_i['has_pet']
        )
    loss_dict['L_mar'] = L_mar.item()

    L_lar = L_lac + L_mar

    # ===== L_imrh (Representation Harmonization) =====
    # Only for complete subjects
    L_imrh = representation_harmonization_loss(
        model.disc_m, model.disc_p,
        outputs_complete['cls_feat'],
        outputs_complete['cls_feat_m_only'],
        outputs_complete['cls_feat_p_only']
    )
    loss_dict['L_imrh'] = L_imrh.item()

    # ===== Total Loss (Eq. 12) =====
    total_loss = L_base + alpha * L_cmc + beta * L_lar + gamma * L_imrh
    loss_dict['total'] = total_loss.item()

    return total_loss, loss_dict
