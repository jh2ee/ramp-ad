"""
IMDL: Incomplete Multi-modal Disentanglement Learning
for Alzheimer's Disease Diagnosis (TMI-2025)

Model components: Encoder, VAE, Transformer, Classifier, Discriminator, IMDL
Input: 128×128×128 3D neuroimages (MRI and/or PET)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function


# ============================================================
# Gradient Reverse Layer (for adversarial representation harmonization)
# ============================================================
class GradientReverseFunction(Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_ * grad_output, None


class GradientReverseLayer(nn.Module):
    def __init__(self, lambda_=1.0):
        super().__init__()
        self.lambda_ = lambda_

    def forward(self, x):
        return GradientReverseFunction.apply(x, self.lambda_)


# ============================================================
# 3D CNN Encoder (10 conv layers, kernel 3×3×3)
# Channels: 16, 16, 32, 32, 32, 32, 64, 64, 64, 64
# MaxPool(2) after every 2 conv layers → 5 poolings
# Input: B×1×128×128×128 → Output: B×64×4×4×4
# ============================================================
class Encoder(nn.Module):
    def __init__(self, in_channels=1):
        super().__init__()
        channels = [16, 16, 32, 32, 32, 32, 64, 64, 64, 64]
        layers = []
        prev_ch = in_channels
        for i, ch in enumerate(channels):
            layers.append(nn.Conv3d(prev_ch, ch, kernel_size=3, padding=1))
            layers.append(nn.BatchNorm3d(ch))
            layers.append(nn.ReLU(inplace=True))
            if (i + 1) % 2 == 0:
                layers.append(nn.MaxPool3d(kernel_size=2, stride=2))
            prev_ch = ch
        self.encoder = nn.Sequential(*layers)

    def forward(self, x):
        return self.encoder(x)


# ============================================================
# Tiny Variational Autoencoder (1×1×1 conv-based)
# Extracts compact features F from Z, splits into shared/complementary
# Input: B×64×4×4×4 → Output: F (B×C×4×4×4), Z_hat, mu, logvar
# ============================================================
class VAE(nn.Module):
    def __init__(self, in_channels=64, latent_channels=64):
        super().__init__()
        # Encoder
        self.enc = nn.Sequential(
            nn.Conv3d(in_channels, latent_channels, kernel_size=1),
            nn.ReLU(inplace=True),
        )
        self.fc_mu = nn.Conv3d(latent_channels, latent_channels, kernel_size=1)
        self.fc_logvar = nn.Conv3d(latent_channels, latent_channels, kernel_size=1)

        # Decoder
        self.dec = nn.Sequential(
            nn.Conv3d(latent_channels, latent_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(latent_channels, in_channels, kernel_size=1),
        )

    def encode(self, x):
        h = self.enc(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def decode(self, z):
        return self.dec(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z)
        return z, x_hat, mu, logvar


# ============================================================
# 1-Layer Transformer Block (Pre-LN variant)
# Learnable CLS token + positional embedding
# Eq. 3: F'=F_in+PE, F''=MHA(LN(F'))+F', F_out=MLP(LN(F''))+F''
# ============================================================
class TransformerBlock(nn.Module):
    def __init__(self, embed_dim=64, num_heads=8, mlp_dim=256, n_spatial=64):
        super().__init__()
        self.n_spatial = n_spatial
        max_tokens = 1 + 2 * n_spatial  # CLS + MRI tokens + PET tokens

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, max_tokens, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.norm1 = nn.LayerNorm(embed_dim)
        self.mha = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, embed_dim),
        )

    def forward(self, tokens, pos_indices):
        """
        Args:
            tokens: (B, N, C) modality tokens (N varies by available modalities)
            pos_indices: list of int, position indices for PE selection
        Returns:
            f_out: (B, N+1, C) output features (CLS at index 0)
            attn_weights: (B, N+1, N+1) attention matrix (averaged over heads)
        """
        B = tokens.shape[0]
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, tokens], dim=1)  # B × (N+1) × C

        # Positional embedding (Eq. 3, step 1)
        pe = self.pos_embed[:, pos_indices, :]
        x = x + pe

        # Pre-LN Transformer (Eq. 3, steps 2-4)
        residual = x
        x_ln = self.norm1(x)
        attn_out, attn_weights = self.mha(
            x_ln, x_ln, x_ln, need_weights=True, average_attn_weights=True
        )
        x = residual + attn_out

        residual = x
        x_ln = self.norm2(x)
        x = residual + self.mlp(x_ln)

        return x, attn_weights


# ============================================================
# Classifier: 2 FC layers (C → 64 → num_classes)  [Eq. 4]
# ============================================================
class Classifier(nn.Module):
    def __init__(self, in_dim=64, hidden_dim=64, num_classes=2):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.fc(x)


# ============================================================
# Discriminator: GRL + 2 FC layers (C → 128 → 1)  [Eq. 9]
# For incomplete multi-modal representation harmonization (IMRH)
# ============================================================
class Discriminator(nn.Module):
    def __init__(self, in_dim=64, hidden_dim=128, grl_lambda=0.1):
        super().__init__()
        self.grl = GradientReverseLayer(lambda_=grl_lambda)
        self.fc = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x = self.grl(x)
        return self.fc(x)


# ============================================================
# IMDL: Full Model
# ============================================================
class IMDL(nn.Module):
    """
    Incomplete Multi-modal Disentanglement Learning (IMDL).

    Architecture:
        - Two CNN encoders (E_m, E_p) for MRI and PET
        - Two tiny VAEs (VAE_m, VAE_p) for feature disentanglement
        - 1-layer Transformer for adaptive multi-modal fusion
        - Classifier for AD diagnosis
        - Two discriminators for representation harmonization

    Input: 128×128×128 3D neuroimages
    Spatial tokens per modality: 4×4×4 = 64
    """

    def __init__(self, embed_dim=64, num_heads=8, mlp_dim=256, num_classes=2):
        super().__init__()
        self.n_spatial = 64  # 4×4×4
        self.embed_dim = embed_dim

        # Modality-specific CNN encoders (Eq. 1)
        self.encoder_m = Encoder(in_channels=1)
        self.encoder_p = Encoder(in_channels=1)

        # Modality-wise VAEs (Eq. 1)
        self.vae_m = VAE(in_channels=64, latent_channels=embed_dim)
        self.vae_p = VAE(in_channels=64, latent_channels=embed_dim)

        # 1-layer Transformer (Eq. 2-3)
        self.transformer = TransformerBlock(
            embed_dim=embed_dim,
            num_heads=num_heads,
            mlp_dim=mlp_dim,
            n_spatial=self.n_spatial,
        )

        # Classifier (Eq. 4)
        self.classifier = Classifier(
            in_dim=embed_dim, hidden_dim=64, num_classes=num_classes
        )

        # Discriminators for IMRH (Eq. 9)
        # grl_lambda=0.1: small λ prevents adversarial gradient explosion
        self.disc_m = Discriminator(in_dim=embed_dim, hidden_dim=128, grl_lambda=0.1)
        self.disc_p = Discriminator(in_dim=embed_dim, hidden_dim=128, grl_lambda=0.1)

    def _get_pos_indices(self, has_mri, has_pet):
        """Compute positional embedding indices based on available modalities.

        Position layout: [CLS(0), MRI(1..N), PET(N+1..2N)]
        """
        N = self.n_spatial
        indices = [0]  # CLS always at position 0
        if has_mri:
            indices += list(range(1, N + 1))
        if has_pet:
            indices += list(range(N + 1, 2 * N + 1))
        return indices

    def encode_modalities(self, mri=None, pet=None):
        """Encode available modalities through CNN + VAE (Eq. 1)."""
        results = {}
        if mri is not None:
            z_m = self.encoder_m(mri)
            f_m, z_hat_m, mu_m, logvar_m = self.vae_m(z_m)
            results['z_m'] = z_m
            results['f_m'] = f_m          # B×C×4×4×4
            results['z_hat_m'] = z_hat_m
            results['mu_m'] = mu_m
            results['logvar_m'] = logvar_m
        if pet is not None:
            z_p = self.encoder_p(pet)
            f_p, z_hat_p, mu_p, logvar_p = self.vae_p(z_p)
            results['z_p'] = z_p
            results['f_p'] = f_p          # B×C×4×4×4
            results['z_hat_p'] = z_hat_p
            results['mu_p'] = mu_p
            results['logvar_p'] = logvar_p
        return results

    def fuse_and_classify(self, f_m=None, f_p=None):
        """Fuse features via Transformer and classify (Eq. 2-4).

        Args:
            f_m: (B, C, 4, 4, 4) MRI VAE features or None
            f_p: (B, C, 4, 4, 4) PET VAE features or None

        Returns:
            cls_feat: (B, C) classification token
            logits: (B, num_classes) classification logits
            attn: (B, L, L) attention weights
        """
        has_mri = f_m is not None
        has_pet = f_p is not None

        # Reshape to tokens: B×C×4×4×4 → B×64×C
        token_list = []
        if has_mri:
            token_list.append(f_m.flatten(2).permute(0, 2, 1))
        if has_pet:
            token_list.append(f_p.flatten(2).permute(0, 2, 1))
        tokens = torch.cat(token_list, dim=1)

        pos_indices = self._get_pos_indices(has_mri, has_pet)

        f_out, attn = self.transformer(tokens, pos_indices)
        cls_feat = f_out[:, 0, :]
        logits = self.classifier(cls_feat)

        return cls_feat, logits, attn

    def forward(self, mri=None, pet=None):
        """Full forward pass.

        Args:
            mri: (B, 1, 128, 128, 128) or None
            pet: (B, 1, 128, 128, 128) or None

        Returns:
            dict with all intermediate outputs needed for loss computation
        """
        assert mri is not None or pet is not None, \
            "At least one modality must be provided"

        has_mri = mri is not None
        has_pet = pet is not None

        # Step 1: Encode (Eq. 1)
        enc_results = self.encode_modalities(mri, pet)

        f_m = enc_results.get('f_m', None)
        f_p = enc_results.get('f_p', None)

        # Step 2: Fuse and classify (Eq. 2-4)
        cls_feat, logits, attn = self.fuse_and_classify(f_m, f_p)

        outputs = {
            'logits': logits,
            'cls_feat': cls_feat,
            'attn': attn,
            'has_mri': has_mri,
            'has_pet': has_pet,
        }
        outputs.update(enc_results)

        # Step 3: For IMRH - compute single-modal representations (Eq. 8)
        # Only for complete multi-modal subjects during training
        if has_mri and has_pet and self.training:
            cls_feat_m_only, _, _ = self.fuse_and_classify(f_m=f_m, f_p=None)
            cls_feat_p_only, _, _ = self.fuse_and_classify(f_m=None, f_p=f_p)
            outputs['cls_feat_m_only'] = cls_feat_m_only  # F̄_m
            outputs['cls_feat_p_only'] = cls_feat_p_only  # F̄_p

        return outputs
