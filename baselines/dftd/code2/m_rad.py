"""
M_RAD: Region-Aware Disentanglement Module
Paper Section III.B

Architecture (per modality):
- Base encoder F (3 conv layers): extracts intermediate feature map m
- Head extractor H_c (2 conv layers): inter-modality relevant representation c
- Head extractor H_s (2 conv layers): intra-modality specific representation s
- Region splitting: m → 4×4×4 = 64 regions with learnable weights ω

Discriminators:
- S_c (MI maximization): cross-modal, c ↔ regions of other modality
- S_s (MI maximization): same-modal, f ↔ regions of same modality
- D_s (MI minimization): adversarial, forces independence between c and s
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─── Building blocks ─────────────────────────────────────────────────────────

class ConvBlock(nn.Module):
    """Conv3d + InstanceNorm + ReLU + MaxPool (paper: 5 such blocks per encoder)."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(3, stride=2, padding=1),
        )

    def forward(self, x):
        return self.block(x)


class BaseEncoder(nn.Module):
    """F^a or F^b: first 3 conv layers → intermediate feature map m.
    Paper: channels 16, 32, 64.  For 128³ input → output 16³ × 64.
    """
    def __init__(self, in_channels=1):
        super().__init__()
        self.net = nn.Sequential(
            ConvBlock(in_channels, 16),   # 128 → 64
            ConvBlock(16, 32),            # 64  → 32
            ConvBlock(32, 64),            # 32  → 16
        )

    def forward(self, x):
        return self.net(x)


class HeadExtractor(nn.Module):
    """H_c or H_s: last 2 conv layers + FC → representation vector.
    Paper: channels 64, 64.  Input 16³ × 64 → 4³ × 64 → FC → repr_dim.
    """
    def __init__(self, repr_dim=256):
        super().__init__()
        self.conv = nn.Sequential(
            ConvBlock(64, 64),   # 16 → 8
            ConvBlock(64, 64),   # 8  → 4
        )
        self.fc = nn.Linear(64 * 4 * 4 * 4, repr_dim)

    def forward(self, m):
        x = self.conv(m)
        return self.fc(x.view(x.size(0), -1))


class Discriminator(nn.Module):
    """3-FC discriminator (paper: 256, 64, 1). Used for S_c, S_s, D_s."""
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(True),
            nn.Linear(256, 64),
            nn.ReLU(True),
            nn.Linear(64, 1),
        )

    def forward(self, x1, x2):
        return self.net(torch.cat([x1, x2], dim=-1))


# ─── M_RAD module ────────────────────────────────────────────────────────────

class M_RAD(nn.Module):
    C_DIM = 256        # inter-modality relevant representation dim
    S_DIM = 256        # intra-modality specific representation dim
    R_DIM = 64         # region feature dim (= base encoder output channels)
    N_REGIONS = 4      # split each spatial axis into 4 → 4³ = 64 regions

    def __init__(self):
        super().__init__()
        c, s, r = self.C_DIM, self.S_DIM, self.R_DIM
        f = c + s
        N = self.N_REGIONS ** 3

        # Encoders (separate weights per modality, shared architecture)
        self.F_a = BaseEncoder()
        self.F_b = BaseEncoder()
        self.H_a_c = HeadExtractor(c)
        self.H_a_s = HeadExtractor(s)
        self.H_b_c = HeadExtractor(c)
        self.H_b_s = HeadExtractor(s)

        # Learnable region weights (Eq. 3, 7)
        self.omega_a = nn.Parameter(torch.ones(N))
        self.omega_b = nn.Parameter(torch.ones(N))

        # MI discriminators – inter-modality relevant (Eq. 4-6)
        self.S_a_c = Discriminator(c + r)   # MI(c_a, r_b)
        self.S_b_c = Discriminator(c + r)   # MI(c_b, r_a)

        # MI discriminators – intra-modality specific (Eq. 7-9)
        self.S_a_s = Discriminator(f + r)   # MI(f_a, r_a)
        self.S_b_s = Discriminator(f + r)   # MI(f_b, r_b)

        # Adversarial discriminators (Eq. 12-13)
        self.D_a_s = Discriminator(c + s)   # distinguish p(c_a)p(s_a) from p(c_a,s_a)
        self.D_b_s = Discriminator(c + s)   # distinguish p(c_b)p(s_b) from p(c_b,s_b)

    # ── helpers ───────────────────────────────────────────────────────────

    def extract_regions(self, m):
        """Split feature map m into N³ non-overlapping regions, avg-pool each.
        m: [B, C, H, W, D] → returns [B, N³, C]
        """
        B, C, H, W, D = m.shape
        n = self.N_REGIONS
        rh, rw, rd = H // n, W // n, D // n
        # reshape into grid then avg-pool
        # m → [B, C, n, rh, n, rw, n, rd]
        m = m.view(B, C, n, rh, n, rw, n, rd)
        m = m.permute(0, 2, 4, 6, 1, 3, 5, 7)          # [B, n, n, n, C, rh, rw, rd]
        m = m.reshape(B, n * n * n, C, rh, rw, rd)       # [B, N, C, rh, rw, rd]
        regions = m.mean(dim=[3, 4, 5])                   # [B, N, C]
        return regions

    # ── forward ───────────────────────────────────────────────────────────

    def forward(self, x_a, x_b=None):
        """
        Returns dict of intermediate tensors needed for loss computation.
        If x_b is None, only modality-a features are returned (for incomplete data).
        """
        m_a = self.F_a(x_a)
        c_a = self.H_a_c(m_a)
        s_a = self.H_a_s(m_a)
        f_a = torch.cat([c_a, s_a], dim=1)
        r_a = self.extract_regions(m_a)

        out = dict(c_a=c_a, s_a=s_a, f_a=f_a, r_a=r_a)

        if x_b is not None:
            m_b = self.F_b(x_b)
            c_b = self.H_b_c(m_b)
            s_b = self.H_b_s(m_b)
            f_b = torch.cat([c_b, s_b], dim=1)
            r_b = self.extract_regions(m_b)
            out.update(c_b=c_b, s_b=s_b, f_b=f_b, r_b=r_b)

        return out
