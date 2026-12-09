"""
Extended modality encoders for the multimodal (MRI + PET + SNP) 3MT.

These complement the paper-faithful encoders in `embeddings.py`/`image_encoder.py`
so that 3MT can be driven by the user's own pretrained models:

  - BiomedCLIPImageEmbedding : wraps the user's BioMedCLIPViT2D (2D ViT trunk)
                               and turns a 3D volume into a single out_dim vector.
  - FeatureVectorEmbedding   : projects a *precomputed* feature vector (e.g. the
                               1200-D SNPBERT gene feature) into an out_dim vector.

Both end with an MDrop so they slot directly into a CMT exactly like the paper's
Categorical / Ordinal / Image embeddings (Section 3.2).

Why precomputed SNP features?  SNPBERT depends on an old DNABERT fork of
`transformers` (with `diploidTokenizer`), which cannot share a Python process
with BioMedCLIP's modern `transformers`/`open_clip`.  So the SNP branch consumes
features produced offline by `snp/extract_snp_features.py` (run in the DNABERT
env).  This mirrors how 3MT itself treats every modality: encode → embedding →
inject.
"""
from __future__ import annotations

import importlib.util
import os
from typing import Optional

import torch
import torch.nn as nn

from .mdrop import MDrop


# ─────────────────────────────────────────────────────────────────────────────
# BiomedCLIP 2D image embedding
# ─────────────────────────────────────────────────────────────────────────────

def _load_biomedclip_class(biomedclip_repo: Optional[str] = None):
    """
    Import BioMedCLIPViT2D from the user's biomedclip project WITHOUT triggering
    its package __init__ (which imports unrelated, heavy modules).

    Args:
        biomedclip_repo: path to the `biomedclip` project root.  If None, tries
                         the sibling directory next to the 3MT project.
    """
    if biomedclip_repo is None:
        # 3MT/models/encoders_ext.py → repo root is two levels up, biomedclip sibling
        here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        biomedclip_repo = os.path.join(here, "biomedclip")

    enc_path = os.path.join(biomedclip_repo, "models", "biomedclip_encoder_2d.py")
    if not os.path.exists(enc_path):
        raise FileNotFoundError(
            f"Could not find biomedclip_encoder_2d.py at {enc_path}. "
            f"Pass biomedclip_repo=<path to biomedclip project>."
        )
    spec = importlib.util.spec_from_file_location("biomedclip_encoder_2d_ext", enc_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.BioMedCLIPViT2D


class BiomedCLIPImageEmbedding(nn.Module):
    """
    Embed a 3D medical volume into an `out_dim` vector using the user's
    BioMedCLIPViT2D trunk.

    Pipeline:
        (B, 1|3, D, H, W)
          → BioMedCLIPViT2D trunk over D slices  → CLS per slice (B*D, embed_dim)
          → average over D                        → (B, embed_dim=768)
          → Linear(embed_dim → out_dim)           → (B, out_dim=512)
          → MDrop                                 → (B, out_dim)

    Args:
        out_dim:        3MT latent dim (paper: 512)
        image_size:     slice size fed to the ViT (default 128)
        in_channels:    channels of the incoming volume (1 for grayscale MRI/PET).
                        BioMedCLIP's patch_embed expects 3 channels, so grayscale
                        input is replicated to 3 internally.
        lora_tuning:    enable LoRA on the trunk (Q,V) — same as the user's setup
        load_path:      optional checkpoint for the trunk (the user's finetuned
                        BioMedCLIP weights)
        freeze_trunk:   if True, freeze the ViT trunk (linear-probe style) so only
                        the projection / 3MT head train
        p_mdrop:        modality dropout probability (paper: 0.5)
        biomedclip_repo: path to the biomedclip project (auto-detected if None)
    """

    def __init__(
        self,
        out_dim: int = 512,
        image_size: int = 128,
        in_channels: int = 1,
        lora_tuning: bool = False,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        load_path: Optional[str] = None,
        freeze_trunk: bool = False,
        p_mdrop: float = 0.5,
        model_name: str = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
        biomedclip_repo: Optional[str] = None,
    ):
        super().__init__()
        self.in_channels = in_channels

        BioMedCLIPViT2D = _load_biomedclip_class(biomedclip_repo)

        # num_classes is irrelevant here (we use return_features); keep it small.
        self.backbone = BioMedCLIPViT2D(
            num_classes=2,
            image_size=image_size,
            lora_tuning=lora_tuning,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            model_name=model_name,
            load_path=load_path,
            linear_probing=freeze_trunk,
        )
        embed_dim = getattr(self.backbone.trunk, "embed_dim", 768)

        self.proj = nn.Linear(embed_dim, out_dim)
        self.mdrop = MDrop(p=p_mdrop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, D, H, W) volume — C is 1 (grayscale) or 3.
        Returns:
            (B, out_dim)
        """
        if x.dim() != 5:
            raise ValueError(f"Expected (B,C,D,H,W) 5-D input, got {tuple(x.shape)}")

        # BioMedCLIP's patch_embed expects 3 input channels.
        if x.shape[1] == 1:
            x = x.expand(-1, 3, -1, -1, -1)
        elif x.shape[1] != 3:
            raise ValueError(f"in_channels must be 1 or 3, got {x.shape[1]}")

        feats = self.backbone(x, return_features=True)   # (B*D, 1+N, embed_dim)
        B, _, D, _, _ = x.shape
        cls_per_slice = feats[:, 0, :]                   # (B*D, embed_dim)
        cls_avg = cls_per_slice.view(B, D, -1).mean(dim=1)  # (B, embed_dim)

        e = self.proj(cls_avg)                           # (B, out_dim)
        return self.mdrop(e)


# ─────────────────────────────────────────────────────────────────────────────
# Precomputed feature-vector embedding (e.g. SNPBERT gene features)
# ─────────────────────────────────────────────────────────────────────────────

class FeatureVectorEmbedding(nn.Module):
    """
    Embed a precomputed feature vector into an `out_dim` vector.

    Used for the SNP modality: SNPBERT produces a 1200-D vector per subject
    (10 AD-risk genes × 120-D LSTM features).  This module learns a projection
    into the 3MT latent space and applies modality dropout.

    Args:
        in_features:  size of the precomputed vector (SNPBERT: 1200)
        out_dim:      3MT latent dim (paper: 512)
        hidden:       optional hidden width; if >0 uses a 2-layer MLP with
                      LeakyReLU, otherwise a single Linear
        p_mdrop:      modality dropout probability (paper: 0.5)
    """

    def __init__(
        self,
        in_features: int,
        out_dim: int = 512,
        hidden: int = 0,
        p_mdrop: float = 0.5,
    ):
        super().__init__()
        if hidden and hidden > 0:
            self.proj = nn.Sequential(
                nn.Linear(in_features, hidden),
                nn.LeakyReLU(negative_slope=0.01, inplace=True),
                nn.Linear(hidden, out_dim),
            )
        else:
            self.proj = nn.Linear(in_features, out_dim)
        self.mdrop = MDrop(p=p_mdrop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, in_features) float
        Returns:
            (B, out_dim)
        """
        if x.dim() == 1:
            x = x.unsqueeze(0)
        e = self.proj(x)
        return self.mdrop(e)
