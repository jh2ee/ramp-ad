"""
Encoder wrappers that adapt the adclip project's BioMedCLIP-2D and
DNABERT+LSTM encoders to MADDi's (B, out_dim) modality-embedding interface.

Structurally identical to `3MT/models/encoders_multi.py`, but sits in the
MADDi package for isolation.  The paper-side (MADDi) contribution being
compared is the SA+BA fusion; the encoder stack is deliberately shared with
3MT so the only difference between the two baselines is the fusion block.

    adclip_encoder(...) -> pick last hook-layer CLS (B, 768)
                       -> Linear(768 -> out_dim)
                       -> MDrop  (disabled by default — MADDi has no MDrop)
                       -> (B, out_dim)
"""
from __future__ import annotations

import importlib.util
import os
import sys
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from .mdrop import MDrop


# ─────────────────────────────────────────────────────────────────────────────
# adclip project loader
# ─────────────────────────────────────────────────────────────────────────────

def _default_adclip_repo() -> str:
    """Sibling `adclip_project` next to `MADDi`."""
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(here, "adclip_project")


def _load_adclip_encoders(adclip_repo: Optional[str] = None):
    repo = adclip_repo or _default_adclip_repo()
    if not os.path.isdir(repo):
        raise FileNotFoundError(
            f"adclip project not found at {repo}. Pass adclip_repo=<path>."
        )
    if repo not in sys.path:
        sys.path.insert(0, repo)
    enc_path = os.path.join(repo, "adclip", "models", "encoders.py")
    if not os.path.exists(enc_path):
        raise FileNotFoundError(f"Missing {enc_path}")

    spec = importlib.util.spec_from_file_location("adclip.models.encoders", enc_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ─────────────────────────────────────────────────────────────────────────────
# T1 / PET wrapper — adclip BioMedCLIP-2D → (B, out_dim)
# ─────────────────────────────────────────────────────────────────────────────

class BiomedCLIP2DEmbedding(nn.Module):
    """
    Wrap adclip's `ImageEncoderBioMedCLIP2D` for MADDi.

    Args:
        out_dim:     MADDi fusion dim (e.g. 50 for paper-fidelity, 200/512 for
                     larger head_dim on top of stronger pretrained features).
        img_size:    (D, H, W) volume size fed to the encoder.
        ckpt_path:   BioMedCLIP-2D SSL/finetuned checkpoint.
        hook_layer:  which ViT layer's CLS to pool (1-based). Default 12 (last).
        p_mdrop:     modality dropout probability (0.0 = MADDi original).
    """

    def __init__(
        self,
        out_dim: int = 512,
        img_size: Tuple[int, int, int] = (128, 128, 128),
        ckpt_path: Optional[str] = None,
        hook_layer: int = 12,
        p_mdrop: float = 0.0,
        model_name: str = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
        adclip_repo: Optional[str] = None,
    ):
        super().__init__()
        enc_mod = _load_adclip_encoders(adclip_repo)
        self.hook_layer = int(hook_layer)

        self.backbone = enc_mod.ImageEncoderBioMedCLIP2D(
            img_size=img_size,
            model_name=model_name,
            ckpt_path=ckpt_path,
            in_chans=1,
        )
        embed_dim = int(getattr(self.backbone.vit, "embed_dim", 768))
        self.proj = nn.Linear(embed_dim, out_dim)
        self.mdrop = MDrop(p=p_mdrop)

    def enable_grad_checkpointing(self):
        if hasattr(self.backbone, "enable_grad_checkpointing"):
            self.backbone.enable_grad_checkpointing()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.backbone(x, return_layers=[self.hook_layer])
        cls = out.cls_feats[0]                # (B, 768)
        e = self.proj(cls)                    # (B, out_dim)
        return self.mdrop(e)


# ─────────────────────────────────────────────────────────────────────────────
# SNP wrapper — adclip DNABERT+LSTM → (B, out_dim)
# ─────────────────────────────────────────────────────────────────────────────

class SNPBERTLSTMEmbedding(nn.Module):
    """
    Wrap adclip's `TextEncoderDNABERTLSTM` for MADDi.

    Consumes {"input_ids": (B, G, L), "attention_mask": (B, G, L)} and returns (B, out_dim).
    """

    def __init__(
        self,
        out_dim: int = 512,
        bert_ckpt_dir: str = "",
        bert_config_path: str = "",
        bert_from_tf: bool = False,
        lstm_ckpt_path: str = "",
        hidden_dim: int = 120,
        n_layers: int = 1,
        drop_prob: float = 0.5,
        num_genes: int = 10,
        gene_chunk_size: int = 32,
        freeze_bert: bool = False,
        hook_layer: int = 12,
        internal_out_dim: int = 768,
        p_mdrop: float = 0.0,
        adclip_repo: Optional[str] = None,
    ):
        super().__init__()
        enc_mod = _load_adclip_encoders(adclip_repo)
        self.hook_layer = int(hook_layer)

        self.backbone = enc_mod.TextEncoderDNABERTLSTM(
            bert_ckpt_dir=bert_ckpt_dir,
            bert_config_path=bert_config_path,
            bert_from_tf=bert_from_tf,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            drop_prob=drop_prob,
            out_dim=internal_out_dim,
            lstm_ckpt_path=lstm_ckpt_path,
            freeze_bert=freeze_bert,
            gene_chunk_size=gene_chunk_size,
            num_genes=num_genes,
        )

        self.proj = nn.Linear(internal_out_dim, out_dim)
        self.mdrop = MDrop(p=p_mdrop)

    def forward(self, x: Dict[str, torch.Tensor]) -> torch.Tensor:
        input_ids = x["input_ids"]
        attention_mask = x["attention_mask"]
        out = self.backbone(input_ids, attention_mask, return_layers=[self.hook_layer])
        cls = out.cls_feats[0]                # (B, internal_out_dim)
        e = self.proj(cls)                    # (B, out_dim)
        return self.mdrop(e)
