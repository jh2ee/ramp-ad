"""
Encoder wrappers that adapt the adclip project's BioMedCLIP-2D and
DNABERT+LSTM encoders to 3MT's (B, out_dim) modality-embedding interface.

The adclip encoders return an `EncoderMultiLayerOutput` with `cls_feats`
shaped `(K, B, D=768)` for K requested hook layers (1-based).  3MT feeds
each modality's CMT with a single `(B, out_dim=512)` vector, so these
wrappers:

    adclip_encoder(...) -> pick last hook-layer CLS (B, 768)
                       -> Linear(768 -> out_dim=512)
                       -> MDrop
                       -> (B, out_dim)

The SNP wrapper accepts the batch dict slice `{"input_ids": ..., "attention_mask": ...}`
(the model_3mt_multi forward dispatches dict inputs to embedding modules that
expect them), so its signature differs from the imaging wrappers.

Full fine-tuning: the caller decides whether to freeze anything.  These
wrappers do NOT freeze the trunk — 3MT trains everything by default (matches
the user's plan).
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
# adclip project loader (import without triggering the package __init__ chain)
# ─────────────────────────────────────────────────────────────────────────────

def _default_adclip_repo() -> str:
    """Sibling `adclip_project` next to `3MT`."""
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(here, "adclip_project")


def _load_adclip_encoders(adclip_repo: Optional[str] = None):
    """
    Import adclip.models.encoders as a standalone module so we can reuse
    `ImageEncoderBioMedCLIP2D` and `TextEncoderDNABERTLSTM` without pulling
    the whole training stack.
    """
    repo = adclip_repo or _default_adclip_repo()
    if not os.path.isdir(repo):
        raise FileNotFoundError(
            f"adclip project not found at {repo}. Pass adclip_repo=<path>."
        )
    # Make the top-level `adclip` package resolvable (encoders.py does
    # `from .vit3d import ViT3D`).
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
    Wrap adclip's `ImageEncoderBioMedCLIP2D` for use as a 3MT ImageEmbedding.

    Args:
        out_dim:     3MT latent dim (paper: 512)
        img_size:    (D, H, W) volume size fed to the encoder (default 128^3)
        ckpt_path:   path to a BioMedCLIP-2D SSL/finetuned checkpoint to load
                     into the trunk (rsw t1 / trial-1 pet, etc.)
        hook_layer:  which ViT layer's CLS to pool (1-based). Default 12 (last).
        p_mdrop:     modality dropout probability (paper: 0.5)
        model_name:  open_clip model identifier for the pretrained trunk
        adclip_repo: path to the adclip_project root (auto-detected if None)
    """

    def __init__(
        self,
        out_dim: int = 512,
        img_size: Tuple[int, int, int] = (128, 128, 128),
        ckpt_path: Optional[str] = None,
        hook_layer: int = 12,
        p_mdrop: float = 0.5,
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

    def enable_encoder_lora(
        self,
        r: int = 32,
        alpha: int = 64,
        dropout: float = 0.1,
        target: str = "hook",
    ) -> int:
        """Freeze the pretrained image encoder and add trainable LoRA adapters."""
        if target not in ("hook", "all"):
            raise ValueError(f"Invalid LoRA target: {target!r}")

        # `_load_adclip_encoders` has already made the adclip package importable.
        from adclip.utils.lora import freeze_all_params, replace_linear_with_lora

        freeze_all_params(self.backbone)
        blocks = self.backbone.vit.blocks
        layers_1based = (
            list(range(1, len(blocks) + 1))
            if target == "all"
            else [self.hook_layer]
        )
        for layer in layers_1based:
            if not 1 <= layer <= len(blocks):
                raise ValueError(
                    f"LoRA layer {layer} is outside image encoder depth {len(blocks)}"
                )
            replace_linear_with_lora(
                blocks[layer - 1], r=r, alpha=alpha, dropout=dropout,
            )
        return sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 1, D, H, W) volume — the encoder replicates C=1→3 internally.
        Returns:
            (B, out_dim)
        """
        out = self.backbone(x, return_layers=[self.hook_layer])
        # cls_feats: (K=1, B, 768) → (B, 768)
        cls = out.cls_feats[0]
        e = self.proj(cls)
        return self.mdrop(e)


# ─────────────────────────────────────────────────────────────────────────────
# SNP wrapper — adclip DNABERT+LSTM → (B, out_dim)
# ─────────────────────────────────────────────────────────────────────────────

class SNPBERTLSTMEmbedding(nn.Module):
    """
    Wrap adclip's `TextEncoderDNABERTLSTM` for use as a 3MT modality embedding.

    Consumes the batch dict slice
        {"input_ids": (B, G, L), "attention_mask": (B, G, L)}
    and returns (B, out_dim).

    Args:
        out_dim:            3MT latent dim (default 512)
        bert_ckpt_dir:      DNABERT (diploid) checkpoint directory
        bert_config_path:   DNABERT config json
        bert_from_tf:       whether the DNABERT ckpt is a TensorFlow snapshot
        lstm_ckpt_path:     SNPBERT LSTM head state_dict (loss_mean_4.pt, etc.)
        hidden_dim:         LSTM hidden size (paper/original: 120)
        n_layers:           LSTM layers (original: 1)
        drop_prob:          LSTM dropout
        num_genes:          gene count in the concat CLS (default 10)
        gene_chunk_size:    per-chunk gene batch size for BERT forward
        freeze_bert:        freeze DNABERT trunk (fine-tune only LSTM + heads)
        hook_layer:         which BERT layer's CLS to pool (1-based). Default 12
        internal_out_dim:   dim of the concat_proj / gene_proj output (default 768)
        p_mdrop:            modality dropout probability
        adclip_repo:        path to adclip_project root (auto-detected if None)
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
        p_mdrop: float = 0.5,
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

    def enable_encoder_lora(
        self,
        r: int = 32,
        alpha: int = 64,
        dropout: float = 0.1,
        target: str = "hook",
    ) -> int:
        """Freeze DNABERT+LSTM and add trainable LoRA adapters to DNABERT."""
        if target not in ("hook", "all"):
            raise ValueError(f"Invalid LoRA target: {target!r}")

        from adclip.utils.lora import apply_lora_to_bert_layers, freeze_all_params

        # LSTM/projections loaded from the pretrained SNP encoder stay frozen;
        # only DNABERT LoRA A/B matrices are trainable inside the backbone.
        freeze_all_params(self.backbone)
        n_layers = len(self.backbone.model.encoder.layer)
        layers_1based = (
            list(range(1, n_layers + 1))
            if target == "all"
            else [self.hook_layer]
        )
        for layer in layers_1based:
            if not 1 <= layer <= n_layers:
                raise ValueError(
                    f"LoRA layer {layer} is outside DNABERT depth {n_layers}"
                )
        apply_lora_to_bert_layers(
            self.backbone.model,
            layers_1based=layers_1based,
            r=r,
            alpha=alpha,
            dropout=dropout,
        )
        return sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)

    def forward(self, x: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Args:
            x: dict with keys
                "input_ids":      (B, G, L) long
                "attention_mask": (B, G, L) long
        Returns:
            (B, out_dim)
        """
        input_ids = x["input_ids"]
        attention_mask = x["attention_mask"]
        out = self.backbone(input_ids, attention_mask, return_layers=[self.hook_layer])
        cls = out.cls_feats[0]                # (B, internal_out_dim)
        e = self.proj(cls)                    # (B, out_dim)
        return self.mdrop(e)
