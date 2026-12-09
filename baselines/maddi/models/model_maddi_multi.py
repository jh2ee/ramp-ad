"""
Configurable multi-modal MADDi (JAMIA 2022) — encoder-modernized variant.

The paper's MADDi wires three small from-scratch encoders (Dense for
clinical/SNP, Conv2D for MRI slices) through the SA+BA fusion block.  Here we
replace those encoders with the same pretrained trunks used by our other
baselines (BioMedCLIP-2D for T1/PET, DNABERT+BiLSTM for SNP), so the
comparison against 3MT is *fair by construction* — only the fusion block
differs.

    Modality 1 : T1 MRI  → BiomedCLIP2DEmbedding
    Modality 2 : PET     → BiomedCLIP2DEmbedding (separate trunk / ckpt)
    Modality 3 : SNP     → SNPBERTLSTMEmbedding

All three modality trunks are fully fine-tuned during training (nothing frozen
by default) so the setup matches `3MT.train_multi.py`.  MDrop is disabled
(p=0) to stay faithful to the MADDi paper.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn

from .fusion_maddi import MADDiFusion, KerasStyleMHA  # noqa: F401
from .encoders_multi import BiomedCLIP2DEmbedding, SNPBERTLSTMEmbedding


class MADDiMultiModal(nn.Module):
    """
    MADDi with a configurable list of 3 modalities.

    Args:
        modalities:   ordered length-3 list of modality names, e.g.
                      ["T1", "PET", "SNP"].  The order fixes which embedding
                      is e1/e2/e3 fed into the fusion.
        embeddings:   dict {name -> nn.Module}, each mapping raw input to
                      (B, dim).
        dim:          fusion latent dim (D in the paper; here a hyperparameter).
        num_classes:  output classes (paper 3, ours 2).
        num_heads:    MHA heads inside fusion (paper 4).
        dropout:      attention dropout.
        mode:         MADDi fusion mode (MM_SA_BA / MM_BA / MM_SA / None).
    """

    def __init__(
        self,
        modalities: List[str],
        embeddings: Dict[str, nn.Module],
        dim: int = 50,
        num_classes: int = 2,
        num_heads: int = 4,
        key_dim: Optional[int] = None,
        dropout: float = 0.0,
        mode: str = "MM_SA_BA",
    ):
        super().__init__()
        assert len(modalities) == 3, "MADDi is defined for exactly 3 modalities."
        assert set(modalities) == set(embeddings.keys()), (
            f"modalities {modalities} must match embeddings keys {list(embeddings.keys())}"
        )
        self.modalities = list(modalities)
        self.dim = dim

        self.embeddings = nn.ModuleDict({name: embeddings[name] for name in self.modalities})
        self.fusion = MADDiFusion(
            dim=dim, num_classes=num_classes,
            num_heads=num_heads, key_dim=key_dim,
            dropout=dropout, mode=mode,
        )

    def forward(
        self,
        inputs: Dict[str, object],
        missing_mask: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            inputs:       {name -> tensor OR dict}.  Same convention as 3MT.
                          A modality that is None → zero embedding.
            missing_mask: {name -> (B,) bool}. True = that sample's modality is
                          absent → its embedding is zeroed.  Used at inference;
                          during training the caller can pass None.
        Returns:
            {"logits": (B, num_classes), "aux_logits": []}
            (Empty aux_logits list — MADDi has no per-modality auxiliary heads.
             Kept for a uniform interface with 3MT's train_multi.py.)
        """
        B = self._infer_batch_size(inputs)
        device = next(self.parameters()).device

        embeds: List[torch.Tensor] = []
        for name in self.modalities:
            raw = inputs.get(name)
            if raw is None:
                e = torch.zeros(B, self.dim, device=device)
            else:
                raw = self._to_device(raw, device)
                e = self.embeddings[name](raw)              # (B, dim)

            if missing_mask is not None and name in missing_mask:
                m = missing_mask[name].to(device)
                e = e * (~m).float().unsqueeze(-1)

            embeds.append(e)

        logits = self.fusion(embeds)
        return {"logits": logits, "aux_logits": []}

    # ── Helpers (mirrored from ThreeMTMultiModal) ─────────────────────────────
    @staticmethod
    def _infer_batch_size(inputs: Dict[str, object]) -> int:
        for v in inputs.values():
            if v is None:
                continue
            if isinstance(v, torch.Tensor):
                return v.shape[0]
            if isinstance(v, dict):
                for t in v.values():
                    if isinstance(t, torch.Tensor):
                        return t.shape[0]
        raise ValueError("All modalities are None — nothing to classify.")

    @staticmethod
    def _to_device(raw, device: torch.device):
        if isinstance(raw, torch.Tensor):
            return raw.to(device)
        if isinstance(raw, dict):
            return {k: (t.to(device) if isinstance(t, torch.Tensor) else t)
                    for k, t in raw.items()}
        return raw

    # ── Loss (MADDi: single CE on the final logits, no aux) ───────────────────
    @staticmethod
    def compute_loss(
        outputs: Dict[str, torch.Tensor],
        labels: torch.Tensor,
        aux_weight: float = 1.0,  # kept for signature parity with 3MT
    ) -> torch.Tensor:
        ce = nn.CrossEntropyLoss()
        return ce(outputs["logits"], labels)


# ─────────────────────────────────────────────────────────────────────────────
# Factory: 3-modality MADDi using the adclip encoders
# (T1/PET = adclip.ImageEncoderBioMedCLIP2D, SNP = adclip.TextEncoderDNABERTLSTM)
# ─────────────────────────────────────────────────────────────────────────────

def build_adclip_maddi(
    dim: int = 50,
    num_classes: int = 2,
    num_heads: int = 4,
    key_dim: Optional[int] = None,
    dropout: float = 0.0,
    mode: str = "MM_SA_BA",
    p_mdrop: float = 0.0,               # MADDi original: 0.0 (disabled)
    # imaging encoders
    t1_ckpt: Optional[str] = None,
    pet_ckpt: Optional[str] = None,
    t1_img_size=(128, 128, 128),
    pet_img_size=(128, 128, 128),
    biomedclip_model_name: str = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
    hook_layer: int = 12,
    # SNP encoder
    snp_dnabert_dir: str = "",
    snp_dnabert_config: str = "",
    snp_lstm_ckpt: str = "",
    snp_from_tf: bool = False,
    snp_hidden_dim: int = 120,
    snp_n_layers: int = 1,
    snp_dropout: float = 0.5,
    snp_num_genes: int = 10,
    snp_gene_chunk: int = 32,
    snp_freeze_bert: bool = False,
    snp_internal_out_dim: int = 768,
    # dependency paths
    adclip_repo: Optional[str] = None,
) -> MADDiMultiModal:
    """
    Build the adclip-encoder MADDi:

        T1  → BiomedCLIP2DEmbedding    (adclip.ImageEncoderBioMedCLIP2D + Linear)
        PET → BiomedCLIP2DEmbedding    (same class, separate ckpt / weights)
        SNP → SNPBERTLSTMEmbedding     (adclip.TextEncoderDNABERTLSTM + Linear)

    All three trunks fully fine-tune by default (matches 3MT's train_multi.py).
    Fusion:   MADDi's SA+BA.
    Head:     single Linear on the concat → CE loss on final logits.
    """
    embeddings = {
        "T1": BiomedCLIP2DEmbedding(
            out_dim=dim, img_size=t1_img_size, ckpt_path=t1_ckpt,
            hook_layer=hook_layer, p_mdrop=p_mdrop,
            model_name=biomedclip_model_name, adclip_repo=adclip_repo,
        ),
        "PET": BiomedCLIP2DEmbedding(
            out_dim=dim, img_size=pet_img_size, ckpt_path=pet_ckpt,
            hook_layer=hook_layer, p_mdrop=p_mdrop,
            model_name=biomedclip_model_name, adclip_repo=adclip_repo,
        ),
        "SNP": SNPBERTLSTMEmbedding(
            out_dim=dim,
            bert_ckpt_dir=snp_dnabert_dir,
            bert_config_path=snp_dnabert_config,
            bert_from_tf=snp_from_tf,
            lstm_ckpt_path=snp_lstm_ckpt,
            hidden_dim=snp_hidden_dim,
            n_layers=snp_n_layers,
            drop_prob=snp_dropout,
            num_genes=snp_num_genes,
            gene_chunk_size=snp_gene_chunk,
            freeze_bert=snp_freeze_bert,
            hook_layer=hook_layer,
            internal_out_dim=snp_internal_out_dim,
            p_mdrop=p_mdrop,
            adclip_repo=adclip_repo,
        ),
    }
    return MADDiMultiModal(
        modalities=["T1", "PET", "SNP"],
        embeddings=embeddings,
        dim=dim, num_classes=num_classes,
        num_heads=num_heads, key_dim=key_dim,
        dropout=dropout, mode=mode,
    )
