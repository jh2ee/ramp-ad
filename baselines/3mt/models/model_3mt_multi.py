"""
Configurable multi-modal 3MT (NeuroImage 2023).

This generalises `model_3mt.ThreeMT` (which is hardwired to T1 + PET 3D-CNN
encoders) to an *arbitrary ordered list* of modalities, each with its own
embedding module.  The cascade / CMT / MDrop / auxiliary-head structure is
identical to the paper (Fig. 1 & Fig. 3) — only the per-modality encoders change.

A factory `build_mri_pet_snp_3mt(...)` wires up the specific configuration the
user asked for:

    Modality 1 : T1 MRI  → BiomedCLIPImageEmbedding (BioMedCLIP 2D ViT)
    Modality 2 : PET     → BiomedCLIPImageEmbedding (separate trunk)
    Modality 3 : SNP     → FeatureVectorEmbedding   (precomputed SNPBERT 1200-D)

Each CMT injects one modality via cross-attention into a learned latent query;
every CMT carries an auxiliary classifier and the last one is the final head.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn

from .cmt import CMT
from .model_3mt import ClassifierHead
from .encoders_ext import BiomedCLIPImageEmbedding, FeatureVectorEmbedding
from .encoders_multi import BiomedCLIP2DEmbedding, SNPBERTLSTMEmbedding


class ThreeMTMultiModal(nn.Module):
    """
    Multi-Modal Mixing Transformer with a configurable list of modalities.

    Args:
        modalities:   ordered list of modality names (defines the CMT cascade
                      order, e.g. ["T1", "PET", "SNP"])
        embeddings:   dict {name -> nn.Module}.  Each module maps that modality's
                      raw input to a (B, dim) embedding and MUST already include
                      its own MDrop (the *_Embedding modules in this repo do).
        dim:          latent query / embedding dim (paper: 512)
        nhead:        attention heads (paper: 8)
        num_classes:  number of output classes
        dropout:      attention dropout inside the CMTs
    """

    def __init__(
        self,
        modalities: List[str],
        embeddings: Dict[str, nn.Module],
        dim: int = 512,
        nhead: int = 8,
        num_classes: int = 2,
        dropout: float = 0.1,
        mdrop_mode: str = "independent",
        mdrop_p: float = 0.5,
        min_present: int = 1,
    ):
        """
        MDrop modes:
          - "independent":  per-embedding MDrop (paper default; each modality
                            dropped independently with prob mdrop_p).
                            With N=3 and p=0.5 this yields P(all dropped)=12.5%.
          - "at_least_one": coordinated MDrop at model level.  Independently
                            sample bernoulli(mdrop_p) per (sample, modality),
                            but if a sample would end up with fewer than
                            `min_present` modalities present, randomly undo
                            drops until the constraint holds.  Guarantees
                            P(fewer than min_present present) = 0.
          - "none":         no MDrop at all (equivalent to mdrop_p=0).

        In "at_least_one" and "none" modes, per-embedding MDrops are disabled
        (their p is set to 0) so that only the model-level policy applies.
        MDrop only fires while training; eval-time missing is controlled via
        the explicit `missing_mask` argument to `forward()`.
        """
        super().__init__()
        assert len(modalities) >= 1, "Need at least one modality"
        assert set(modalities) == set(embeddings.keys()), (
            f"modalities {modalities} must match embeddings keys {list(embeddings.keys())}"
        )
        assert mdrop_mode in ("independent", "at_least_one", "none"), (
            f"Invalid mdrop_mode={mdrop_mode!r}"
        )
        assert 1 <= min_present <= len(modalities), (
            f"min_present must be in [1, {len(modalities)}], got {min_present}"
        )

        self.modalities = list(modalities)
        self.dim = dim
        self.mdrop_mode = mdrop_mode
        self.mdrop_p = float(mdrop_p)
        self.min_present = int(min_present)

        # Learned latent query Q_L : (1, 1, dim)
        self.query = nn.Parameter(torch.empty(1, 1, dim))
        nn.init.trunc_normal_(self.query, std=0.02)

        # Per-modality embeddings (each ends in an MDrop)
        self.embeddings = nn.ModuleDict({name: embeddings[name] for name in self.modalities})

        # If MDrop is coordinated at model-level, disable the per-embedding
        # MDrops so they don't double-drop.
        if mdrop_mode != "independent":
            for emb in self.embeddings.values():
                if hasattr(emb, "mdrop"):
                    emb.mdrop.p = 0.0

        # One CMT + one classifier head per modality (cascade order)
        self.cmts = nn.ModuleList([
            CMT(dim=dim, nhead=nhead, dropout=dropout) for _ in self.modalities
        ])
        self.classifiers = nn.ModuleList([
            ClassifierHead(dim=dim, num_classes=num_classes) for _ in self.modalities
        ])

    # ── Forward ────────────────────────────────────────────────────────────
    def forward(
        self,
        inputs: Dict[str, object],
        missing_mask: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            inputs:       {name -> tensor OR dict}.  Images are (B, C, D, H, W);
                          feature vectors are (B, F).  A modality that consumes
                          multiple tensors (e.g. SNP with input_ids + attention_mask)
                          is passed as a dict of tensors — the embedding module is
                          responsible for unpacking it.  A modality may be omitted
                          (None) — it is then injected as a zero embedding.
            missing_mask: {name -> (B,) bool}.  True = that sample's modality is
                          absent → its embedding is zeroed (used at inference;
                          during training MDrop handles dropout).
        Returns:
            {"logits": (B, num_classes), "aux_logits": list[(B, num_classes)]}
        """
        # Batch size & device from the first present modality
        B = self._infer_batch_size(inputs)
        device = next(self.parameters()).device

        # Collect natural / caller-supplied missing masks (True = absent).
        nat_missing: Dict[str, torch.Tensor] = {}
        for name in self.modalities:
            if missing_mask is not None and name in missing_mask:
                nat_missing[name] = missing_mask[name].to(device).bool()
            else:
                nat_missing[name] = torch.zeros(B, dtype=torch.bool, device=device)

        # Coordinated MDrop (only if training and mode != "independent").
        # In "independent" mode, per-embedding MDrops handle the drop; the
        # only mask applied here is the natural / caller-supplied one.
        effective_missing = self._compute_effective_missing(nat_missing, B, device)

        Q = self.query.expand(B, -1, -1).clone()    # (B, 1, dim)
        aux_logits: List[torch.Tensor] = []

        for i, name in enumerate(self.modalities):
            raw = inputs.get(name)
            if raw is None:
                e = torch.zeros(B, self.dim, device=device)
            else:
                raw = self._to_device(raw, device)
                e = self.embeddings[name](raw)              # (B, dim)

            m = effective_missing[name]                     # (B,) bool
            if m.any():
                e = e * (~m).float().unsqueeze(-1)

            Q = self.cmts[i](Q, e)                          # (B, 1, dim)
            aux_logits.append(self.classifiers[i](Q.squeeze(1)))

        return {"logits": aux_logits[-1], "aux_logits": aux_logits[:-1]}

    # ── Coordinated MDrop ──────────────────────────────────────────────────
    def _compute_effective_missing(
        self,
        nat_missing: Dict[str, torch.Tensor],
        B: int,
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        """
        Combine natural missing with model-level coordinated MDrop.

        Returns per-modality (B,) bool masks where True = zero the embedding
        for that sample.

        - "independent"  : returns `nat_missing` unchanged.  MDrop is applied
                           inside each embedding module (per-modality bernoulli).
        - "none"         : returns `nat_missing` unchanged.  No MDrop anywhere.
        - "at_least_one" : samples per-(sample, modality) bernoulli(mdrop_p),
                           OR-combines with natural missing, then randomly
                           undoes drops for any sample whose "present count"
                           falls below `min_present`.  Only fires during
                           training.
        """
        if (not self.training) or self.mdrop_mode in ("independent", "none"):
            return nat_missing

        N = len(self.modalities)
        # (B, N) natural missing, then sample independent bernoulli drops
        nat = torch.stack([nat_missing[n] for n in self.modalities], dim=1)  # (B, N)
        drop = torch.bernoulli(
            torch.full((B, N), self.mdrop_p, device=device)
        ).bool()
        # Can only "drop" what is naturally present
        drop = drop & (~nat)

        # Enforce min_present per sample
        present = (~nat) & (~drop)                       # (B, N) bool
        deficit = self.min_present - present.sum(dim=1)  # (B,) — >0 if short
        need_fix = (deficit > 0).nonzero(as_tuple=True)[0]
        for i in need_fix.tolist():
            d = int(deficit[i].item())
            undo_candidates = drop[i].nonzero(as_tuple=True)[0]
            if len(undo_candidates) <= d:
                # Undo everything we can (sample is naturally too sparse)
                drop[i, undo_candidates] = False
            else:
                picks = undo_candidates[torch.randperm(len(undo_candidates))[:d]]
                drop[i, picks] = False

        effective = nat | drop
        return {n: effective[:, i] for i, n in enumerate(self.modalities)}

    # ── Helpers ────────────────────────────────────────────────────────────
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

    # ── Loss (identical to ThreeMT) ──────────────────────────────────────────
    @staticmethod
    def compute_loss(
        outputs: Dict[str, torch.Tensor],
        labels: torch.Tensor,
        aux_weight: float = 1.0,
    ) -> torch.Tensor:
        ce = nn.CrossEntropyLoss()
        loss = ce(outputs["logits"], labels)
        for aux in outputs["aux_logits"]:
            loss = loss + aux_weight * ce(aux, labels)
        return loss


# ─────────────────────────────────────────────────────────────────────────────
# Factory: MRI + PET + SNP
# ─────────────────────────────────────────────────────────────────────────────

def build_mri_pet_snp_3mt(
    dim: int = 512,
    nhead: int = 8,
    num_classes: int = 2,
    dropout: float = 0.1,
    p_mdrop: float = 0.5,
    # imaging (BioMedCLIP) options
    image_size: int = 128,
    lora_tuning: bool = False,
    freeze_trunk: bool = False,
    mri_load_path: Optional[str] = None,
    pet_load_path: Optional[str] = None,
    biomedclip_repo: Optional[str] = None,
    # SNP options
    snp_in_features: int = 1200,
    snp_hidden: int = 512,
) -> ThreeMTMultiModal:
    """
    Build the user's 3-modality 3MT: T1 (BioMedCLIP) → PET (BioMedCLIP) → SNP.

    T1 and PET use *separate* BioMedCLIP trunks (the paper uses an independent
    encoder per imaging modality).  SNP consumes precomputed 1200-D SNPBERT
    features.
    """
    embeddings = {
        "T1": BiomedCLIPImageEmbedding(
            out_dim=dim, image_size=image_size, in_channels=1,
            lora_tuning=lora_tuning, freeze_trunk=freeze_trunk,
            load_path=mri_load_path, p_mdrop=p_mdrop,
            biomedclip_repo=biomedclip_repo,
        ),
        "PET": BiomedCLIPImageEmbedding(
            out_dim=dim, image_size=image_size, in_channels=1,
            lora_tuning=lora_tuning, freeze_trunk=freeze_trunk,
            load_path=pet_load_path, p_mdrop=p_mdrop,
            biomedclip_repo=biomedclip_repo,
        ),
        "SNP": FeatureVectorEmbedding(
            in_features=snp_in_features, out_dim=dim,
            hidden=snp_hidden, p_mdrop=p_mdrop,
        ),
    }
    return ThreeMTMultiModal(
        modalities=["SNP", "T1", "PET"],
        embeddings=embeddings,
        dim=dim, nhead=nhead, num_classes=num_classes, dropout=dropout,
        mdrop_mode="independent", mdrop_p=p_mdrop, min_present=1,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Factory: 3-modality 3MT using the *adclip* encoders
# (T1/PET = adclip.ImageEncoderBioMedCLIP2D, SNP = adclip.TextEncoderDNABERTLSTM)
# ─────────────────────────────────────────────────────────────────────────────

def build_adclip_3mt(
    dim: int = 512,
    nhead: int = 8,
    num_classes: int = 2,
    dropout: float = 0.1,
    p_mdrop: float = 0.5,
    mdrop_mode: str = "independent",
    min_present: int = 1,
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
    # parameter-efficient fine-tuning of pretrained encoders
    encoder_lora: bool = False,
    lora_r: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.1,
    lora_target: str = "hook",
    # dependency paths
    adclip_repo: Optional[str] = None,
) -> ThreeMTMultiModal:
    """
    Build the 3-modality 3MT the user asked for:

        T1  → BiomedCLIP2DEmbedding    (adclip.ImageEncoderBioMedCLIP2D + Linear + MDrop)
        PET → BiomedCLIP2DEmbedding    (same class, separate ckpt / weights)
        SNP → SNPBERTLSTMEmbedding     (adclip.TextEncoderDNABERTLSTM + Linear + MDrop)

    Each modality's ckpt is loaded inside the wrapper (T1/PET SSL trunks,
    SNP LSTM head).  Full fine-tuning is default — nothing is frozen, per the
    user's plan.

    The paper's cascade / MDrop / auxiliary-head structure is preserved:
    per-CMT auxiliary classifier + final head, `compute_loss` sums CE across all.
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
    if encoder_lora:
        for name, embedding in embeddings.items():
            n_lora = embedding.enable_encoder_lora(
                r=lora_r,
                alpha=lora_alpha,
                dropout=lora_dropout,
                target=lora_target,
            )
            print(f"Encoder LoRA [{name}]: {n_lora:,} trainable adapter parameters")

    return ThreeMTMultiModal(
        modalities=["SNP", "T1", "PET"],
        embeddings=embeddings,
        dim=dim, nhead=nhead, num_classes=num_classes, dropout=dropout,
        mdrop_mode=mdrop_mode, mdrop_p=p_mdrop, min_present=min_present,
    )
