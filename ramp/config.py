# ramp/config.py
# -*- coding: utf-8 -*-

from dataclasses import dataclass
from typing import Tuple, List, Optional

@dataclass
class DataConfig:
    csv_path: str
    t1_col: str = "t1_path"
    pet_col: str = "pet_path"
    snp_col: str = "snp_path"
    label_col: str = "label"
    img_size: Tuple[int, int, int] = (96, 96, 96)  # 3D volume resize target
    num_workers: int = 8
    batch_size: int = 2

@dataclass
class OptimConfig:
    lr: float = 1e-4
    weight_decay: float = 0.05
    betas: Tuple[float, float] = (0.9, 0.95)
    max_epochs: int = 50
    warmup_epochs: int = 5
    grad_clip_norm: float = 1.0
    amp: bool = True  # mixed precision

@dataclass
class ModelConfig:
    # ViT-Base (12L, 768H, 12 heads) defaults
    vit_in_chans: int = 1
    vit_patch_size: Tuple[int, int, int] = (16, 16, 16)
    vit_embed_dim: int = 768
    vit_depth: int = 12
    vit_num_heads: int = 12
    vit_mlp_ratio: float = 4.0

    # Text (BERT) defaults
    bert_name: str = "bert-base-uncased"
    max_text_len: int = 256

    # Use multi-layer features (6/9/12)
    hook_layers: List[int] = (6, 9, 12)

    # contrastive temperature
    temperature: float = 0.07
    proj_dim: int = 256  # contrastive projection dim

    # latent-MAE settings (handles only the 3 modality tokens)
    latent_mae_dim: int = 768
    latent_mae_depth: int = 4
    latent_mae_heads: int = 8
    latent_mask_ratio: float = 0.3

    # stage2: synthetic missing after warmup (full mask of an entire modality)
    synth_missing_prob: float = 0.3  # probabilistically full-mask 1 modality per sample
    synth_missing_warmup_epochs: int = 5

    # SNP contrastive: if True, attach projection + LoRA to the SNP encoder and include the pair
    snp_contrastive: bool = False

    # LoRA
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.0

@dataclass
class RuntimeConfig:
    seed: int = 42
    device: str = "cuda"
    gpu: int = 0
    log_dir: str = "./runs"
    out_dir: str = "./outputs"
    save_every: int = 1
    resume: Optional[str] = None

    # checkpoints (pretrained)
    t1_ckpt: Optional[str] = None
    pet_ckpt: Optional[str] = None
    snp_ckpt: Optional[str] = None


@dataclass
class Stage1PretrainConfig:
    """Stage 1 SSL Pretrain (MIM + MLM) settings."""
    # MIM (image)
    mask_ratio: float = 0.75
    mim_pet: bool = False
    w_mim: float = 1.0
    # MLM (text)
    mlm_prob: float = 0.15
    w_mlm: float = 1.0
    # common
    lr: float = 1e-4
    weight_decay: float = 0.05
    epochs: int = 50
    grad_clip_norm: float = 1.0
