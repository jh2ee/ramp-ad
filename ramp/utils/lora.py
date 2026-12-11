# ramp/utils/lora.py
# -*- coding: utf-8 -*-

import torch.nn as nn

class LoRALinear(nn.Module):
    """
    Simple implementation that adds LoRA onto an nn.Linear
    - freeze the base weight
    - train only A, B
    """
    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.0):
        super().__init__()
        assert isinstance(base, nn.Linear)
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False

        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r if r > 0 else 1.0
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.A = nn.Linear(base.in_features, r, bias=False)
        self.B = nn.Linear(r, base.out_features, bias=False)

        nn.init.kaiming_uniform_(self.A.weight, a=5**0.5)
        nn.init.zeros_(self.B.weight)

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        return self.base(x) + self.B(self.A(self.drop(x))) * self.scaling

def replace_linear_with_lora(module: nn.Module, r: int, alpha: int, dropout: float):
    """
    Replace the nn.Linear layers inside module with LoRALinear (recursively)
    """
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
        else:
            replace_linear_with_lora(child, r=r, alpha=alpha, dropout=dropout)

def freeze_all_params(module: nn.Module):
    """Freeze all parameters of the module"""
    for p in module.parameters():
        p.requires_grad = False

def apply_lora_to_bert_layers(bert_model: nn.Module, layers_1based, r: int, alpha: int, dropout: float):
    """
    Apply LoRA to specific BERT encoder layers only
      - layers_1based: 1-based, e.g. [6,9,12]
      - bert_model: transformers AutoModel (BertModel family)
    """
    # freeze everything first
    freeze_all_params(bert_model)

    # bert_model.encoder.layer[i] is the common structure (bert-base)
    for L in layers_1based:
        i = L - 1
        layer = bert_model.encoder.layer[i]

        # apply LoRA to attention + FFN (can be targeted more narrowly if needed)
        replace_linear_with_lora(layer.attention, r=r, alpha=alpha, dropout=dropout)
        replace_linear_with_lora(layer.intermediate, r=r, alpha=alpha, dropout=dropout)
        replace_linear_with_lora(layer.output, r=r, alpha=alpha, dropout=dropout)


def apply_lora_to_all_bert_layers(bert_model: nn.Module, r: int, alpha: int, dropout: float):
    """
    Apply LoRA to all BERT encoder layers.
    Used when inserting LoRA into every layer after discarding hook layers in the disentanglement setup.
    """
    freeze_all_params(bert_model)
    n = len(bert_model.encoder.layer)
    apply_lora_to_bert_layers(
        bert_model, layers_1based=list(range(1, n + 1)),
        r=r, alpha=alpha, dropout=dropout,
    )


def apply_lora_to_all_vit_blocks(vit_module: nn.Module, r: int, alpha: int, dropout: float):
    """
    Apply LoRA to all blocks (`.blocks[i]`) of a ViT (image encoder).
      - vit_module: the .vit attribute of ImageEncoder* (an object holding a blocks list)
    Assumes the caller has already frozen the encoder.
    """
    if not hasattr(vit_module, "blocks"):
        raise AttributeError("vit_module has no .blocks attribute; not a ViT-like backbone")
    for i in range(len(vit_module.blocks)):
        replace_linear_with_lora(vit_module.blocks[i], r=r, alpha=alpha, dropout=dropout)
