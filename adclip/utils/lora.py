# adclip/utils/lora.py
# -*- coding: utf-8 -*-

import torch.nn as nn

class LoRALinear(nn.Module):
    """
    nn.Linear에 LoRA를 덧붙이는 간단 구현
    - base weight freeze
    - A,B만 학습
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
    module 내부의 nn.Linear를 LoRALinear로 치환(재귀)
    """
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
        else:
            replace_linear_with_lora(child, r=r, alpha=alpha, dropout=dropout)

def freeze_all_params(module: nn.Module):
    """모듈 전체 파라미터 freeze"""
    for p in module.parameters():
        p.requires_grad = False

def apply_lora_to_bert_layers(bert_model: nn.Module, layers_1based, r: int, alpha: int, dropout: float):
    """
    BERT encoder 특정 layer에만 LoRA 적용
      - layers_1based: [6,9,12] 처럼 1-based
      - bert_model: transformers AutoModel (BertModel 계열)
    """
    # 먼저 전체 freeze
    freeze_all_params(bert_model)

    # bert_model.encoder.layer[i]가 일반적인 구조(bert-base)
    for L in layers_1based:
        i = L - 1
        layer = bert_model.encoder.layer[i]

        # attention + FFN에 대해 LoRA 적용(필요 시 더 좁게 타겟팅 가능)
        replace_linear_with_lora(layer.attention, r=r, alpha=alpha, dropout=dropout)
        replace_linear_with_lora(layer.intermediate, r=r, alpha=alpha, dropout=dropout)
        replace_linear_with_lora(layer.output, r=r, alpha=alpha, dropout=dropout)


def apply_lora_to_all_bert_layers(bert_model: nn.Module, r: int, alpha: int, dropout: float):
    """
    BERT encoder 전 layer에 LoRA 적용.
    Disentanglement 구성에서 hook layer 폐기 후, 전체 layer에 LoRA 삽입할 때 사용.
    """
    freeze_all_params(bert_model)
    n = len(bert_model.encoder.layer)
    apply_lora_to_bert_layers(
        bert_model, layers_1based=list(range(1, n + 1)),
        r=r, alpha=alpha, dropout=dropout,
    )


def apply_lora_to_all_vit_blocks(vit_module: nn.Module, r: int, alpha: int, dropout: float):
    """
    ViT (image encoder) 의 모든 block(`.blocks[i]`)에 LoRA 적용.
      - vit_module: ImageEncoder*의 .vit 속성 (blocks 리스트를 가진 객체)
    caller가 이미 encoder를 freeze 시켰다고 가정.
    """
    if not hasattr(vit_module, "blocks"):
        raise AttributeError("vit_module has no .blocks attribute; not a ViT-like backbone")
    for i in range(len(vit_module.blocks)):
        replace_linear_with_lora(vit_module.blocks[i], r=r, alpha=alpha, dropout=dropout)
