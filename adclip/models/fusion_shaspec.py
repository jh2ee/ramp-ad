# adclip/models/fusion_shaspec.py
# -*- coding: utf-8 -*-
"""
ShaSpec fusion head (classification)
====================================

Wang et al., "Multi-Modal Learning with Missing Modality via Shared-Specific
Feature Modelling", CVPR 2023.
https://arxiv.org/abs/2307.14126  (official: github.com/billhhh/ShaSpec)

설계 (논문 Fig.1/2, Eq.1-9):

  * Shared encoder  f_sha            : 모든 모달리티가 공유         x^(i) → r^(i)
  * Specific encoder f_spec^(i)      : 모달리티별                   x^(i) → s^(i)
  * Residual fusion                  : f^(i) = f_proj([r^(i); s^(i)]) + r^(i)   (Eq.2)
  * Missing modality generation      : f^(n) = mean_{i≠n} r^(i)                 (Eq.4)
  * Prediction                       : 모든 f^(i) → FC 분류기                   (Eq.3)
  * DCO (domain classification)      : s^(i) → modality id (CE)                 (Eq.5)
  * DAO (distribution alignment)     : shared r^(i) 정렬. 본 구현은 BraTS 세팅과
                                       동일한 L1 pairwise 변형 사용             (Eq.8)
  * Total                            : L_task + α·L_dao + β·L_dco               (Eq.9)

입력 x^(i) 는 pretrained encoder 의 modality CLS 벡터(B, D) 를 사용한다.
"""

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class _MLP(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, drop=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class ShaSpecClassifier(nn.Module):
    def __init__(
        self,
        dim: int,
        modalities: List[str],
        num_classes: int = 2,
        feat_dim: Optional[int] = None,
        drop: float = 0.1,
    ):
        super().__init__()
        self.modalities = list(modalities)
        self.N = len(self.modalities)
        self.dim = dim
        d = feat_dim or dim
        self.d = d

        # 공유 encoder (모든 모달이 동일 파라미터 사용)
        self.shared_encoder = _MLP(dim, dim, d, drop)
        # 모달리티별 specific encoder
        self.specific_encoder = nn.ModuleDict({
            m: _MLP(dim, dim, d, drop) for m in self.modalities
        })
        # residual fusion projection: [r; s] (2d) → d
        self.fusion_proj = nn.Linear(2 * d, d)

        # 보조 분류기
        self.domain_classifier = nn.Linear(d, self.N)      # DCO: s → modality id

        # 최종 prediction: 모든 모달 fused feature concat → FC
        self.head = nn.Sequential(
            nn.Dropout(drop),
            nn.Linear(self.N * d, d),
            nn.GELU(),
            nn.Linear(d, num_classes),
        )

    def forward(self, feats: Dict[str, torch.Tensor], labels: Optional[torch.Tensor] = None):
        """
        feats: MultiModalBackbone.encode() 출력
        Returns: (logits (B,C), aux_losses {"dco":..., "dao":...})
        """
        B = feats["t1_cls"].size(0)
        device = feats["t1_cls"].device

        r = {}           # shared features per modality
        s = {}           # specific features per modality
        valid = {}
        for m in self.modalities:
            x = feats[f"{m}_cls"]                     # (B, D)
            valid[m] = feats[f"valid_{m}"]            # (B,)
            r[m] = self.shared_encoder(x)            # (B, d)
            s[m] = self.specific_encoder[m](x)       # (B, d)

        # ── valid 개수 (per sample) ──
        valid_stack = torch.stack([valid[m] for m in self.modalities], dim=1)  # (B, N)
        n_valid = valid_stack.float().sum(dim=1).clamp(min=1.0)                # (B,)

        # 결측 생성용: 존재하는 모달의 shared feature 평균 (Eq.4)
        #   f^(n) = (1/|avail|) Σ_{i∈avail} r^(i)
        r_sum = torch.zeros(B, self.d, device=device)
        for m in self.modalities:
            r_sum = r_sum + r[m] * valid[m].float().unsqueeze(-1)
        r_mean_avail = r_sum / n_valid.unsqueeze(-1)                          # (B, d)

        # ── Residual fusion (Eq.2) / 결측은 생성 (Eq.4) ──
        fused = []
        for m in self.modalities:
            f_present = self.fusion_proj(torch.cat([r[m], s[m]], dim=-1)) + r[m]  # (B, d)
            vm = valid[m].float().unsqueeze(-1)
            f_m = f_present * vm + r_mean_avail * (1.0 - vm)   # 존재→fusion, 결측→생성
            fused.append(f_m)
        fused_cat = torch.cat(fused, dim=-1)                   # (B, N*d)

        logits = self.head(fused_cat)                          # (B, C)

        # ── Auxiliary losses ──
        aux: Dict[str, torch.Tensor] = {}

        # DCO: specific feature 로 modality 분류 (존재하는 모달만) (Eq.5)
        dco_logits, dco_targets = [], []
        for mi, m in enumerate(self.modalities):
            idx = torch.where(valid[m])[0]
            if idx.numel() > 0:
                dco_logits.append(self.domain_classifier(s[m][idx]))
                dco_targets.append(torch.full((idx.numel(),), mi, device=device, dtype=torch.long))
        if dco_logits:
            aux["dco"] = F.cross_entropy(torch.cat(dco_logits, 0), torch.cat(dco_targets, 0))

        # DAO: shared feature L1 정렬 (Eq.8 / 원문 train_SS.py).
        #   원문은 cyclic consecutive pair 합: L1(r0,r1)+L1(r1,r2)+...+L1(r_{N-1},r0)
        #   둘 다 존재하는 샘플만 사용.
        dao_terms = []
        mods = self.modalities
        for a in range(self.N):
            ma, mb = mods[a], mods[(a + 1) % self.N]
            both = valid[ma] & valid[mb]
            idx = torch.where(both)[0]
            if idx.numel() > 0:
                dao_terms.append(F.l1_loss(r[ma][idx], r[mb][idx]))
        if dao_terms:
            aux["dao"] = torch.stack(dao_terms).sum()

        return logits, aux
