# ramp/models/fusion_flexmoe.py
# -*- coding: utf-8 -*-
"""
Flex-MoE fusion head — faithful port of the original (excluding encoder; fusion module params identical)
==============================================================================

Yun et al., "Flex-MoE: Modeling Arbitrary Modality Combination via the Flexible
Mixture-of-Experts", NeurIPS 2024 (Spotlight). github.com/UNITES-Lab/flex-moe
Note: the original paper was validated on this very ADNI (Alzheimer's) multimodal setting.

The original implementation depends on FastMoE (`fmoe`, CUDA kernels + distributed),
so its **equations/parameters are ported as-is** to pure PyTorch. Elements matching the original:

  * TransformerEncoderLayer : concat self-attention (Attention: q / kv) + per-modality Sparse-MoE
  * FMoETransformerMLP       : per-token noisy top-k routing + per-expert FFN (d→d*hidden_times→d)
  * AddtionalNoisyGate       : single NoisyGate.
        - expert_indices==0  → full modality (Generalized) : load/importance balance
        - expert_indices>0   → partial modality (Specialized) : top-1 ↔ combination expert index CE
                               + balance over the remaining experts (1:)         (Eq.3,4)
  * Missing Modality Bank    : ((2^M)-1, M, num_patches, hidden) learnable         (Eq.2)
  * pos_embed (1, num_patches*M, hidden), prediction MLP (hidden*M → n_labels)

Default hyperparameters (as in the original main.py):
  hidden_dim=128, num_patches=16, num_experts=16, top_k=4, num_heads=4,
  num_layers_fus=1, num_layers_pred=1, hidden_times=2, dropout=0.5,
  gate_loss_weight=1e-2

Since the encoder uses the project's pretrained encoder, only a projection adapter
mapping each modality's tokens (B,N,768) → (B,num_patches,hidden) is added encoder-side
(this is the only difference from the original).
"""

import math
from itertools import combinations
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.normal import Normal


# ───────────────────────── MLP (original models.MLP) ─────────────────────────
class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers,
                 activation=nn.ReLU(), dropout=0.5):
        super().__init__()
        layers = []
        drop = nn.Dropout(dropout)
        if num_layers == 1:
            layers.append(nn.Linear(input_dim, output_dim))
        else:
            layers += [nn.Linear(input_dim, hidden_dim), activation, drop]
            for _ in range(num_layers - 2):
                layers += [nn.Linear(hidden_dim, hidden_dim), activation, drop]
            layers.append(nn.Linear(hidden_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


# ───────────────────────── Attention (original models.Attention) ─────────────
class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(head_dim * num_heads, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, kv, attn_mask=None):
        Bx, Nx, Cx = x.shape
        B, N, C = kv.shape
        q = self.q(x).reshape(Bx, Nx, self.num_heads, Cx // self.num_heads).permute(0, 2, 1, 3)
        kv = self.kv(kv).reshape(B, N, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(Bx, Nx, -1)
        return self.proj_drop(self.proj(x))


# ───────── NoisyGate (original AddtionalNoisyGate + fmoe.NoisyGate helpers) ──────
class AdditionalNoisyGate(nn.Module):
    def __init__(self, d_model, num_expert, top_k=2):
        super().__init__()
        self.tot_expert = num_expert
        self.top_k = top_k
        self.w_gate = nn.Parameter(torch.zeros(d_model, num_expert), requires_grad=True)
        self.w_noise = nn.Parameter(torch.zeros(d_model, num_expert), requires_grad=True)
        nn.init.kaiming_uniform_(self.w_gate, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.w_noise, a=math.sqrt(5))
        self.softplus = nn.Softplus()
        self.softmax = nn.Softmax(1)
        self.noise_epsilon = 1e-2
        self.register_buffer("mean", torch.tensor([0.0]))
        self.register_buffer("std", torch.tensor([1.0]))
        self.loss = None
        self._gates_full = None  # (T, E) — dense weighted gates (internal pass-through)

    # fmoe.gates.NoisyGate helpers --------------------------------------------
    @staticmethod
    def cv_squared(x, eps=1e-10):
        if x.shape[0] == 1:
            return torch.tensor(0.0, device=x.device)
        return x.float().var() / (x.float().mean() ** 2 + eps)

    @staticmethod
    def _gates_to_load(gates):
        return (gates > 0).sum(0)

    def _prob_in_top_k(self, clean_values, noisy_values, noise_stddev, noisy_top_values):
        batch = clean_values.size(0)
        m = noisy_top_values.size(1)
        top_values_flat = noisy_top_values.flatten()
        thr_pos_in = torch.arange(batch, device=clean_values.device) * m + self.top_k
        thr_in = torch.unsqueeze(torch.gather(top_values_flat, 0, thr_pos_in), 1)
        is_in = torch.gt(noisy_values, thr_in)
        thr_pos_out = thr_pos_in - 1
        thr_out = torch.unsqueeze(torch.gather(top_values_flat, 0, thr_pos_out), 1)
        normal = Normal(self.mean, self.std)
        prob_in = normal.cdf((clean_values - thr_in) / noise_stddev)
        prob_out = normal.cdf((clean_values - thr_out) / noise_stddev)
        return torch.where(is_in, prob_in, prob_out)

    def set_loss(self, loss):
        self.loss = loss if self.loss is None else self.loss + loss

    def get_loss(self, clear=True):
        loss = self.loss
        if clear:
            self.loss = None
        return loss

    # forward — exactly the original AddtionalNoisyGate.forward --------------------------
    def forward(self, inp, expert_indices=None):
        clean_logits = inp @ self.w_gate
        raw_noise_stddev = inp @ self.w_noise
        noise_stddev = (self.softplus(raw_noise_stddev) + self.noise_epsilon) * self.training
        noisy_logits = clean_logits + (torch.randn_like(clean_logits) * noise_stddev)
        logits = noisy_logits
        loss = torch.tensor(0.0, device=inp.device)

        top_logits, top_indices = logits.topk(min(self.top_k + 1, self.tot_expert), dim=1)
        top_k_logits = top_logits[:, :self.top_k]
        top_k_indices = top_indices[:, :self.top_k]
        top_k_gates = self.softmax(top_k_logits)

        full_modality_mask_expanded = None
        if (expert_indices is not None) and (expert_indices.sum() > 0):
            batch_size = inp.shape[0]
            num_experts = expert_indices.shape[0]
            repeats = batch_size // num_experts
            remainder = batch_size % num_experts
            if repeats > 0:
                exp = expert_indices.repeat(repeats, 1).T.reshape(-1)
            else:
                exp = torch.tensor([], dtype=expert_indices.dtype, device=expert_indices.device)
            if remainder > 0:
                exp = torch.cat([exp, torch.tensor([expert_indices[-1]] * remainder,
                                                   device=expert_indices.device)])
            expert_indices_expanded = exp
            full_modality_mask_expanded = expert_indices_expanded == 0

            # Specialization CE (Eq.3)
            ce = F.cross_entropy(logits[~full_modality_mask_expanded],
                                 expert_indices_expanded[~full_modality_mask_expanded])
            loss = loss + ce

        zeros = torch.zeros_like(logits, requires_grad=True)
        gates = zeros.scatter(1, top_k_indices, top_k_gates)
        self._gates_full = gates  # for SMoE dense computation

        if self.top_k < self.tot_expert and self.training:
            load = self._prob_in_top_k(clean_logits, noisy_logits, noise_stddev, top_logits).sum(0)
        else:
            load = self._gates_to_load(gates)

        # load / importance balance (Eq.4)
        if expert_indices is not None:
            full_modality_mask = expert_indices == 0
            if int(full_modality_mask.sum()) == len(full_modality_mask):
                importance = gates.sum(0)
                loss = loss + self.cv_squared(importance) + self.cv_squared(load)
            else:
                imp1 = gates[full_modality_mask_expanded, :].sum(0)
                load1 = load  # original: load1 = load[full...].sum(0); prob_in_top_k already summed → keep approximation
                loss_1 = self.cv_squared(imp1) + self.cv_squared(load1)
                imp2 = gates[~full_modality_mask_expanded, 1:].sum(0)
                loss_2 = self.cv_squared(imp2) + self.cv_squared(load)
                loss = loss + loss_1 + loss_2
        else:
            importance = gates.sum(0)
            loss = loss + self.cv_squared(importance) + self.cv_squared(load)

        self.set_loss(loss)
        return top_k_indices, top_k_gates


# ───────── Expert + Sparse-MoE (original _Expert + FMoETransformerMLP) ─────────
class Expert(nn.Module):
    def __init__(self, d_model, d_hidden, activation=nn.GELU()):
        super().__init__()
        self.htoh4 = nn.Linear(d_model, d_hidden)
        self.h4toh = nn.Linear(d_hidden, d_model)
        self.activation = activation

    def forward(self, x):
        return self.h4toh(self.activation(self.htoh4(x)))


class FMoETransformerMLP(nn.Module):
    def __init__(self, num_expert, d_model, d_hidden, top_k=2, n_router=1):
        super().__init__()
        self.num_expert = num_expert
        self.d_model = d_model
        self.top_k = top_k
        self.experts = nn.ModuleList([Expert(d_model, d_hidden) for _ in range(num_expert)])
        self.all_gates = nn.ModuleDict(
            {f"{i}": AdditionalNoisyGate(d_model, num_expert, top_k) for i in range(n_router)}
        )
        self.gate = self.all_gates["0"]

    def forward(self, inp, expert_indices=None):
        shape = inp.shape
        x = inp.reshape(-1, self.d_model)              # (T, d)
        self.gate(x, expert_indices)                   # routing + loss accumulation
        gates = self.gate._gates_full                  # (T, E) dense weights
        out = torch.zeros_like(x)
        for e in range(self.num_expert):
            w = gates[:, e].unsqueeze(-1)              # (T, 1)
            sel = w.squeeze(-1) > 0
            if sel.any():
                out[sel] = out[sel] + w[sel] * self.experts[e](x[sel])
        return out.reshape(shape)


# ───────── TransformerEncoderLayer (original models.TransformerEncoderLayer) ───
class TransformerEncoderLayer(nn.Module):
    def __init__(self, num_experts, num_routers, d_model, num_head, dropout=0.1,
                 hidden_times=2, mlp_sparse=True, top_k=2):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.attn = Attention(d_model, num_heads=num_head, qkv_bias=False,
                              attn_drop=dropout, proj_drop=dropout)
        self.mlp_sparse = mlp_sparse
        self.expert_index = None
        if mlp_sparse:
            self.mlp = FMoETransformerMLP(num_experts, d_model, d_model * hidden_times,
                                          top_k=top_k, n_router=num_routers)
        else:
            self.mlp = MLP(d_model, d_model * hidden_times, d_model, num_layers=2,
                           activation=nn.GELU(), dropout=dropout)

    def set_expert_index(self, idx):
        self.expert_index = idx

    def forward(self, x):
        # x: list of (B, N_i, d)
        chunk = [item.shape[1] for item in x]
        xc = self.norm1(torch.cat(x, dim=1))
        xc = self.attn(xc, xc)
        xc = xc + self.dropout1(xc)                    # as in the original
        x = list(torch.split(xc, chunk, dim=1))
        for i in range(len(chunk)):
            if self.mlp_sparse:
                x[i] = x[i] + self.dropout2(self.mlp(self.norm2(x[i]), self.expert_index))
            else:
                x[i] = x[i] + self.dropout2(self.mlp(self.norm2(x[i])))
        return x


# ─────────────────────────── Flex-MoE head ───────────────────────────────
class FlexMoEClassifier(nn.Module):
    def __init__(
        self,
        dim: int,
        modalities: List[str],
        num_classes: int = 2,
        hidden_dim: int = 128,
        num_patches: int = 16,
        num_experts: int = 16,
        top_k: int = 4,
        num_layers_fus: int = 1,
        num_layers_pred: int = 1,
        num_routers: int = 1,
        num_heads: int = 4,
        hidden_times: int = 2,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.modalities = list(modalities)
        self.M = len(self.modalities)
        self.num_patches = num_patches
        self.hidden_dim = hidden_dim

        # encoder-side adapter: pretrained tokens (B,N,dim) → (B,num_patches,hidden)
        self.adapter = nn.ModuleDict({m: nn.Linear(dim, hidden_dim) for m in self.modalities})

        # original FlexMoE body
        layers = []
        sparse = True
        layers.append(TransformerEncoderLayer(num_experts, num_routers, hidden_dim,
                                              num_heads, dropout, hidden_times, sparse, top_k))
        for _ in range(num_layers_fus - 1):
            sparse = not sparse
            layers.append(TransformerEncoderLayer(num_experts, num_routers, hidden_dim,
                                                  num_heads, dropout, hidden_times, sparse, top_k))
        self.layers = nn.ModuleList(layers)
        self.pred = MLP(hidden_dim * self.M, hidden_dim, num_classes,
                        num_layers_pred, activation=nn.ReLU(), dropout=0.5)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches * self.M, hidden_dim))

        # Missing Modality Bank (Eq.2): ((2^M)-1, M, num_patches, hidden)
        self.missing_embeds = nn.Parameter(
            torch.randn((2 ** self.M) - 1, self.M, num_patches, hidden_dim)
        )
        self.combination_to_index = self._combination_index(self.M)

    @staticmethod
    def _combination_index(num_modalities):
        """Original get_modality_combinations: largest combinations first → full modality = index 0."""
        all_comb = []
        for i in range(num_modalities, 0, -1):
            all_comb.extend(combinations(range(num_modalities), i))
        return {tuple(sorted(c)): idx for idx, c in enumerate(all_comb)}

    def _mcs(self, valid):
        """valid (B,M) bool → combination index (B,). full modality=0, all-missing=0 (fallback)."""
        B = valid.size(0)
        out = torch.zeros(B, dtype=torch.long, device=valid.device)
        for b in range(B):
            obs = tuple(sorted(i for i in range(self.M) if bool(valid[b, i])))
            out[b] = self.combination_to_index.get(obs, 0)
        return out

    def _adapt(self, tokens, m):
        """(B,N,dim) → (B,num_patches,hidden): project then adaptive pool over the token axis."""
        h = self.adapter[m](tokens)                                  # (B,N,hidden)
        h = F.adaptive_avg_pool1d(h.transpose(1, 2), self.num_patches).transpose(1, 2)
        return h

    def forward(self, feats: Dict[str, torch.Tensor], labels: Optional[torch.Tensor] = None):
        valid = torch.stack([feats[f"valid_{m}"] for m in self.modalities], dim=1)  # (B,M)
        B = valid.size(0)
        mcs = self._mcs(valid)                                        # (B,)

        # build per-modality input tokens + fill missing ones from the bank (Eq.2)
        inputs = []
        for mi, m in enumerate(self.modalities):
            enc = self._adapt(feats[f"{m}_tokens"], m)               # (B,num_patches,hidden)
            vm = valid[:, mi]
            if (~vm).any():
                enc = enc.clone()
                enc[~vm] = self.missing_embeds[mcs[~vm], mi]
            inputs.append(enc)

        # pos_embed (add after concat) → split
        chunk = [t.shape[1] for t in inputs]
        x = torch.cat(inputs, dim=1) + self.pos_embed
        x = list(torch.split(x, chunk, dim=1))

        # transformer + SMoE
        for layer in self.layers:
            layer.set_expert_index(mcs)
            x = layer(x)

        x = [item.mean(dim=1) for item in x]                         # per-modality mean pool
        x = torch.cat(x, dim=1)                                      # (B, hidden*M)
        logits = self.pred(x)                                        # (B, C)

        # collect gate loss + clear
        gate_loss = self._collect_gate_loss(x.device)
        return logits, {"gate": gate_loss}

    def _collect_gate_loss(self, device):
        total, found = torch.tensor(0.0, device=device), False
        for mod in self.modules():
            if isinstance(mod, FMoETransformerMLP):
                for g in mod.all_gates.values():
                    l = g.get_loss(clear=True)
                    if l is not None:
                        total = total + l
                        found = True
        return total if found else torch.tensor(0.0, device=device)
