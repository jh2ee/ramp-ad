# ramp/models/vit3d.py
# -*- coding: utf-8 -*-

from typing import List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as _ckpt

class MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, drop: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.drop(F.gelu(self.fc1(x)))
        x = self.drop(self.fc2(x))
        return x

class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int, attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x)  # (B,N,3C)
        qkv = qkv.reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, heads, N, head_dim)

        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, heads, N, N)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)  # (B,N,C)
        x = self.proj_drop(self.proj(x))
        return x

class Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, drop: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio), drop=drop)

    def forward(self, x):
        # Pre-LN
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class PatchEmbed3D(nn.Module):
    def __init__(self, in_chans: int, embed_dim: int, patch_size: Tuple[int,int,int]):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        # x: (B,C,H,W,D)
        x = self.proj(x)  # (B,embed,H',W',D')
        x = x.flatten(2).transpose(1, 2)  # (B, N, embed)
        return x

class ViT3D(nn.Module):
    """
    3D ViT-Base (draft).
    - Can return intermediate-layer outputs (hidden states) as a list
    - Extract CLS token embeddings at e.g. hook_layers=[6,9,12] for contrastive use
    """
    def __init__(
        self,
        in_chans: int = 1,
        img_size: Tuple[int,int,int] = (96,96,96),
        patch_size: Tuple[int,int,int] = (16,16,16),
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.depth = depth

        self.patch_embed = PatchEmbed3D(in_chans, embed_dim, patch_size)

        # Compute patch count (assumes exact divisibility; in practice matched via pad/crop in transforms)
        n_patches = (img_size[0] // patch_size[0]) * (img_size[1] // patch_size[1]) * (img_size[2] // patch_size[2])

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + n_patches, embed_dim))
        self.pos_drop = nn.Dropout(drop)

        self.blocks = nn.ModuleList([
            Block(embed_dim, num_heads, mlp_ratio=mlp_ratio, drop=drop)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.use_grad_ckpt = False   # grad checkpointing (off by default, backward compatible)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x, return_hidden_states: bool = False):
        """
        If return_hidden_states=True, returns each block's output as a list.
        """
        B = x.size(0)
        x = self.patch_embed(x)  # (B, N, C)

        cls = self.cls_token.expand(B, -1, -1)  # (B,1,C)
        x = torch.cat([cls, x], dim=1)          # (B,1+N,C)
        x = x + self.pos_embed[:, : x.size(1), :]
        x = self.pos_drop(x)

        hiddens: List[torch.Tensor] = []
        for blk in self.blocks:
            if self.use_grad_ckpt and self.training:
                x = _ckpt.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
            if return_hidden_states:
                hiddens.append(x)

        x = self.norm(x)

        if return_hidden_states:
            # To use the post-norm value as the last hidden, adjust as below
            # Here we keep it based on the blocks output
            return x, hiddens
        return x

    def forward_patch_embeds(self, patch_embeds: torch.Tensor):
        """
        Takes precomputed patch embeddings (B, N, C) and runs CLS+pos+blocks+norm.
        Used when feeding masked patch embeddings, e.g. in MIM.
        """
        B = patch_embeds.size(0)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, patch_embeds], dim=1)
        x = x + self.pos_embed[:, : x.size(1), :]
        x = self.pos_drop(x)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x
