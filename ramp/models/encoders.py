# ramp/models/encoders.py
# -*- coding: utf-8 -*-
"""
Multimodal encoders: 3D-ViT (image), BERT base (text).
- ImageEncoderViT3D: based on ViT3D (vit3d.py), 3D volume -> multi-layer CLS embeddings.
- TextEncoderBERT: based on HuggingFace BertModel (bert-base-uncased), per-layer CLS via output_hidden_states.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from transformers import AutoModel, AutoConfig, BertConfig, BertModel

from .vit3d import ViT3D
from monai.networks.nets import ViT

@dataclass
class EncoderMultiLayerOutput:
    """
    Container for per-layer CLS embeddings.
    layers:              requested layer numbers (1-based)
    cls_feats:           (len(layers), B, D)
    last_hidden:         (B, 1+N, D) - all final tokens (slice-averaged)
    patch_hidden:        (B, 1+N, D) or None - return_patch_at layer tokens (slice-averaged, detached)
    patch_hidden_slices: (B*D, N, D) or None - return_patch_at layer tokens (per-slice, detached). Used as slice reconstruction target for LatentMAE/PatchFeatureMAE
    last_hidden_slices:  (B*D, N, D) or None - final layer tokens (per-slice, NOT detached). Used as slice reconstruction decoder input
    num_slices:          D — number of slices (only meaningful for 2D encoders, 1 for 3D)
    """
    layers: List[int]
    cls_feats: torch.Tensor
    last_hidden: torch.Tensor
    patch_hidden: Optional[torch.Tensor] = None
    patch_hidden_slices: Optional[torch.Tensor] = None
    last_hidden_slices: Optional[torch.Tensor] = None
    num_slices: int = 1

class ImageEncoderViT3D(nn.Module):
    """
    3D ViT encoder wrapper for T1/PET.
    - Extracts CLS token embeddings at return_layers=[6,9,12]
    """
    def __init__(
        self,
        img_size: Tuple[int,int,int],
        in_chans: int = 1,
        patch_size: Tuple[int,int,int] = (16,16,16),
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        self.vit = ViT3D(
            in_chans=in_chans,
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
        )

    def enable_grad_checkpointing(self):
        self.vit.use_grad_ckpt = True

    def forward(self, x: torch.Tensor, return_layers: List[int],
                return_patch_at: Optional[int] = None,
                return_slices: bool = False):
        """
        return_layers: 1-based indices (e.g. 6,9,12)
        return_patch_at: return all patch tokens of this layer as patch_hidden (for PatchFeatureMAE)
        return_slices: ignored since 3D ViT has no slice concept (for biomedclip2d compatibility)
        """
        last, hiddens = self.vit(x, return_hidden_states=True)  # hiddens: list of depth entries, each (B,N,D)

        cls_list = []
        for L in return_layers:
            idx = L - 1
            cls = hiddens[idx][:, 0]  # CLS token (B,D)
            cls_list.append(cls)

        patch_hidden = None
        if return_patch_at is not None:
            idx = return_patch_at - 1
            if 0 <= idx < len(hiddens):
                patch_hidden = hiddens[idx]  # (B, 1+N, D)

        cls_feats = torch.stack(cls_list, dim=0)  # (K,B,D)
        return EncoderMultiLayerOutput(
            layers=return_layers, cls_feats=cls_feats,
            last_hidden=last, patch_hidden=patch_hidden,
        )

class ImageEncoderDistanceLoss3D(nn.Module):
    """
    Wraps the distanceloss.py (MAECLS) backbone for T1 into the adclip stage2 encoder format.

    - distanceloss.py trains model_S/model_T(EMA) and saves ckpt as {"model_S":..., "model_T":...}.
    - stage2 requires (K,B,D)=cls_feats and (B,1+N,D)=last_hidden from the encoder.
    - Exposes encoder.vit.pos_embed and vit.blocks for LoRA injection / patch masking compatibility.
    """

    def __init__(
        self,
        img_size: Tuple[int, int, int],
        patch_size: Tuple[int, int, int] = (16, 16, 16),
        hidden_size: int = 768,
        num_layers: int = 12,
        num_heads: int = 12,
        mlp_dim: int = 3072,
        ckpt_path: Optional[str] = None,
        ckpt_which: str = "auto",  # auto | model_T | model_S
    ):
        super().__init__()

        # Match distanceloss.py's MaskedViT construction / parameter initialization exactly
        # pos_embed="conv" is required: same architecture as distanceloss.py MaskedViT (no patch_embedding.position_embeddings)
        self.vit = ViT(
            in_channels=1,
            img_size=img_size,
            patch_size=patch_size,
            proj_type="conv",
            hidden_size=hidden_size,
            mlp_dim=mlp_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            classification=False,
        )

        # Token parameters added/overridden by MaskedViT
        d = int(hidden_size)
        self.vit.mask_token = nn.Parameter(torch.zeros(1, 1, d))
        self.vit.cls_token = nn.Parameter(torch.zeros(1, 1, d))
        self.vit.cls_pos_embedding = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.trunc_normal_(self.vit.mask_token, std=0.05)
        nn.init.trunc_normal_(self.vit.cls_token, std=0.02)
        nn.init.trunc_normal_(self.vit.cls_pos_embedding, std=0.02)

        # stage2_trainer references vit.pos_embed.size(1) to compute patch length.
        # monai.ViT(pos_embed="conv") may not provide a pos_embed parameter, so
        # provide a dummy tensor for token count computation.
        nH = int(img_size[0] // patch_size[0])
        nW = int(img_size[1] // patch_size[1])
        nD = int(img_size[2] // patch_size[2])
        n_patches = nH * nW * nD
        expected_len = 1 + n_patches
        need_dummy_pos = (
            (not hasattr(self.vit, "pos_embed"))
            or (self.vit.pos_embed is None)
            or (not isinstance(self.vit.pos_embed, torch.Tensor))
            or (self.vit.pos_embed.ndim != 3)
            or (self.vit.pos_embed.size(1) != expected_len)
        )
        if need_dummy_pos:
            self.vit.pos_embed = torch.zeros(1, expected_len, d)

        self.hidden_size = d
        self.use_grad_ckpt = False

        if ckpt_path is not None:
            self.load_distanceloss_checkpoint(ckpt_path, ckpt_which=ckpt_which)

    def enable_grad_checkpointing(self):
        self.use_grad_ckpt = True

    def load_distanceloss_checkpoint(self, ckpt_path: str, ckpt_which: str = "auto"):
        """
        Safely load only the backbone from distanceloss.py save format (latest.pth/epxxxx.pth).
        """
        print(f"[ImageEncoderDistanceLoss3D] Loading checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu")
        if not isinstance(ckpt, dict):
            raise ValueError("Invalid checkpoint format: expected dict-like object")

        if ckpt_which == "model_T":
            model_sd = ckpt.get("model_T", None)
        elif ckpt_which == "model_S":
            model_sd = ckpt.get("model_S", None)
        else:
            model_sd = ckpt.get("model_T", None) or ckpt.get("model_S", None)

        # fallback: distanceloss may have saved the state_dict directly
        if model_sd is None:
            model_sd = ckpt.get("state_dict", None) or ckpt.get("model_state_dict", None)
        if model_sd is None:
            model_sd = ckpt

        if not isinstance(model_sd, dict):
            raise ValueError("Invalid state_dict extracted from checkpoint")

        # MAECLS state_dict: backbone.* / proj.* / pred.* / spa_proj.* ...
        backbone_sd = {k[len("backbone.") :]: v for k, v in model_sd.items() if k.startswith("backbone.")}
        if len(backbone_sd) == 0:
            # In case the prefix differs
            backbone_sd = {k: v for k, v in model_sd.items() if ("backbone." in k) and k.startswith("backbone.")}

        if len(backbone_sd) == 0:
            raise ValueError("Could not find backbone.* keys in distanceloss checkpoint")

        # distanceloss.py's MaskedViT adds cls_token as a direct attribute on top of MONAI ViT,
        # so the checkpoint may contain both backbone.cls_token (direct attribute) and
        # backbone.patch_embedding.cls_token (internal to MONAI ViT).
        # Our model only has self.vit.cls_token (direct attribute), so
        # patch_embedding.cls_token is an unnecessary unexpected key -> remove it
        backbone_sd.pop("patch_embedding.cls_token", None)

        missing, unexpected = self.vit.load_state_dict(backbone_sd, strict=False)
        print(f"  loaded backbone keys : {len(backbone_sd)}")
        print(f"  missing keys         : {len(missing)}")
        if missing:
            print(f"  missing (first 10)   : {list(missing)[:10]}")
        print(f"  unexpected keys      : {len(unexpected)}")
        if unexpected:
            print(f"  unexpected (first 5) : {list(unexpected)[:5]}")

    def forward(self, x: torch.Tensor, return_layers: List[int],
                return_patch_at: Optional[int] = None):
        """
        x: (B, C, H, W, D)
        return_layers:   1-based block index (e.g. 6/9/12)
        return_patch_at: return all tokens of this layer as patch_hidden (for PatchFeatureMAE)
                         norm is not applied (intermediate layers return raw tokens)
        """
        B = x.size(0)

        # Build tokens "without masking", same as distanceloss.py's teacher path
        p = self.vit.patch_embedding(x)  # (B, N, D)
        cls_tok = (self.vit.cls_token + self.vit.cls_pos_embedding).expand(B, 1, -1)  # (B,1,D)
        tokens = torch.cat([cls_tok, p], dim=1)  # (B,1+N,D)

        want = set(return_layers)
        cls_map: Dict[int, torch.Tensor] = {}
        patch_hidden = None

        for i, blk in enumerate(self.vit.blocks, start=1):  # 1-based
            if self.use_grad_ckpt:
                tokens = grad_ckpt(blk, tokens, use_reentrant=False)
            else:
                tokens = blk(tokens)
            if i in want:
                cls_map[i] = tokens[:, 0, :]  # (B,D)
            if return_patch_at is not None and i == return_patch_at:
                # raw tokens (no norm) — final norm is only meaningful for the last layer
                patch_hidden = tokens.detach().clone()  # (B, 1+N, D), stop_gradient

        # Apply norm the same way as distanceloss.py MaskedViT.forward_encoder
        # Build last_hidden after norm, and replace the final layer CLS with the normed value too
        if hasattr(self.vit, "norm") and self.vit.norm is not None:
            last_hidden = self.vit.norm(tokens)
            max_layer = max(return_layers)
            if max_layer in cls_map:
                cls_map[max_layer] = last_hidden[:, 0, :]  # (B,D), norm applied
        else:
            last_hidden = tokens

        cls_feats = torch.stack([cls_map[L] for L in return_layers], dim=0)  # (K,B,D)
        return EncoderMultiLayerOutput(
            layers=return_layers, cls_feats=cls_feats,
            last_hidden=last_hidden, patch_hidden=patch_hidden,
        )

class ImageEncoderBioMedCLIP2D(nn.Module):
    """
    BioMedCLIP 2D ViT trunk based encoder for PET.
    - Input: (B,C,D,H,W) 3D volume -> unrolled into 2D slices and passed through ViT
    - Per-layer CLS returned after slice averaging (return_layers is 1-based)
    - last_hidden is the final layer tokens slice-averaged to (B, 1+N, D)
    - ckpt loading is a "safe load" identical to the biomedclip classification code (LoRA/base_layer keys skipped)
    """
    def __init__(
        self,
        img_size: Tuple[int, int, int],
        model_name: str = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
        ckpt_path: Optional[str] = None,
        in_chans: int = 1,
    ):
        super().__init__()
        try:
            from open_clip import create_model_from_pretrained
        except Exception as e:
            raise RuntimeError("open_clip is required for ImageEncoderBioMedCLIP2D") from e

        self.img_size = img_size
        self.in_chans = int(in_chans)

        model, _ = create_model_from_pretrained(model_name)
        trunk = model.visual.trunk

        # Resize for our image size (H,W only)
        hw = int(img_size[1]), int(img_size[2])
        trunk.patch_embed.img_size = hw
        trunk.patch_embed.grid_size = (
            hw[0] // trunk.patch_embed.patch_size[0],
            hw[1] // trunk.patch_embed.patch_size[1],
        )
        trunk.patch_embed.num_patches = trunk.patch_embed.grid_size[0] * trunk.patch_embed.grid_size[1]
        trunk.patch_embed.strict_img_size = False

        # Interpolate pos_embed if present
        if hasattr(trunk, "pos_embed") and trunk.pos_embed is not None:
            trunk.pos_embed = nn.Parameter(self._interpolate_pos_embed(trunk.pos_embed, trunk.patch_embed.num_patches))

        # Ensure attention uses split q/k/v (so we can load qkv ckpts robustly if needed)
        self._split_qkv_layers(trunk)

        # Expose as vit-like attribute to match stage2 expectations (.vit.blocks, .vit.pos_embed)
        self.vit = trunk
        self.use_grad_ckpt = False

        if ckpt_path is not None:
            # Use the same loader as the biomedclip classification code
            self.load_pretrained_weights(self.vit, ckpt_path, strict=False)

    def enable_grad_checkpointing(self):
        self.use_grad_ckpt = True

    @staticmethod
    def _interpolate_pos_embed(pos_embed: torch.Tensor, num_patches: int) -> torch.Tensor:
        if pos_embed is None or pos_embed.ndim != 3:
            return pos_embed
        cls_tok, pos = pos_embed[:, :1, :], pos_embed[:, 1:, :]
        C = pos.shape[-1]
        old_num = pos.shape[1]
        if old_num == num_patches:
            return torch.cat([cls_tok, pos], dim=1)
        gs_old = int(old_num ** 0.5)
        gs_new = int(num_patches ** 0.5)
        pos = pos.reshape(1, gs_old, gs_old, C).permute(0, 3, 1, 2)
        pos = F.interpolate(pos, size=(gs_new, gs_new), mode="bicubic", align_corners=False)
        pos = pos.permute(0, 2, 3, 1).reshape(1, gs_new * gs_new, C)
        return torch.cat([cls_tok, pos], dim=1)

    # ===== The loading logic below is kept "identical" to @biomedclip/models/biomedclip_encoder_2d.py =====
    def _normalize_key_for_trunk(self, k: str) -> str:
        """
        Strip various checkpoint prefixes/wrappings to normalize keys to the current trunk.
        """
        prefixes = [
            "base_model.model.",        # PEFT wrapping
            "visual.trunk.",            # saved down to visual.trunk inside open_clip
            "model.visual.trunk.",      # saved by a different script
            "model.",                   # generic model.*
            "trunk.",                   # saved as trunk.*
            "encoder.",                 # saved as encoder.* on the SSL side
            "fmodel.",                  # wrapper module
            "module.",                  # DDP/DP wrapping
            "visual.",                  # only visual.* remaining
        ]
        for p in prefixes:
            if k.startswith(p):
                k = k[len(p):]
        return k

    def _split_qkv_tensor_to_qkv(self, tensor: torch.Tensor, attn: nn.Module, with_bias: bool):
        """
        Utility to split a ckpt stored as attn.qkv.* into the current model's attn.q/k/v.
        """
        C = attn.q.out_features + attn.k.out_features + attn.v.out_features
        assert C % 3 == 0, "qkv out_features must be divisible by 3"
        embed_dim = C // 3

        if tensor.ndim == 2:  # weight: (3*embed_dim, in_features)
            q_w = tensor[:embed_dim, :]
            k_w = tensor[embed_dim:2*embed_dim, :]
            v_w = tensor[2*embed_dim:, :]
            return q_w, k_w, v_w
        elif tensor.ndim == 1 and with_bias:  # bias: (3*embed_dim,)
            q_b = tensor[:embed_dim]
            k_b = tensor[embed_dim:2*embed_dim]
            v_b = tensor[2*embed_dim:]
            return q_b, k_b, v_b
        else:
            return None

    def load_pretrained_weights(self, trunk: nn.Module, load_path: str, strict: bool = False):
        """
        Loader identical to @biomedclip:
        - normalize various prefixes
        - slice qkv -> q/k/v when needed
        - load only the intersection with model keys/shapes
        - skip LoRA/PEFT related keys (lora_, base_layer)
        """
        print(f"[BioMedCLIPViT2D] Loading checkpoint from: {load_path}")
        ckpt = torch.load(load_path, map_location="cpu")
        state = ckpt.get("state_dict", ckpt.get("model_state_dict", ckpt.get("model", ckpt)))

        # Meta info
        if isinstance(ckpt, dict):
            if "epoch" in ckpt:
                print(f"  Checkpoint epoch: {ckpt['epoch']}")
            if "val_loss" in ckpt:
                try:
                    print(f"  Checkpoint val_loss: {ckpt['val_loss']:.4f}")
                except Exception:
                    print(f"  Checkpoint val_loss: {ckpt['val_loss']}")

        # Strip DDP prefix
        if isinstance(state, dict):
            state = {k.replace("module.", ""): v for k, v in state.items()}
        else:
            raise ValueError("Checkpoint does not contain a valid state dict")

        PREFIXES = [
            "trunk.base_model.",
            "base_model.model.",
            "base_model.",
            "visual.trunk.",
            "visual.",
            "model.",
            "backbone.",
            "encoder.",
            "trunk.",
        ]

        def _strip(k: str) -> str:
            for p in PREFIXES:
                if k.startswith(p):
                    k = k[len(p):]
            return k

        state = {_strip(k): v for k, v in state.items()}

        # Collect model keys and shapes
        model_sd = trunk.state_dict()
        model_keys = set(model_sd.keys())

        filtered = {}
        skipped = []
        lora_keys_found = False
        qkv_buffer = {}

        for k, v in state.items():
            # Skip classifier/decoder/LoRA-only keys
            if k.startswith("classifier.") or k.startswith("decoder."):
                skipped.append(k)
                continue
            # Skip LoRA adapter keys
            if "lora_" in k or ".lora_" in k:
                lora_keys_found = True
                skipped.append(k)
                continue
            # base_layer keys: LoRA-wrapped original weights -> strip .base_layer. then load
            if "base_layer" in k:
                lora_keys_found = True
                base_key = k.replace(".base_layer.", ".")
                new_key = self._normalize_key_for_trunk(base_key)
                if new_key in model_keys and model_sd[new_key].shape == v.shape:
                    filtered[new_key] = v
                else:
                    skipped.append(k)
                continue

            new_key = self._normalize_key_for_trunk(k)

            # Collect qkv cases and split them later
            if new_key.endswith("attn.qkv.weight") or new_key.endswith("attn.qkv.bias"):
                qkv_buffer[new_key] = v
                continue

            # Finally keep only keys that exist in our model + also check shape
            if new_key in model_keys and model_sd[new_key].shape == v.shape:
                filtered[new_key] = v
            else:
                skipped.append(k)

        # Apply qkv -> q/k/v decomposition
        if len(qkv_buffer) > 0:
            for qkv_key, tensor in qkv_buffer.items():
                parts = qkv_key.split(".")
                try:
                    blk_idx = parts[1]
                    attn = getattr(trunk.blocks[int(blk_idx)], "attn")
                except Exception:
                    skipped.append(qkv_key)
                    continue

                with_bias = qkv_key.endswith("bias")
                split = self._split_qkv_tensor_to_qkv(tensor, attn, with_bias)
                if split is None:
                    skipped.append(qkv_key)
                    continue

                if with_bias:
                    q_b, k_b, v_b = split
                    cand = {
                        qkv_key.replace("qkv.bias", "q.bias"): q_b,
                        qkv_key.replace("qkv.bias", "k.bias"): k_b,
                        qkv_key.replace("qkv.bias", "v.bias"): v_b,
                    }
                else:
                    q_w, k_w, v_w = split
                    cand = {
                        qkv_key.replace("qkv.weight", "q.weight"): q_w,
                        qkv_key.replace("qkv.weight", "k.weight"): k_w,
                        qkv_key.replace("qkv.weight", "v.weight"): v_w,
                    }

                for nk, nv in cand.items():
                    if nk in model_keys and model_sd[nk].shape == nv.shape:
                        filtered[nk] = nv
                    else:
                        skipped.append(nk)

        print(f"  ✓ Detected LoRA-wrapped keys: {lora_keys_found}")
        print(f"  Loading {len(filtered)} keys into trunk (filtered by name & shape)...")
        missing, unexpected = trunk.load_state_dict(filtered, strict=strict)

        if missing:
            print(f"  ⚠ Missing keys: {len(missing)}")
            print(f"      Sample: {list(missing)[:]} ... and Total: {max(0, len(missing))}")
        if unexpected:
            print(f"  ⚠ Unexpected keys (should be 0 now): {len(unexpected)}")
            print(f"      Sample: {list(unexpected)[:]} ... and Total: {max(0, len(unexpected))}")

        loaded_count = len(filtered) - len(unexpected)
        print(f"  ✅ Loaded {loaded_count}/{len(filtered)} weights (strict=False)")

    def _split_qkv_layers(self, trunk: nn.Module):
        for i in range(len(trunk.blocks)):
            attn = trunk.blocks[i].attn
            if hasattr(attn, "q") and hasattr(attn, "k") and hasattr(attn, "v"):
                self._patch_attention_forward(attn)
                continue
            if not hasattr(attn, "qkv"):
                raise AttributeError(f"Block {i} has no 'qkv' to split.")
            qkv = attn.qkv
            in_features = qkv.in_features
            out_features = qkv.out_features
            assert out_features % 3 == 0
            embed_dim = out_features // 3
            with torch.no_grad():
                W = qkv.weight.data
                q_W, k_W, v_W = W[:embed_dim], W[embed_dim:2*embed_dim], W[2*embed_dim:]
                if qkv.bias is not None:
                    b = qkv.bias.data
                    q_b, k_b, v_b = b[:embed_dim], b[embed_dim:2*embed_dim], b[2*embed_dim:]
                else:
                    q_b = k_b = v_b = None
            q = nn.Linear(in_features, embed_dim, bias=q_b is not None)
            k = nn.Linear(in_features, embed_dim, bias=k_b is not None)
            v = nn.Linear(in_features, embed_dim, bias=v_b is not None)
            q.weight.data.copy_(q_W); k.weight.data.copy_(k_W); v.weight.data.copy_(v_W)
            if q_b is not None:
                q.bias.data.copy_(q_b); k.bias.data.copy_(k_b); v.bias.data.copy_(v_b)
            delattr(attn, "qkv")
            attn.q, attn.k, attn.v = q, k, v
            self._patch_attention_forward(attn)

    @staticmethod
    def _patch_attention_forward(attn: nn.Module):
        def new_forward(x, attn_mask=None, is_causal=False):
            B, N, C = x.shape
            q = attn.q(x).reshape(B, N, attn.num_heads, C // attn.num_heads).permute(0, 2, 1, 3)
            k = attn.k(x).reshape(B, N, attn.num_heads, C // attn.num_heads).permute(0, 2, 1, 3)
            v = attn.v(x).reshape(B, N, attn.num_heads, C // attn.num_heads).permute(0, 2, 1, 3)
            attn_weights = (q @ k.transpose(-2, -1)) * attn.scale
            if attn_mask is not None:
                attn_weights = attn_weights + attn_mask
            attn_weights = attn_weights.softmax(dim=-1)
            attn_weights = attn.attn_drop(attn_weights)
            x = (attn_weights @ v).transpose(1, 2).reshape(B, N, C)
            x = attn.proj(x)
            x = attn.proj_drop(x)
            return x
        attn.forward = new_forward

    def _ensure_3ch(self, x2d: torch.Tensor) -> torch.Tensor:
        # BioMedCLIP trunk expects 3-channel images. Map 1/2ch to 3ch by repeat/pad.
        c = x2d.size(1)
        if c == 3:
            return x2d
        if c == 1:
            return x2d.repeat(1, 3, 1, 1)
        if c == 2:
            third = x2d[:, :1].contiguous()
            return torch.cat([x2d, third], dim=1)
        return x2d[:, :3]

    def forward(self, x: torch.Tensor, return_layers: List[int],
                return_patch_at: Optional[int] = None,
                return_slices: bool = False):
        # x: (B,C,D,H,W)
        # Processing B*D slices at once in fp16 causes overflow -> NaN.
        # Force the entire encoder forward to fp32.
        device_type = x.device.type
        with torch.amp.autocast(device_type=device_type, enabled=False):
            return self._forward_impl(x.float(), return_layers, return_patch_at=return_patch_at,
                                      return_slices=return_slices)

    def _forward_impl(self, x: torch.Tensor, return_layers: List[int],
                      return_patch_at: Optional[int] = None,
                      return_slices: bool = False):
        B, C, D, H, W = x.shape
        x2d = x.permute(0, 2, 1, 3, 4).reshape(B * D, C, H, W)
        x2d = self._ensure_3ch(x2d)

        tokens = self.vit.patch_embed(x2d)
        cls_tokens = self.vit.cls_token.expand(B * D, -1, -1)
        tokens = torch.cat((cls_tokens, tokens), dim=1)
        tokens = tokens + self.vit.pos_embed
        tokens = self.vit.pos_drop(tokens) if hasattr(self.vit, "pos_drop") else tokens

        cls_list = []
        want = set(return_layers)
        patch_hidden = None
        patch_hidden_slices = None
        for i, blk in enumerate(self.vit.blocks, start=1):  # 1-based
            if self.use_grad_ckpt:
                tokens = grad_ckpt(blk, tokens, use_reentrant=False)
            else:
                tokens = blk(tokens)
            if i in want:
                t_norm = self.vit.norm(tokens)
                cls = t_norm[:, 0, :].view(B, D, -1).mean(dim=1)  # (B,768)
                cls_list.append(cls)
            if return_patch_at is not None and i == return_patch_at:
                t_norm = self.vit.norm(tokens)
                ph = t_norm.view(B, D, t_norm.size(1), t_norm.size(2)).mean(dim=1)  # (B,1+N,D)
                patch_hidden = ph.detach().clone()  # stop_gradient (averaged)
                if return_slices:
                    # Excluding CLS, (B*D, N, 768) — per-slice, detached
                    patch_hidden_slices = t_norm[:, 1:, :].detach().clone()

        last_norm = self.vit.norm(tokens)  # (B*D, 1+N, 768)
        last_hidden = last_norm.view(B, D, last_norm.size(1), last_norm.size(2)).mean(dim=1)  # (B,1+N,768)
        # When return_slices=True: per-slice last hidden excluding CLS, NOT detached (decoder input)
        last_hidden_slices = last_norm[:, 1:, :] if return_slices else None  # (B*D, N, 768)

        cls_feats = torch.stack(cls_list, dim=0)  # (K,B,D)
        return EncoderMultiLayerOutput(
            layers=return_layers, cls_feats=cls_feats,
            last_hidden=last_hidden, patch_hidden=patch_hidden,
            patch_hidden_slices=patch_hidden_slices,
            last_hidden_slices=last_hidden_slices,
            num_slices=D,
        )

class _DINOv2VitAdapter:
    """
    Thin adapter exposing DINOv2 (HuggingFace Dinov2Model) through the
    .vit.blocks / .vit.norm / .vit.pos_embed interface that stage2 expects.
    Only links references; does not copy the actual parameters.
    """
    def __init__(self, dinov2_model, num_patches: int):
        # Accessed in stage2 via replace_linear_with_lora(enc.vit.blocks[idx], ...)
        self.blocks = dinov2_model.encoder.layer
        # Accessed in stage2 via self.vit.norm(tokens)
        self.norm = dinov2_model.layernorm
        # stage2 computes patch count via vit.pos_embed.size(1) - 1
        # In DINOv2 the pos_embed is embeddings.position_embeddings (1, 1+Np, C)
        # Reference it directly, but store an interpolated tensor when image size differs
        self.pos_embed = dinov2_model.embeddings.position_embeddings


class ImageEncoderDINOv2_2D(nn.Module):
    """
    2D encoder based on DINOv2 (facebook/dinov2-base).
    - Input: (B,C,D,H,W) 3D volume -> unrolled into 2D slices and passed through DINOv2
    - Per-layer CLS returned after slice averaging (return_layers is 1-based)
    - last_hidden is the final layer tokens slice-averaged to (B, 1+N, D)
    - stage2 compatibility: provides .vit.blocks, .vit.norm, .vit.pos_embed interface
    - LoRA: can be applied via replace_linear_with_lora(enc.vit.blocks[idx])
    """
    def __init__(
        self,
        img_size: Tuple[int, int, int],
        model_name: str = "facebook/dinov2-base",
        ckpt_path: Optional[str] = None,
        in_chans: int = 1,
    ):
        super().__init__()
        from transformers import Dinov2Model, Dinov2Config

        self.img_size = img_size
        self.in_chans = int(in_chans)

        dinov2 = Dinov2Model.from_pretrained(model_name)
        self.dinov2 = dinov2
        self.config = dinov2.config
        self.hidden_size = self.config.hidden_size   # 768
        self.patch_size_2d = self.config.patch_size   # 14

        # Compute patch count from image size (based on H, W)
        H, W = int(img_size[1]), int(img_size[2])
        self.num_patches = (H // self.patch_size_2d) * (W // self.patch_size_2d)

        # position embedding interpolation (pretrained 224->target HW)
        self._interpolate_pos_embed(H, W)

        # stage2 compatibility interface (.vit.blocks, .vit.norm, .vit.pos_embed)
        self.vit = _DINOv2VitAdapter(dinov2, self.num_patches)

        self.use_grad_ckpt = False

        if ckpt_path is not None:
            self._load_pretrained_weights(ckpt_path)

    def enable_grad_checkpointing(self):
        self.use_grad_ckpt = True

    def _interpolate_pos_embed(self, H: int, W: int):
        """Interpolate DINOv2 pretrained pos_embed to the current image size."""
        pos_embed = self.dinov2.embeddings.position_embeddings  # (1, 1+Np_old, C)
        Np_old = pos_embed.shape[1] - 1
        Np_new = self.num_patches

        if Np_old == Np_new:
            return

        cls_tok = pos_embed[:, :1, :]       # (1, 1, C)
        pos_tok = pos_embed[:, 1:, :]       # (1, Np_old, C)
        C = pos_tok.shape[-1]

        gs_old = int(Np_old ** 0.5)
        gs_new_h = H // self.patch_size_2d
        gs_new_w = W // self.patch_size_2d

        pos_tok = pos_tok.reshape(1, gs_old, gs_old, C).permute(0, 3, 1, 2)
        pos_tok = F.interpolate(pos_tok, size=(gs_new_h, gs_new_w), mode="bicubic", align_corners=False)
        pos_tok = pos_tok.permute(0, 2, 3, 1).reshape(1, gs_new_h * gs_new_w, C)

        new_pos = torch.cat([cls_tok, pos_tok], dim=1)  # (1, 1+Np_new, C)
        self.dinov2.embeddings.position_embeddings = nn.Parameter(new_pos)

    def _load_pretrained_weights(self, ckpt_path: str):
        """
        Load a checkpoint trained with train_ssl_2D.py (MAE2D + DINOv2_2D).
        Handles various prefix wrappings (encoder.dinov2.*, DDP module.*, PEFT base_model.*).
        """
        print(f"[ImageEncoderDINOv2_2D] Loading checkpoint from: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt.get("model", ckpt)))

        if isinstance(ckpt, dict):
            if "epoch" in ckpt:
                print(f"  Checkpoint epoch: {ckpt['epoch']}")
            if "val_loss" in ckpt:
                try:
                    print(f"  Checkpoint val_loss: {ckpt['val_loss']:.4f}")
                except Exception:
                    print(f"  Checkpoint val_loss: {ckpt['val_loss']}")

        if not isinstance(state, dict):
            raise ValueError("Checkpoint does not contain a valid state dict")

        # Strip DDP prefix
        state = {k.replace("module.", ""): v for k, v in state.items()}

        # Normalize various prefixes -> unify to dinov2.*
        PREFIXES = [
            "encoder.dinov2.base_model.model.",   # PEFT-wrapped DINOv2
            "encoder.dinov2.",                      # MAE2D.encoder.dinov2.*
            "dinov2.base_model.model.",             # PEFT top-level
            "dinov2.base_model.",
            "base_model.model.",
            "base_model.",
        ]

        def _strip_to_dinov2(k: str) -> Optional[str]:
            """Normalize key to dinov2.* form. Return None for unrelated keys."""
            for p in PREFIXES:
                if k.startswith(p):
                    return "dinov2." + k[len(p):]
            if k.startswith("dinov2."):
                return k
            return None  # unrelated keys such as decoder, classifier

        filtered = {}
        skipped = []
        lora_keys_found = False

        model_sd = self.state_dict()
        model_keys = set(model_sd.keys())

        for k, v in state.items():
            # Skip LoRA adapter keys
            if "lora_" in k:
                lora_keys_found = True
                skipped.append(k)
                continue
            # base_layer keys: LoRA-wrapped original weights -> strip .base_layer.
            if "base_layer" in k:
                lora_keys_found = True
                k_clean = k.replace(".base_layer.", ".")
            else:
                k_clean = k

            new_key = _strip_to_dinov2(k_clean)
            if new_key is None:
                skipped.append(k)
                continue

            if new_key in model_keys and model_sd[new_key].shape == v.shape:
                filtered[new_key] = v
            else:
                skipped.append(k)

        print(f"  ✓ Detected LoRA-wrapped keys: {lora_keys_found}")
        print(f"  Loading {len(filtered)} keys (filtered by name & shape)...")

        missing, unexpected = self.load_state_dict(filtered, strict=False)

        if missing:
            print(f"  ⚠ Missing keys: {len(missing)}")
            print(f"      Sample: {list(missing)[:5]}")
        if unexpected:
            print(f"  ⚠ Unexpected keys: {len(unexpected)}")
            print(f"      Sample: {list(unexpected)[:5]}")

        loaded_count = len(filtered) - len(unexpected)
        print(f"  ✅ Loaded {loaded_count}/{len(filtered)} weights (strict=False)")

    def _ensure_3ch(self, x2d: torch.Tensor) -> torch.Tensor:
        """DINOv2 expects 3-channel input. Repeat 1ch -> 3ch."""
        c = x2d.size(1)
        if c == 3:
            return x2d
        if c == 1:
            return x2d.repeat(1, 3, 1, 1)
        if c == 2:
            return torch.cat([x2d, x2d[:, :1].contiguous()], dim=1)
        return x2d[:, :3]

    def forward(self, x: torch.Tensor, return_layers: List[int],
                return_patch_at: Optional[int] = None,
                return_slices: bool = False):
        """
        x: (B, C, D, H, W)
        return_layers:   1-based block index (e.g. 6, 9, 12)
        return_patch_at: return all tokens of this layer as patch_hidden (for PatchFeatureMAE)
        return_slices:   if True, store pre-slice-average (B*D, N, 768) in last_hidden_slices
        """
        device_type = x.device.type
        with torch.amp.autocast(device_type=device_type, enabled=False):
            return self._forward_impl(x.float(), return_layers, return_patch_at=return_patch_at,
                                      return_slices=return_slices)

    def _forward_impl(self, x: torch.Tensor, return_layers: List[int],
                      return_patch_at: Optional[int] = None,
                      return_slices: bool = False):
        B, C, D, H, W = x.shape
        x2d = x.permute(0, 2, 1, 3, 4).reshape(B * D, C, H, W)
        x2d = self._ensure_3ch(x2d)

        # DINOv2 embedding (patch_embed + cls_token + pos_embed)
        tokens = self.dinov2.embeddings(x2d)  # (B*D, 1+Np, C)

        cls_list = []
        want = set(return_layers)
        patch_hidden = None
        patch_hidden_slices = None
        for i, layer in enumerate(self.dinov2.encoder.layer, start=1):  # 1-based
            if self.use_grad_ckpt:
                def run_layer(h, _layer=layer):
                    out = _layer(h, output_attentions=False)
                    return out[0] if isinstance(out, tuple) else out
                tokens = grad_ckpt(run_layer, tokens, use_reentrant=False)
            else:
                out = layer(tokens, output_attentions=False)
                tokens = out[0] if isinstance(out, tuple) else out
            if i in want:
                t_norm = self.dinov2.layernorm(tokens)
                cls = t_norm[:, 0, :].view(B, D, -1).mean(dim=1)  # (B, 768)
                cls_list.append(cls)
            if return_patch_at is not None and i == return_patch_at:
                t_norm = self.dinov2.layernorm(tokens)
                ph = t_norm.view(B, D, t_norm.size(1), t_norm.size(2)).mean(dim=1)  # (B,1+N,D)
                patch_hidden = ph.detach().clone()  # stop_gradient (averaged)
                if return_slices:
                    patch_hidden_slices = t_norm[:, 1:, :].detach().clone()  # (B*D, N, 768)

        last_norm = self.dinov2.layernorm(tokens)  # (B*D, 1+Np, 768)
        last_hidden = last_norm.view(B, D, last_norm.size(1), last_norm.size(2)).mean(dim=1)  # (B, 1+Np, 768)
        last_hidden_slices = last_norm[:, 1:, :] if return_slices else None  # (B*D, N, 768)

        cls_feats = torch.stack(cls_list, dim=0)  # (K, B, D)
        return EncoderMultiLayerOutput(
            layers=return_layers, cls_feats=cls_feats,
            last_hidden=last_hidden, patch_hidden=patch_hidden,
            patch_hidden_slices=patch_hidden_slices,
            last_hidden_slices=last_hidden_slices,
            num_slices=D,
        )


class TextEncoderBERT(nn.Module):
    """
    BERT encoder for SNP text.
    - Extracts CLS from hidden states of layers 6/9/12 via output_hidden_states=True
    """
    def __init__(self, bert_name: str = "bert-base-uncased"):
        super().__init__()
        cfg = AutoConfig.from_pretrained(bert_name)
        cfg.output_hidden_states = True
        self.model = AutoModel.from_pretrained(bert_name, config=cfg)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, return_layers: List[int]):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask)
        # hidden_states: (embeddings + each layer output), 13 total (bert-base)
        hidden_states = out.hidden_states  # tuple length 13

        cls_list = []
        for L in return_layers:
            # For BERT: hidden_states[0]=emb, hidden_states[1]=layer1 ... hidden_states[12]=layer12
            cls = hidden_states[L][:, 0]  # (B,D)
            cls_list.append(cls)

        cls_feats = torch.stack(cls_list, dim=0)  # (K,B,D)
        last_hidden = out.last_hidden_state       # (B,seq,D)

        return EncoderMultiLayerOutput(layers=return_layers, cls_feats=cls_feats, last_hidden=last_hidden)


class TextEncoderDNABERTLSTM(nn.Module):
    """
    DNABERT + LSTM encoder for SNP text (per-gene processing).

    Follows the original notebook design exactly:
      1) each gene independently through BERT -> token-level hidden states (L, H_bert)
      2) each gene through LSTM -> last valid hidden state (H_lstm,)
      3) concat all gene embeddings -> (G * H_lstm,) -> concat_proj -> (out_dim,) = CLS

    Input tensor shapes:
      input_ids:      (B, G, L)
      attention_mask: (B, G, L)

    Output:
      cls_feats:   (K, B, out_dim)  — K hook layers, concat aggregation
      last_hidden: (B, G, out_dim)  — per-gene token embeddings (for the patch branch)

    Memory management:
      When B*G is large OOM may occur, so BERT is processed in chunks of gene_chunk_size.
    """
    def __init__(
        self,
        bert_ckpt_dir: str,
        bert_config_path: str,
        bert_from_tf: bool = False,
        hidden_dim: int = 120,
        n_layers: int = 1,
        drop_prob: float = 0.5,
        out_dim: int = 768,
        lstm_ckpt_path: str = "",
        freeze_bert: bool = True,
        gene_chunk_size: int = 32,
        num_genes: int = 10,
    ):
        super().__init__()
        cfg = BertConfig.from_pretrained(bert_config_path)
        cfg.output_hidden_states = True
        self.model = BertModel.from_pretrained(bert_ckpt_dir, from_tf=bert_from_tf, config=cfg)

        bert_dim = int(getattr(self.model.config, "hidden_size", 768))
        self.lstm = nn.LSTM(
            input_size=bert_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            dropout=(drop_prob if n_layers > 1 else 0.0),
            batch_first=True,
        )
        self.hidden_dim = hidden_dim
        # per-gene projection: last valid LSTM hidden -> out_dim (for patch tokens)
        self.gene_proj = nn.Linear(hidden_dim, out_dim)
        # concat projection: concat of G gene embeddings -> out_dim (for CLS, original design)
        self.concat_proj = nn.Linear(hidden_dim * num_genes, out_dim)
        self.gene_chunk_size = gene_chunk_size

        if freeze_bert:
            for p in self.model.parameters():
                p.requires_grad = False

        if lstm_ckpt_path:
            self._load_lstm_ckpt(lstm_ckpt_path)

    def _load_lstm_ckpt(self, ckpt_path: str):
        print(f"[TextEncoderDNABERTLSTM] Loading LSTM checkpoint: {ckpt_path}")
        obj = torch.load(ckpt_path, map_location="cpu")
        state = obj.get("state_dict", obj) if isinstance(obj, dict) else obj
        if not isinstance(state, dict):
            raise ValueError("Invalid LSTM checkpoint format: expected dict-like state_dict")

        lstm_sd = self.lstm.state_dict()
        loaded = {}
        for k, v in state.items():
            nk = k
            for p in ("module.", "lstm.", "model.lstm."):
                if nk.startswith(p):
                    nk = nk[len(p):]
            if nk in lstm_sd and lstm_sd[nk].shape == v.shape:
                loaded[nk] = v

        missing, unexpected = self.lstm.load_state_dict(loaded, strict=False)
        print(f"  Loaded keys: {len(loaded)}")
        print(f"  Missing keys: {len(missing)}")
        print(f"  Unexpected keys: {len(unexpected)}")

    def _encode_layer_tokens(self, tokens: torch.Tensor, attention_mask: torch.Tensor):
        # tokens: (B*G, S, H_bert), attention_mask: (B*G, S)
        # returns: (B*G, S, H_lstm) — raw LSTM output without proj
        lengths = attention_mask.long().sum(dim=1).clamp(min=1)
        packed = nn.utils.rnn.pack_padded_sequence(
            tokens,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=tokens.size(1),
        )  # (B*G, S, H_lstm)
        return out

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, return_layers: List[int]):
        """
        input_ids:      (B, G, L)
        attention_mask: (B, G, L)

        Processing flow (follows the original SNPBERT design):
          1) flatten (B, G, L) -> (B*G, L)
          2) process BERT in chunks of gene_chunk_size -> collect hidden states of each hook layer
          3) for each layer:
             - LSTM -> last valid hidden (B*G, H_lstm)
             - CLS:  concat G gene embeddings (B, G*H_lstm) -> concat_proj -> (B, out_dim)
             - last_hidden: per-gene gene_proj -> (B, G, out_dim) (tokens for the patch branch)
          4) cls_feats:   (K, B, out_dim) — K = len(return_layers)
             last_hidden: (B, G, out_dim) — based on the last hook layer
        """
        B, G, L = input_ids.shape
        ids_flat = input_ids.view(B * G, L)       # (B*G, L)
        mask_flat = attention_mask.view(B * G, L)  # (B*G, L)

        # ---- BERT chunk processing: collect hidden states ----
        hidden_collect: Dict[int, List[torch.Tensor]] = {layer_L: [] for layer_L in return_layers}

        for start in range(0, B * G, self.gene_chunk_size):
            end = min(start + self.gene_chunk_size, B * G)
            chunk_out = self.model(
                input_ids=ids_flat[start:end],
                attention_mask=mask_flat[start:end],
            )
            for layer_L in return_layers:
                hidden_collect[layer_L].append(chunk_out.hidden_states[layer_L])

        hidden_states: Dict[int, torch.Tensor] = {
            layer_L: torch.cat(hidden_collect[layer_L], dim=0)  # (B*G, L, H_bert)
            for layer_L in return_layers
        }

        # ---- valid sequence lengths (excluding padding) ----
        lengths = mask_flat.long().sum(dim=1).clamp(min=1)  # (B*G,)
        last_idx = (lengths - 1).clamp(min=0)               # (B*G,)

        cls_list = []
        encoded_cache: Dict[int, torch.Tensor] = {}

        for layer_L in return_layers:
            layer_tokens = hidden_states[layer_L]                          # (B*G, L, H_bert)
            lstm_out = self._encode_layer_tokens(layer_tokens, mask_flat)  # (B*G, L, H_lstm)

            # Extract each gene's last valid LSTM hidden -> (B*G, H_lstm)
            gene_emb_raw = lstm_out[torch.arange(B * G, device=lstm_out.device), last_idx, :]

            # CLS: concat G gene embeddings (original design) -> concat_proj -> (B, out_dim)
            gene_flat = gene_emb_raw.view(B, G * self.hidden_dim)  # (B, G*H_lstm)
            cls = self.concat_proj(gene_flat)                       # (B, out_dim)
            cls_list.append(cls)

            # last_hidden: per-gene projection -> (B, G, out_dim) (for patch tokens)
            gene_emb_proj = self.gene_proj(gene_emb_raw).view(B, G, -1)  # (B, G, out_dim)
            encoded_cache[layer_L] = gene_emb_proj

        cls_feats = torch.stack(cls_list, dim=0)  # (K, B, out_dim)
        # last_hidden: (B, G, out_dim) — per-gene embeddings (no CLS). The multimodal patch branch uses the full last_hidden as snp_seq
        last_hidden = encoded_cache[return_layers[-1]]
        return EncoderMultiLayerOutput(layers=return_layers, cls_feats=cls_feats, last_hidden=last_hidden)
