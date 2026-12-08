# adclip/models/encoders.py
# -*- coding: utf-8 -*-
"""
멀티모달 인코더: 3D-ViT (이미지), BERT base (텍스트).
- ImageEncoderViT3D: ViT3D (vit3d.py) 기반, 3D 볼륨 → multi-layer CLS 임베딩.
- TextEncoderBERT: HuggingFace BertModel (bert-base-uncased) 기반, output_hidden_states로 layer별 CLS.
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
    layer별 CLS 임베딩들을 담는 구조체.
    layers:              요청한 레이어 번호(1-based)
    cls_feats:           (len(layers), B, D)
    last_hidden:         (B, 1+N, D) - 최종 토큰 전체 (slice 평균)
    patch_hidden:        (B, 1+N, D) or None - return_patch_at 레이어 토큰 (slice 평균, detached)
    patch_hidden_slices: (B*D, N, D) or None - return_patch_at 레이어 토큰 (slice별, detached). LatentMAE/PatchFeatureMAE slice 복원 target용
    last_hidden_slices:  (B*D, N, D) or None - 최종 레이어 토큰 (slice별, NOT detached). slice 복원 decoder input용
    num_slices:          D — 슬라이스 수 (2D 인코더에서만 의미 있음, 3D는 1)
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
    T1/PET용 3D ViT 인코더 래퍼.
    - return_layers=[6,9,12]의 CLS 토큰 임베딩을 뽑아줌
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
        return_layers: 1-based 인덱스(예: 6,9,12)
        return_patch_at: 해당 레이어의 전체 patch 토큰을 patch_hidden으로 반환 (PatchFeatureMAE용)
        return_slices: 3D ViT는 slice 개념이 없어 무시 (biomedclip2d 호환용)
        """
        last, hiddens = self.vit(x, return_hidden_states=True)  # hiddens: depth개의 리스트, 각 (B,N,D)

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
    T1용 distanceloss.py(MAECLS) backbone을 adclip stage2용 encoder 포맷으로 래핑.

    - distanceloss.py는 model_S/model_T(EMA)까지 학습하고, ckpt를 {"model_S":..., "model_T":...} 형태로 저장.
    - stage2는 encoder로부터 (K,B,D)=cls_feats와 (B,1+N,D)=last_hidden을 요구함.
    - LoRA 주입/patch 마스킹 호환을 위해 encoder.vit.pos_embed와 vit.blocks를 제공.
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

        # distanceloss.py의 MaskedViT 생성/파라미터 초기화 로직을 동일하게 맞춤
        # pos_embed="conv" 필수: distanceloss.py MaskedViT와 동일한 아키텍처 (patch_embedding.position_embeddings 없음)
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

        # MaskedViT에서 추가/override하는 토큰 파라미터들
        d = int(hidden_size)
        self.vit.mask_token = nn.Parameter(torch.zeros(1, 1, d))
        self.vit.cls_token = nn.Parameter(torch.zeros(1, 1, d))
        self.vit.cls_pos_embedding = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.trunc_normal_(self.vit.mask_token, std=0.05)
        nn.init.trunc_normal_(self.vit.cls_token, std=0.02)
        nn.init.trunc_normal_(self.vit.cls_pos_embedding, std=0.02)

        # stage2_trainer에서 patch 길이 계산을 위해 vit.pos_embed.size(1)를 참조함.
        # monai.ViT(pos_embed="conv")는 pos_embed 파라미터를 제공하지 않을 수 있으므로
        # token count 계산용 더미 텐서를 제공.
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
        distanceloss.py 저장 포맷(latest.pth/epxxxx.pth)에서 backbone만 안전 로드.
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

        # fallback: distanceloss가 state_dict을 직접 저장했을 수도 있음
        if model_sd is None:
            model_sd = ckpt.get("state_dict", None) or ckpt.get("model_state_dict", None)
        if model_sd is None:
            model_sd = ckpt

        if not isinstance(model_sd, dict):
            raise ValueError("Invalid state_dict extracted from checkpoint")

        # MAECLS state_dict: backbone.* / proj.* / pred.* / spa_proj.* ...
        backbone_sd = {k[len("backbone.") :]: v for k, v in model_sd.items() if k.startswith("backbone.")}
        if len(backbone_sd) == 0:
            # 혹시 prefix가 다른 경우를 대비
            backbone_sd = {k: v for k, v in model_sd.items() if ("backbone." in k) and k.startswith("backbone.")}

        if len(backbone_sd) == 0:
            raise ValueError("Could not find backbone.* keys in distanceloss checkpoint")

        # distanceloss.py의 MaskedViT는 MONAI ViT 위에 cls_token을 직접 속성으로 추가하므로
        # 체크포인트에 backbone.cls_token(직접 속성)과
        # backbone.patch_embedding.cls_token(MONAI ViT 내부) 두 키가 공존할 수 있음.
        # 우리 모델은 self.vit.cls_token(직접 속성)만 갖고 있으므로
        # patch_embedding.cls_token은 불필요한 unexpected key → 제거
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
        return_layers:   1-based block index (예: 6/9/12)
        return_patch_at: 해당 레이어의 전체 토큰을 patch_hidden으로 반환 (PatchFeatureMAE용)
                         norm은 미적용 (중간 레이어는 raw tokens 반환)
        """
        B = x.size(0)

        # distanceloss.py의 teacher path와 동일하게 "마스킹 없이" 토큰 구성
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
                # raw tokens (no norm) — 최종 norm은 마지막 레이어에만 의미 있음
                patch_hidden = tokens.detach().clone()  # (B, 1+N, D), stop_gradient

        # distanceloss.py MaskedViT.forward_encoder와 동일하게 norm 적용
        # norm 후 last_hidden 구성, 최종 레이어 CLS도 norm 적용값으로 교체
        if hasattr(self.vit, "norm") and self.vit.norm is not None:
            last_hidden = self.vit.norm(tokens)
            max_layer = max(return_layers)
            if max_layer in cls_map:
                cls_map[max_layer] = last_hidden[:, 0, :]  # (B,D), norm 적용
        else:
            last_hidden = tokens

        cls_feats = torch.stack([cls_map[L] for L in return_layers], dim=0)  # (K,B,D)
        return EncoderMultiLayerOutput(
            layers=return_layers, cls_feats=cls_feats,
            last_hidden=last_hidden, patch_hidden=patch_hidden,
        )

class ImageEncoderBioMedCLIP2D(nn.Module):
    """
    PET용 BioMedCLIP 2D ViT trunk 기반 인코더.
    - 입력: (B,C,D,H,W) 3D 볼륨 -> 2D slice로 펼쳐 ViT에 통과
    - layer별 CLS를 slice 평균 후 반환 (return_layers는 1-based)
    - last_hidden은 최종 layer token을 slice 평균해서 (B, 1+N, D)
    - ckpt 로딩은 biomedclip 분류 코드와 동일하게 "안전 로드" (LoRA/base_layer 키는 스킵)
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
            # biomedclip 분류 코드와 동일한 로더 사용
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

    # ===== 아래 로딩 로직은 @biomedclip/models/biomedclip_encoder_2d.py 와 "동일"하게 유지 =====
    def _normalize_key_for_trunk(self, k: str) -> str:
        """
        다양한 체크포인트 prefix/래핑을 제거하여 현재 trunk 기준의 키로 정규화.
        """
        prefixes = [
            "base_model.model.",        # PEFT 래핑
            "visual.trunk.",            # open_clip 내부에서 visual.trunk까지 저장된 경우
            "model.visual.trunk.",      # 다른 스크립트에서 저장한 경우
            "model.",                   # 일반적인 model.*
            "trunk.",                   # trunk.* 로 저장한 경우
            "encoder.",                 # SSL 쪽에서 encoder.* 로 저장한 경우
            "fmodel.",                  # 래퍼 모듈
            "module.",                  # DDP/DP 래핑
            "visual.",                  # visual.* 만 남은 경우
        ]
        for p in prefixes:
            if k.startswith(p):
                k = k[len(p):]
        return k

    def _split_qkv_tensor_to_qkv(self, tensor: torch.Tensor, attn: nn.Module, with_bias: bool):
        """
        ckpt가 attn.qkv.* 로 저장되어 있을 때, 현재 모델(attn.q/k/v)에 맞게 분할해 주는 유틸.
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
        @biomedclip와 동일한 로더:
        - 다양한 프리픽스를 정규화
        - 필요 시 qkv -> q/k/v 슬라이스
        - 모델 키/shape와 교집합만 로드
        - LoRA/PEFT 관련 키(lora_, base_layer) 스킵
        """
        print(f"[BioMedCLIPViT2D] Loading checkpoint from: {load_path}")
        ckpt = torch.load(load_path, map_location="cpu")
        state = ckpt.get("state_dict", ckpt.get("model_state_dict", ckpt.get("model", ckpt)))

        # 메타 정보
        if isinstance(ckpt, dict):
            if "epoch" in ckpt:
                print(f"  Checkpoint epoch: {ckpt['epoch']}")
            if "val_loss" in ckpt:
                try:
                    print(f"  Checkpoint val_loss: {ckpt['val_loss']:.4f}")
                except Exception:
                    print(f"  Checkpoint val_loss: {ckpt['val_loss']}")

        # DDP prefix 제거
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

        # 모델의 키·shape 수집
        model_sd = trunk.state_dict()
        model_keys = set(model_sd.keys())

        filtered = {}
        skipped = []
        lora_keys_found = False
        qkv_buffer = {}

        for k, v in state.items():
            # 분류기/디코더/LoRA 전용 키는 스킵
            if k.startswith("classifier.") or k.startswith("decoder."):
                skipped.append(k)
                continue
            # LoRA adapter 키는 스킵
            if "lora_" in k or ".lora_" in k:
                lora_keys_found = True
                skipped.append(k)
                continue
            # base_layer 키: LoRA로 래핑된 원본 가중치 → .base_layer. 제거 후 로드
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

            # qkv 케이스는 모아뒀다가 나중에 쪼개기
            if new_key.endswith("attn.qkv.weight") or new_key.endswith("attn.qkv.bias"):
                qkv_buffer[new_key] = v
                continue

            # 최종적으로 우리 모델에 존재하는 키만 채택 + shape도 체크
            if new_key in model_keys and model_sd[new_key].shape == v.shape:
                filtered[new_key] = v
            else:
                skipped.append(k)

        # qkv → q/k/v 분해 반영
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
        # B*D 슬라이스를 fp16으로 한 번에 처리하면 overflow → NaN 발생.
        # encoder forward 전체를 fp32로 강제한다.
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
                    # CLS 제외, (B*D, N, 768) — slice별, detached
                    patch_hidden_slices = t_norm[:, 1:, :].detach().clone()

        last_norm = self.vit.norm(tokens)  # (B*D, 1+N, 768)
        last_hidden = last_norm.view(B, D, last_norm.size(1), last_norm.size(2)).mean(dim=1)  # (B,1+N,768)
        # return_slices=True 일 때: CLS 제외 per-slice last hidden, NOT detached (decoder input)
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
    DINOv2 (HuggingFace Dinov2Model) 를 stage2가 기대하는
    .vit.blocks / .vit.norm / .vit.pos_embed 인터페이스로 노출하는 thin adapter.
    실제 파라미터를 복사하지 않고 참조만 연결한다.
    """
    def __init__(self, dinov2_model, num_patches: int):
        # stage2에서 replace_linear_with_lora(enc.vit.blocks[idx], ...) 로 접근
        self.blocks = dinov2_model.encoder.layer
        # stage2에서 self.vit.norm(tokens) 로 접근
        self.norm = dinov2_model.layernorm
        # stage2에서 vit.pos_embed.size(1) - 1 로 패치 수 계산
        # DINOv2는 pos_embed이 embeddings.position_embeddings (1, 1+Np, C)
        # 직접 참조하되, 이미지 크기가 다르면 interpolate한 텐서를 넣어둠
        self.pos_embed = dinov2_model.embeddings.position_embeddings


class ImageEncoderDINOv2_2D(nn.Module):
    """
    DINOv2 (facebook/dinov2-base) 기반 2D 인코더.
    - 입력: (B,C,D,H,W) 3D 볼륨 -> 2D slice로 펼쳐 DINOv2에 통과
    - layer별 CLS를 slice 평균 후 반환 (return_layers는 1-based)
    - last_hidden은 최종 layer token을 slice 평균해서 (B, 1+N, D)
    - stage2 호환: .vit.blocks, .vit.norm, .vit.pos_embed 인터페이스 제공
    - LoRA: replace_linear_with_lora(enc.vit.blocks[idx]) 로 적용 가능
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

        # 이미지 크기에 따른 패치 수 계산 (H, W 기준)
        H, W = int(img_size[1]), int(img_size[2])
        self.num_patches = (H // self.patch_size_2d) * (W // self.patch_size_2d)

        # position embedding interpolation (pretrained 224→target HW)
        self._interpolate_pos_embed(H, W)

        # stage2 호환 인터페이스 (.vit.blocks, .vit.norm, .vit.pos_embed)
        self.vit = _DINOv2VitAdapter(dinov2, self.num_patches)

        self.use_grad_ckpt = False

        if ckpt_path is not None:
            self._load_pretrained_weights(ckpt_path)

    def enable_grad_checkpointing(self):
        self.use_grad_ckpt = True

    def _interpolate_pos_embed(self, H: int, W: int):
        """DINOv2 pretrained pos_embed을 현재 이미지 크기에 맞게 interpolate."""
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
        train_ssl_2D.py (MAE2D + DINOv2_2D)로 학습된 체크포인트 로드.
        다양한 prefix 래핑(encoder.dinov2.*, DDP module.*, PEFT base_model.*)을 처리.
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

        # DDP prefix 제거
        state = {k.replace("module.", ""): v for k, v in state.items()}

        # 다양한 prefix 정규화 → dinov2.* 으로 통일
        PREFIXES = [
            "encoder.dinov2.base_model.model.",   # PEFT-wrapped DINOv2
            "encoder.dinov2.",                      # MAE2D.encoder.dinov2.*
            "dinov2.base_model.model.",             # PEFT top-level
            "dinov2.base_model.",
            "base_model.model.",
            "base_model.",
        ]

        def _strip_to_dinov2(k: str) -> Optional[str]:
            """키를 dinov2.* 형태로 정규화. 관련 없는 키는 None 반환."""
            for p in PREFIXES:
                if k.startswith(p):
                    return "dinov2." + k[len(p):]
            if k.startswith("dinov2."):
                return k
            return None  # decoder, classifier 등 무관한 키

        filtered = {}
        skipped = []
        lora_keys_found = False

        model_sd = self.state_dict()
        model_keys = set(model_sd.keys())

        for k, v in state.items():
            # LoRA adapter 키 스킵
            if "lora_" in k:
                lora_keys_found = True
                skipped.append(k)
                continue
            # base_layer 키: LoRA 래핑된 원본 가중치 → .base_layer. 제거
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
        """DINOv2는 3채널 입력을 기대. 1ch → 3ch repeat."""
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
        return_layers:   1-based block index (예: 6, 9, 12)
        return_patch_at: 해당 레이어의 전체 토큰을 patch_hidden으로 반환 (PatchFeatureMAE용)
        return_slices:   True이면 slice 평균 전 (B*D, N, 768)을 last_hidden_slices에 저장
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
    SNP 텍스트용 BERT 인코더.
    - output_hidden_states=True로 6/9/12층 hidden state에서 CLS를 뽑음
    """
    def __init__(self, bert_name: str = "bert-base-uncased"):
        super().__init__()
        cfg = AutoConfig.from_pretrained(bert_name)
        cfg.output_hidden_states = True
        self.model = AutoModel.from_pretrained(bert_name, config=cfg)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, return_layers: List[int]):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask)
        # hidden_states: (embeddings + 각 layer 출력) 총 13개(bert-base)
        hidden_states = out.hidden_states  # tuple length 13

        cls_list = []
        for L in return_layers:
            # BERT는 hidden_states[0]=emb, hidden_states[1]=layer1 ... hidden_states[12]=layer12
            cls = hidden_states[L][:, 0]  # (B,D)
            cls_list.append(cls)

        cls_feats = torch.stack(cls_list, dim=0)  # (K,B,D)
        last_hidden = out.last_hidden_state       # (B,seq,D)

        return EncoderMultiLayerOutput(layers=return_layers, cls_feats=cls_feats, last_hidden=last_hidden)


class TextEncoderDNABERTLSTM(nn.Module):
    """
    SNP 텍스트용 DNABERT + LSTM 인코더 (per-gene 처리).

    원본 노트북 설계를 그대로 따름:
      1) gene마다 독립적으로 BERT 통과 → token-level hidden states (L, H_bert)
      2) gene마다 LSTM 통과 → last valid hidden state (H_lstm,)
      3) 전체 gene 임베딩을 concat → (G * H_lstm,) → concat_proj → (out_dim,) = CLS

    입력 텐서 형태:
      input_ids:      (B, G, L)
      attention_mask: (B, G, L)

    출력:
      cls_feats:   (K, B, out_dim)  — hook layer 수 K, concat 집계
      last_hidden: (B, G, out_dim)  — per-gene 토큰 임베딩 (패치 branch용)

    메모리 관리:
      B×G가 크면 OOM이 발생할 수 있으므로 gene_chunk_size 단위로 BERT를 청크 처리.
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
        # per-gene projection: last valid LSTM hidden → out_dim (패치 토큰용)
        self.gene_proj = nn.Linear(hidden_dim, out_dim)
        # concat projection: G개 gene 임베딩 concat → out_dim (CLS용, 원본 설계)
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
        # 반환: (B*G, S, H_lstm) — proj 없는 raw LSTM 출력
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

        처리 흐름 (원본 SNPBERT 설계 준수):
          1) (B, G, L) → (B*G, L) 로 flatten
          2) gene_chunk_size 단위로 BERT 청크 처리 → 각 hook layer의 hidden states 수집
          3) 각 layer별:
             - LSTM → last valid hidden (B*G, H_lstm)
             - CLS:  G개 gene 임베딩 concat (B, G*H_lstm) → concat_proj → (B, out_dim)
             - last_hidden: per-gene gene_proj → (B, G, out_dim) (패치 branch용 토큰)
          4) cls_feats:   (K, B, out_dim) — K = len(return_layers)
             last_hidden: (B, G, out_dim) — 마지막 hook layer 기준
        """
        B, G, L = input_ids.shape
        ids_flat = input_ids.view(B * G, L)       # (B*G, L)
        mask_flat = attention_mask.view(B * G, L)  # (B*G, L)

        # ---- BERT 청크 처리: hidden states 수집 ----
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

        # ---- sequence 유효 길이 (padding 제외) ----
        lengths = mask_flat.long().sum(dim=1).clamp(min=1)  # (B*G,)
        last_idx = (lengths - 1).clamp(min=0)               # (B*G,)

        cls_list = []
        encoded_cache: Dict[int, torch.Tensor] = {}

        for layer_L in return_layers:
            layer_tokens = hidden_states[layer_L]                          # (B*G, L, H_bert)
            lstm_out = self._encode_layer_tokens(layer_tokens, mask_flat)  # (B*G, L, H_lstm)

            # 각 gene의 last valid LSTM hidden 추출 → (B*G, H_lstm)
            gene_emb_raw = lstm_out[torch.arange(B * G, device=lstm_out.device), last_idx, :]

            # CLS: G개 gene 임베딩 concat (원본 설계) → concat_proj → (B, out_dim)
            gene_flat = gene_emb_raw.view(B, G * self.hidden_dim)  # (B, G*H_lstm)
            cls = self.concat_proj(gene_flat)                       # (B, out_dim)
            cls_list.append(cls)

            # last_hidden: per-gene projection → (B, G, out_dim) (패치 토큰용)
            gene_emb_proj = self.gene_proj(gene_emb_raw).view(B, G, -1)  # (B, G, out_dim)
            encoded_cache[layer_L] = gene_emb_proj

        cls_feats = torch.stack(cls_list, dim=0)  # (K, B, out_dim)
        # last_hidden: (B, G, out_dim) — per-gene 임베딩 (CLS 없음). multimodal patch branch에서 snp_seq = last_hidden 전체 사용
        last_hidden = encoded_cache[return_layers[-1]]
        return EncoderMultiLayerOutput(layers=return_layers, cls_feats=cls_feats, last_hidden=last_hidden)
