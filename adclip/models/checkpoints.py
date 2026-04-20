# adclip/models/checkpoints.py
# -*- coding: utf-8 -*-

from typing import Optional, Dict
import torch

def load_pretrained(model, ckpt_path: Optional[str], strict: bool = False, key: Optional[str] = None):
    """
    pretrained weight 로딩 유틸.
    - ckpt가 {"state_dict": ...} 형태면 key="state_dict"
    - 아니면 None으로 두고 그대로 로드
    - strict=False 기본: 아키텍처 확장/키 불일치에 유연
    """
    if ckpt_path is None:
        return

    obj = torch.load(ckpt_path, map_location="cpu")
    state = obj[key] if (key is not None and key in obj) else obj

    result = model.load_state_dict(state, strict=strict)
    # PyTorch 1.11+: strict=False 시 _IncompatibleKeys(missing_keys, unexpected_keys) 반환
    # strict=True 또는 구버전: None 반환 가능
    if result is not None:
        missing = getattr(result, "missing_keys", [])
        unexpected = getattr(result, "unexpected_keys", [])
        print(f"[load_pretrained] ckpt={ckpt_path}")
        print(f"  missing keys: {len(missing)}")
        print(f"  unexpected keys: {len(unexpected)}")
