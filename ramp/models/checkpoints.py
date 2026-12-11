# ramp/models/checkpoints.py
# -*- coding: utf-8 -*-

from typing import Optional, Dict
import torch

def load_pretrained(model, ckpt_path: Optional[str], strict: bool = False, key: Optional[str] = None):
    """
    Utility for loading pretrained weights.
    - If the ckpt is of the form {"state_dict": ...}, pass key="state_dict"
    - Otherwise leave it as None and load directly
    - strict=False by default: tolerant of architecture extensions / key mismatches
    """
    if ckpt_path is None:
        return

    obj = torch.load(ckpt_path, map_location="cpu")
    state = obj[key] if (key is not None and key in obj) else obj

    result = model.load_state_dict(state, strict=strict)
    # PyTorch 1.11+: with strict=False, returns _IncompatibleKeys(missing_keys, unexpected_keys)
    # strict=True or older versions: may return None
    if result is not None:
        missing = getattr(result, "missing_keys", [])
        unexpected = getattr(result, "unexpected_keys", [])
        print(f"[load_pretrained] ckpt={ckpt_path}")
        print(f"  missing keys: {len(missing)}")
        print(f"  unexpected keys: {len(unexpected)}")
