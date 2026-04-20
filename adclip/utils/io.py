# adclip/utils/io.py
# -*- coding: utf-8 -*-

import os
import torch

def save_ckpt(path: str, obj: dict):
    """체크포인트 저장."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(obj, path)

def load_ckpt(path: str, map_location="cpu") -> dict:
    """체크포인트 로드."""
    return torch.load(path, map_location=map_location)
