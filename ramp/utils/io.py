# ramp/utils/io.py
# -*- coding: utf-8 -*-

import os
import torch

def save_ckpt(path: str, obj: dict):
    """Save a checkpoint."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(obj, path)

def load_ckpt(path: str, map_location="cpu") -> dict:
    """Load a checkpoint."""
    return torch.load(path, map_location=map_location)
