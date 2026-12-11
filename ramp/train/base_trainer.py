# ramp/train/base_trainer.py
# -*- coding: utf-8 -*-

from typing import Optional, Dict
import os
import torch
from torch.cuda.amp import autocast, GradScaler

from ramp.utils.io import save_ckpt

class BaseTrainer:
    """
    Base training loop (draft) shared by all stage trainers.
    - can be extended with DDP/Accelerate if needed
    """
    def __init__(self, logger, device: torch.device, amp: bool = True, grad_clip_norm: float = 1.0):
        self.logger = logger
        self.device = device
        self.amp = amp
        self.grad_clip_norm = grad_clip_norm
        self.scaler = GradScaler(enabled=amp)

    def save(self, out_dir: str, name: str, epoch: int, model, optimizer, extra: Optional[Dict] = None):
        path = os.path.join(out_dir, f"{name}_epoch{epoch:03d}.pt")
        obj = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        }
        if extra is not None:
            obj.update(extra)
        save_ckpt(path, obj)
        self.logger.info(f"Checkpoint saved: {path}")
