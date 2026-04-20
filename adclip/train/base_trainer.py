# adclip/train/base_trainer.py
# -*- coding: utf-8 -*-

from typing import Optional, Dict
import os
import torch
from torch.cuda.amp import autocast, GradScaler

from adclip.utils.io import save_ckpt

class BaseTrainer:
    """
    모든 stage trainer가 공통으로 쓰는 기본 학습 루프(초안).
    - 필요 시 DDP/Accelerate로 확장 가능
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
        self.logger.info(f"체크포인트 저장: {path}")
