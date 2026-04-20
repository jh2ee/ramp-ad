# adclip/train/stage1_trainer.py
# -*- coding: utf-8 -*-
"""
Stage 1 SSL Pretrain Trainer.
- MIM (image) + MLM (text) 동시 학습.
- 매 step에서 텍스트에 대해 랜덤 MLM 마스킹 생성.
"""

from typing import Dict, Optional
import torch
from torch.cuda.amp import autocast

from adclip.train.base_trainer import BaseTrainer

# BERT 특수 토큰 id (bert-base-uncased)
PAD_ID = 0
CLS_ID = 101
SEP_ID = 102
MASK_ID = 103


def create_mlm_labels(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    mask_prob: float = 0.15,
    vocab_size: int = 30522,
    mask_token_id: int = MASK_ID,
    pad_id: int = PAD_ID,
    ignore_id: int = -100,
) -> tuple:
    """
    input_ids: (B, L), attention_mask: (B, L)
    Returns:
        mlm_input_ids: (B, L) 15% 마스크된 입력
        mlm_labels: (B, L) 마스크된 위치만 정답 id, 나머지 ignore_id
    """
    B, L = input_ids.shape
    device = input_ids.device

    labels = input_ids.clone()
    # padding 위치는 항상 무시
    labels[attention_mask == 0] = ignore_id

    # 마스킹할 위치: 15% 중 80% MASK, 10% 랜덤 토큰, 10% 유지
    rand = torch.rand(B, L, device=device)
    # 마스킹 후보: pad/cls/sep 제외
    cand = (attention_mask == 1) & (input_ids != CLS_ID) & (input_ids != SEP_ID) & (input_ids != pad_id)
    mask_pos = (rand < mask_prob) & cand

    mlm_input_ids = input_ids.clone()
    mlm_input_ids[mask_pos] = mask_token_id

    # 10%는 랜덤 토큰으로 대체 (마스크 위치 중)
    sub = (torch.rand(B, L, device=device) < 0.1) & mask_pos
    if sub.any():
        random_tokens = torch.randint(0, vocab_size, (B, L), dtype=torch.long, device=device)
        mlm_input_ids[sub] = random_tokens[sub]

    # 10%는 그대로 두기 (이미 mlm_input_ids는 80%만 MASK로 바뀌었고, 나머지는 원본)
    # labels: 마스크된 위치만 정답, 나머지 ignore
    labels[~mask_pos] = ignore_id

    return mlm_input_ids, labels


class Stage1Trainer(BaseTrainer):
    """
    Stage 1 SSL: MIM + MLM.
    - 매 step에서 create_mlm_labels로 MLM 입력/라벨 생성.
    - 배치에 missing인 모달리티는 loss에서 제외 (모델 내부에서 valid만 사용).
    """

    def __init__(
        self,
        logger,
        device: torch.device,
        amp: bool = True,
        grad_clip_norm: float = 1.0,
        mask_ratio: float = 0.75,
        mlm_prob: float = 0.15,
        vocab_size: int = 30522,
    ):
        super().__init__(logger, device, amp=amp, grad_clip_norm=grad_clip_norm)
        self.mask_ratio = mask_ratio
        self.mlm_prob = mlm_prob
        self.vocab_size = vocab_size

    def train_one_epoch(
        self,
        model: torch.nn.Module,
        loader,
        optimizer: torch.optim.Optimizer,
        epoch: int,
    ) -> float:
        model.train()
        total_loss = 0.0

        for step, batch in enumerate(loader):
            for k, v in batch.items():
                if torch.is_tensor(v):
                    batch[k] = v.to(self.device)

            # MLM용 입력/라벨 생성 (missing_snp 샘플은 라벨 전부 -100으로 두면 됨)
            mlm_input = batch["snp_input_ids"].clone()
            mlm_attn = batch["snp_attention_mask"]
            mlm_input_ids, mlm_labels = create_mlm_labels(
                mlm_input,
                mlm_attn,
                mask_prob=self.mlm_prob,
                vocab_size=self.vocab_size,
            )
            batch["snp_input_ids"] = mlm_input_ids
            # missing_snp인 샘플은 MLM loss 제외
            mlm_labels[batch["missing_snp"], :] = -100

            with autocast(enabled=self.amp):
                losses = model(
                    batch,
                    mask_ratio=self.mask_ratio,
                    mlm_labels=mlm_labels,
                )
                loss = losses["loss"]

            optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()

            self.scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), self.grad_clip_norm)

            self.scaler.step(optimizer)
            self.scaler.update()

            total_loss += float(loss.item())

            if step % 20 == 0:
                parts = [f"loss={loss.item():.4f}"]
                if "loss_mim_t1" in losses:
                    parts.append(f"mim_t1={losses['loss_mim_t1'].item():.4f}")
                if "loss_mim_pet" in losses:
                    parts.append(f"mim_pet={losses['loss_mim_pet'].item():.4f}")
                if "loss_mlm" in losses:
                    parts.append(f"mlm={losses['loss_mlm'].item():.4f}")
                self.logger.info(
                    f"[Stage1][E{epoch}][{step}/{len(loader)}] " + " ".join(parts)
                )

        return total_loss / max(1, len(loader))
