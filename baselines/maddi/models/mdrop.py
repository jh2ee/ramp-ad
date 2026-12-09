"""
Modality Dropout (MDrop) — shared with 3MT.

In line with the MADDi paper, modality dropout is disabled by default
(`p=0.0`), so this module is a pass-through unless the caller explicitly
enables it (e.g. for ablation on top of MADDi fusion).
"""
import torch
import torch.nn as nn


class MDrop(nn.Module):
    def __init__(self, p: float = 0.0):
        super().__init__()
        assert 0.0 <= p < 1.0, "p must be in [0, 1)"
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            return x
        B = x.shape[0]
        keep = torch.bernoulli(
            torch.full((B, 1), 1.0 - self.p, device=x.device, dtype=x.dtype)
        )
        return x * keep

    def extra_repr(self) -> str:
        return f"p={self.p}"
