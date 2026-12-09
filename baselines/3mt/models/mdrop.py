"""
Modality Dropout (MDrop) module.

During training, randomly zeros the entire modality embedding with
probability p_mdrop (default 0.5). This simulates missing-data scenarios
so the model learns to be robust to any combination of missing modalities.
At inference time, MDrop is inactive (embedding passed through unchanged).
"""
import torch
import torch.nn as nn


class MDrop(nn.Module):
    """
    Drop an entire modality embedding (zero it out) with probability p.

    Args:
        p: probability of zeroing the embedding (default 0.5)
    """

    def __init__(self, p: float = 0.5):
        super().__init__()
        assert 0.0 <= p < 1.0, "p must be in [0, 1)"
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, embed_dim) modality embedding
        Returns:
            x with each sample's embedding independently zeroed with prob p
        """
        if not self.training or self.p == 0.0:
            return x

        B = x.shape[0]
        # Bernoulli mask: 1 = keep, 0 = drop; shape (B, 1) → broadcasts over embed_dim
        keep = torch.bernoulli(
            torch.full((B, 1), 1.0 - self.p, device=x.device, dtype=x.dtype)
        )
        return x * keep

    def extra_repr(self) -> str:
        return f"p={self.p}"
