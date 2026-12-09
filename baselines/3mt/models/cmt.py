"""
Cascaded Modality Transformer (CMT) block — Fig. 3 of the paper.

Exact structure from Fig. 3:
    Q_in ──► LayerNorm ──► Multi-head Self-Attn ──► ⊕(Q_in) ──► Q_sa
                                                                    │
    e_m  ──────────────────────────────────────── K, V              │
                                                                    ▼
                                               Multi-head Cross-Attn ──► ⊕(Q_sa) ──► Q_out

Notes:
  - LayerNorm is applied to Q ONLY before self-attention (pre-norm, single LN as in Fig.3)
  - Cross-attention receives Q_sa (post-residual) as query, e_m directly as K and V
  - No separate LayerNorm on K/V or on Q before cross-attention (not shown in Fig. 3)
"""
import torch
import torch.nn as nn


class CMT(nn.Module):
    """
    Single Cascaded Modality Transformer block.

    Args:
        dim:     query / key / value dimension (paper: 512)
        nhead:   number of attention heads (paper: 8)
        dropout: attention dropout
    """

    def __init__(self, dim: int = 512, nhead: int = 8, dropout: float = 0.1):
        super().__init__()

        # Single LayerNorm — applied to Q before self-attention (Fig. 3)
        self.norm = nn.LayerNorm(dim)

        self.self_attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=nhead, dropout=dropout, batch_first=True
        )
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=nhead, dropout=dropout, batch_first=True
        )

    def forward(self, Q: torch.Tensor, modality_embed: torch.Tensor) -> torch.Tensor:
        """
        Args:
            Q:              (B, 1, dim)  latent query
            modality_embed: (B, dim)     modality embedding (after MDrop)
        Returns:
            Q_out: (B, 1, dim)
        """
        # ── Self-attention with pre-norm ──────────────────────────────────
        Q_norm = self.norm(Q)                               # (B, 1, dim)
        Q_sa, _ = self.self_attn(Q_norm, Q_norm, Q_norm)   # (B, 1, dim)
        Q_sa = Q + Q_sa                                     # residual

        # ── Cross-attention: Q attends to modality K, V ───────────────────
        # modality_embed: (B, dim) → (B, 1, dim) as sequence of length 1
        kv = modality_embed.unsqueeze(1)                    # (B, 1, dim)
        Q_ca, _ = self.cross_attn(Q_sa, kv, kv)            # (B, 1, dim)
        Q_out = Q_sa + Q_ca                                 # residual

        return Q_out  # (B, 1, dim)
