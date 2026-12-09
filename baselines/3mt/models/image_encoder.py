"""
Image Encoder for 3MT (Fig. 2):
  2 initial Conv3D (16ch) → 4 Conv Blocks (32,64,128,256ch)
  → Patch Features + Position Embedding → Transformer Encoder
  → 1D Avg Pool → MLP (512) → 512-D embedding

Conv Block: MaxPool3D → [Conv3D → Conv3D] with point-wise residual
"""
import math
import torch
import torch.nn as nn


class ConvBlock3D(nn.Module):
    """Residual Conv Block: MaxPool3D → (Conv3D x2) + point-wise shortcut."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)

        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm3d(out_ch)
        self.relu1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm3d(out_ch)

        # Point-wise (1×1×1) projection for residual
        self.shortcut = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm3d(out_ch),
        )
        self.relu_out = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(x)
        identity = self.shortcut(x)

        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu_out(out + identity)


class ImageEncoder(nn.Module):
    """
    3D CNN + Transformer encoder that maps (B, 1, D, H, W) → (B, 512).

    Architecture (paper Fig. 2):
      Conv3D(1→16) → Conv3D(16→16)
      ConvBlock(16→32) → ConvBlock(32→64) → ConvBlock(64→128) → ConvBlock(128→256)
      Flatten spatial dims → patch tokens + pos_embed
      TransformerEncoder(d=256, nhead=8, layers=1)
      1D Avg Pool → Linear(256→512)
    """

    def __init__(
        self,
        in_channels: int = 1,
        embed_dim: int = 256,
        out_dim: int = 512,
        nhead: int = 8,
        num_transformer_layers: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embed_dim = embed_dim

        # Initial two Conv3D layers
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            nn.Conv3d(16, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
        )

        # 4 residual conv blocks with channel doubling and spatial halving
        self.conv_blocks = nn.Sequential(
            ConvBlock3D(16,  32),
            ConvBlock3D(32,  64),
            ConvBlock3D(64,  128),
            ConvBlock3D(128, 256),
        )

        # Project patch features from 256 → embed_dim
        self.patch_proj = nn.Linear(256, embed_dim)

        # Positional embedding: sine-cosine (fixed), registered as buffer so it
        # is saved/loaded with the model state and requires no extra parameters.
        # Initialised lazily on first forward to accommodate arbitrary input sizes.
        self.register_buffer("_pos_embed", None, persistent=False)
        self._pos_embed_n = 0  # track last num_patches for re-init detection

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_transformer_layers)

        # Output projection: avg-pool then linear
        self.out_proj = nn.Linear(embed_dim, out_dim)

    def _get_pos_embed(self, n_patches: int, device: torch.device) -> torch.Tensor:
        """Return (1, n_patches, embed_dim) sine-cosine positional embedding."""
        if self._pos_embed_n != n_patches:
            pe = self._build_sincos_pos_embed(n_patches, self.embed_dim, device)
            self._pos_embed = pe
            self._pos_embed_n = n_patches
        return self._pos_embed

    @staticmethod
    def _build_sincos_pos_embed(n: int, d: int, device: torch.device) -> torch.Tensor:
        """Build (1, n, d) sine-cosine positional encoding."""
        pos = torch.arange(n, device=device, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d, 2, device=device, dtype=torch.float32)
            * (-math.log(10000.0) / d)
        )
        pe = torch.zeros(1, n, d, device=device)
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div[: d // 2])
        return pe

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 1, D, H, W)  e.g. (B, 1, 144, 176, 144)
        Returns:
            (B, out_dim)
        """
        B = x.shape[0]

        # CNN feature extraction
        x = self.stem(x)          # (B, 16, D, H, W)
        x = self.conv_blocks(x)   # (B, 256, D/16, H/16, W/16)

        # Reshape to patch sequence
        # x: (B, 256, d, h, w) → (B, d*h*w, 256)
        B, C, d, h, w = x.shape
        x = x.view(B, C, d * h * w).permute(0, 2, 1)  # (B, N, 256)

        # Linear projection to embed_dim
        x = self.patch_proj(x)   # (B, N, embed_dim)

        # Add positional embedding
        pos = self._get_pos_embed(x.shape[1], x.device)
        x = x + pos

        # Transformer encoder
        x = self.transformer(x)   # (B, N, embed_dim)

        # 1D average pooling over patch dimension
        x = x.mean(dim=1)         # (B, embed_dim)

        # Output projection to 512-D
        x = self.out_proj(x)      # (B, out_dim)
        return x
