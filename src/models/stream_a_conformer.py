"""Stream A: Conformer sequence encoder for microtonal & Seyr (melodic contour) modeling."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding for Conformer sequences."""

    def __init__(self, d_model: int, max_len: int = 2048) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.shape[1]].to(dtype=x.dtype)


class ConformerFeedForward(nn.Module):
    """Macaron-style feed-forward module with SiLU activation."""

    def __init__(self, d_model: int, expansion: int = 4, dropout: float = 0.15) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * expansion),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * expansion, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConformerConvModule(nn.Module):
    """Depthwise separable convolution module capturing local modal phrasing (Seyr)."""

    def __init__(
        self, d_model: int, kernel_size: int = 15, dropout: float = 0.15
    ) -> None:
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.layer_norm = nn.LayerNorm(d_model)
        self.pointwise_in = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.depthwise = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size, padding=padding, groups=d_model
        )
        self.norm = nn.GroupNorm(num_groups=min(8, d_model), num_channels=d_model)
        self.pointwise_out = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, T, D)
        h = self.layer_norm(x).transpose(1, 2)  # (N, D, T)
        h = F.glu(self.pointwise_in(h), dim=1)
        h = F.silu(self.norm(self.depthwise(h)))
        h = self.dropout(self.pointwise_out(h)).transpose(1, 2)
        return h


class ConformerBlock(nn.Module):
    """Single Conformer block: 0.5 FFN -> MHSA -> ConvModule -> 0.5 FFN -> LayerNorm."""

    def __init__(
        self,
        d_model: int = 128,
        num_heads: int = 4,
        conv_kernel: int = 15,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.ffn1 = ConformerFeedForward(d_model, dropout=dropout)
        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.attn_drop = nn.Dropout(dropout)
        self.conv = ConformerConvModule(
            d_model, kernel_size=conv_kernel, dropout=dropout
        )
        self.ffn2 = ConformerFeedForward(d_model, dropout=dropout)
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(x)
        h = self.attn_norm(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.attn_drop(attn_out)
        x = x + self.conv(x)
        x = x + 0.5 * self.ffn2(x)
        return self.final_norm(x)


class StreamAConformer(nn.Module):
    """Encodes `(N, T_sub, D_in)` MaqamNet correlation sequences into `(N, d_model)`."""

    def __init__(
        self,
        input_dim: int = 420,
        d_model: int = 128,
        num_layers: int = 3,
        num_heads: int = 4,
        conv_kernel: int = 15,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pos_enc = PositionalEncoding(d_model)
        self.blocks = nn.ModuleList(
            [
                ConformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    conv_kernel=conv_kernel,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.pool_attn = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode sequence `(N, T_sub, input_dim)` into window embedding `(N, d_model)`."""
        h = self.pos_enc(self.input_proj(x))
        for blk in self.blocks:
            h = blk(h)
        weights = torch.softmax(self.pool_attn(h), dim=1)  # (N, T_sub, 1)
        return (weights * h).sum(dim=1)
