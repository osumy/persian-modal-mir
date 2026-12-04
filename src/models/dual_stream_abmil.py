"""Cross-modal fusion, Temporal-Order Gated ABMIL (Ilse et al. 2018), and DualStream network."""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.features.pesto_maqam import PestoMaqamFrontend
from src.models.stream_a_conformer import StreamAConformer
from src.models.stream_b_culturemert import StreamBCultureMERT


class CrossModalGatedFusion(nn.Module):
    """Fuses Stream A (microtonal/Seyr) and Stream B (CultureMERT) into shared space."""

    def __init__(
        self,
        dim_a: int = 128,
        dim_b: int = 768,
        shared_dim: int = 256,
        dropout: float = 0.20,
        stream_b_dropout_prob: float = 0.0,
        stream_a_only: bool = False,
    ) -> None:
        super().__init__()
        self.stream_b_dropout_prob = float(stream_b_dropout_prob)
        self.stream_a_only = bool(stream_a_only)

        self.proj_a = nn.Sequential(
            nn.LayerNorm(dim_a),
            nn.Linear(dim_a, shared_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        if not self.stream_a_only:
            self.proj_b = nn.Sequential(
                nn.LayerNorm(dim_b),
                nn.Linear(dim_b, shared_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.gate = nn.Sequential(
                nn.Linear(shared_dim * 2, shared_dim),
                nn.Sigmoid(),
            )
        else:
            self.proj_b = None
            self.gate = None

        self.out_proj = nn.Sequential(
            nn.LayerNorm(shared_dim),
            nn.Linear(shared_dim, shared_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward_a_only(self, feat_a: torch.Tensor) -> torch.Tensor:
        """Project Stream A features cleanly without invoking Stream B parameters."""
        return self.out_proj(self.proj_a(feat_a))

    def forward(self, feat_a: torch.Tensor, feat_b: torch.Tensor) -> torch.Tensor:
        ha = self.proj_a(feat_a)
        assert self.proj_b is not None and self.gate is not None
        hb = self.proj_b(feat_b)
        if self.training and self.stream_b_dropout_prob > 0.0:
            keep = (
                torch.rand(hb.shape[0], 1, device=hb.device) >= self.stream_b_dropout_prob
            ).to(dtype=hb.dtype)
            hb = hb * keep
        g = self.gate(torch.cat([ha, hb], dim=-1))
        fused = g * ha + (1.0 - g) * hb
        return self.out_proj(fused)


class GatedABMIL(nn.Module):
    """Temporal-aware Gated Attention-Based Deep MIL (Ilse et al., 2018)."""

    def __init__(
        self,
        input_dim: int = 256,
        hidden_dim: int = 128,
        dropout: float = 0.20,
        use_temporal_pe: bool = True,
    ) -> None:
        super().__init__()
        self.use_temporal_pe = bool(use_temporal_pe)
        if self.use_temporal_pe:
            self.temporal_proj = nn.Linear(4, input_dim)
            nn.init.normal_(self.temporal_proj.weight, std=0.02)
            nn.init.zeros_(self.temporal_proj.bias)
            self.temporal_scale = nn.Parameter(torch.tensor(0.25))
        self.attention_v = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.Tanh())
        self.attention_u = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.Sigmoid())
        self.dropout = nn.Dropout(dropout)
        self.attention_w = nn.Linear(hidden_dim, 1)

    def _temporal_encoding(self, window_mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Encode normalized track progress [0..1] for Daramad -> Awj -> Forud order."""
        bsz, max_w = window_mask.shape
        device = window_mask.device
        idx = torch.arange(max_w, device=device, dtype=torch.float32).unsqueeze(0).expand(bsz, -1)
        lengths = window_mask.sum(dim=1, keepdim=True).float()
        denom = (lengths - 1.0).clamp(min=1.0)
        pos = torch.where(lengths <= 1.0, torch.full_like(idx, 0.5), idx / denom).clamp(0.0, 1.0)
        feats = torch.stack(
            [pos, pos * pos, torch.sin(math.pi * pos), torch.cos(math.pi * pos)], dim=-1
        ).to(dtype=dtype)
        pe = self.temporal_proj(feats) * window_mask.unsqueeze(-1).to(dtype=dtype)
        return self.temporal_scale.to(dtype=dtype) * pe

    def forward(
        self, bag_feats: torch.Tensor, window_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool variable-size bags `(B, W, D)` into `(B, D)` and attention `(B, W)`."""
        if self.use_temporal_pe:
            bag_feats = bag_feats + self._temporal_encoding(window_mask, bag_feats.dtype)

        v = self.attention_v(bag_feats)
        u = self.attention_u(bag_feats)
        gated = self.dropout(v * u)
        scores = self.attention_w(gated).squeeze(-1)  # (B, W)

        scores = scores.masked_fill(~window_mask, float("-inf"))
        attn_weights = torch.softmax(scores, dim=1)  # (B, W)
        attn_weights = torch.nan_to_num(attn_weights, nan=0.0)
        bag_emb = torch.bmm(attn_weights.unsqueeze(1), bag_feats).squeeze(1)  # (B, D)
        return bag_emb, attn_weights


class DualStreamPersianModalNet(nn.Module):
    """Complete dual-stream (or Stream-A-only) architecture for Persian Dastgah classification."""

    def __init__(
        self,
        frontend: PestoMaqamFrontend,
        stream_a: StreamAConformer,
        stream_b: Optional[StreamBCultureMERT] = None,
        shared_dim: int = 256,
        abmil_hidden_dim: int = 128,
        supcon_proj_dim: int = 128,
        num_classes: int = 7,
        dropout: float = 0.20,
        stream_mode: str = "dual",
        stream_b_dropout_prob: float = 0.0,
        use_temporal_pe: bool = True,
    ) -> None:
        super().__init__()
        self.frontend = frontend
        self.stream_a = stream_a
        self.stream_mode = stream_mode.lower()
        self.stream_b = stream_b if self.stream_mode != "stream_a_only" else None
        is_a_only = self.stream_b is None

        dim_a = stream_a.input_proj[1].out_features
        dim_b = self.stream_b.hidden_size if self.stream_b is not None else 768
        self.fusion = CrossModalGatedFusion(
            dim_a=dim_a,
            dim_b=dim_b,
            shared_dim=shared_dim,
            dropout=dropout,
            stream_b_dropout_prob=stream_b_dropout_prob,
            stream_a_only=is_a_only,
        )
        self.abmil = GatedABMIL(
            input_dim=shared_dim,
            hidden_dim=abmil_hidden_dim,
            dropout=dropout,
            use_temporal_pe=use_temporal_pe,
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(shared_dim),
            nn.Linear(shared_dim, shared_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(shared_dim // 2, num_classes),
        )
        self.supcon_head = nn.Sequential(
            nn.Linear(shared_dim, shared_dim),
            nn.GELU(),
            nn.Linear(shared_dim, supcon_proj_dim),
        )

    def forward(
        self, windows: torch.Tensor, window_mask: torch.Tensor
    ) -> Dict[str, Optional[torch.Tensor]]:
        """Forward pass over padded bags `(B, W, L_win)` and boolean `window_mask` `(B, W)`."""
        b_size, max_w, win_len = windows.shape
        flat_mask = window_mask.reshape(-1)
        valid_windows = windows.reshape(-1, win_len)[flat_mask]  # (N_valid, L_win)

        # Stream A: PESTO + MaqamNet circular correlation -> Conformer
        corr_seq, _ = self.frontend(valid_windows)
        feat_a = self.stream_a(corr_seq)  # (N_valid, dim_a)

        if self.stream_b is not None:
            feat_b = self.stream_b(valid_windows)  # (N_valid, dim_b)
            fused_valid = self.fusion(feat_a, feat_b)
            layer_weights: Optional[torch.Tensor] = self.stream_b.normalized_layer_weights()
        else:
            fused_valid = self.fusion.forward_a_only(feat_a)
            layer_weights = None

        # Scatter back into (B, W, shared_dim)
        bag_feats = fused_valid.new_zeros((b_size * max_w, fused_valid.shape[-1]))
        bag_feats[flat_mask] = fused_valid
        bag_feats = bag_feats.view(b_size, max_w, -1)

        # Temporal Gated ABMIL pooling
        bag_emb, attn_weights = self.abmil(bag_feats, window_mask)
        logits = self.classifier(bag_emb)
        supcon_emb = F.normalize(self.supcon_head(bag_emb), p=2, dim=-1)

        return {
            "logits": logits,
            "supcon_emb": supcon_emb,
            "attention_weights": attn_weights,
            "bag_embedding": bag_emb,
            "layer_weights": layer_weights,
        }
