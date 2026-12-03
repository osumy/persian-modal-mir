"""Cross-modal fusion, Gated ABMIL (Ilse et al. 2018), and dual-head DualStream network."""

from __future__ import annotations

from typing import Dict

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
    ) -> None:
        super().__init__()
        self.proj_a = nn.Sequential(
            nn.LayerNorm(dim_a),
            nn.Linear(dim_a, shared_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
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
        self.out_proj = nn.Sequential(
            nn.LayerNorm(shared_dim),
            nn.Linear(shared_dim, shared_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, feat_a: torch.Tensor, feat_b: torch.Tensor) -> torch.Tensor:
        ha = self.proj_a(feat_a)
        hb = self.proj_b(feat_b)
        g = self.gate(torch.cat([ha, hb], dim=-1))
        fused = g * ha + (1.0 - g) * hb
        return self.out_proj(fused)


class GatedABMIL(nn.Module):
    """Gated Attention-Based Deep Multiple Instance Learning (Ilse et al., 2018)."""

    def __init__(
        self, input_dim: int = 256, hidden_dim: int = 128, dropout: float = 0.20
    ) -> None:
        super().__init__()
        self.attention_v = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.Tanh())
        self.attention_u = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.Sigmoid())
        self.dropout = nn.Dropout(dropout)
        self.attention_w = nn.Linear(hidden_dim, 1)

    def forward(
        self, bag_feats: torch.Tensor, window_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool variable-size bags `(B, W, D)` into `(B, D)` and attention `(B, W)`."""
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
    """Complete dual-stream architecture for Persian Dastgah classification."""

    def __init__(
        self,
        frontend: PestoMaqamFrontend,
        stream_a: StreamAConformer,
        stream_b: StreamBCultureMERT,
        shared_dim: int = 256,
        abmil_hidden_dim: int = 128,
        supcon_proj_dim: int = 128,
        num_classes: int = 7,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.frontend = frontend
        self.stream_a = stream_a
        self.stream_b = stream_b

        dim_a = stream_a.input_proj[1].out_features
        dim_b = stream_b.hidden_size
        self.fusion = CrossModalGatedFusion(
            dim_a=dim_a, dim_b=dim_b, shared_dim=shared_dim, dropout=dropout
        )
        self.abmil = GatedABMIL(
            input_dim=shared_dim, hidden_dim=abmil_hidden_dim, dropout=dropout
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
    ) -> Dict[str, torch.Tensor]:
        """Forward pass over padded bags `(B, W, L_win)` and boolean `window_mask` `(B, W)`."""
        b_size, max_w, win_len = windows.shape
        flat_mask = window_mask.reshape(-1)
        valid_windows = windows.reshape(-1, win_len)[flat_mask]  # (N_valid, L_win)

        # Stream A: PESTO + MaqamNet circular correlation -> Conformer
        corr_seq, _ = self.frontend(valid_windows)
        feat_a = self.stream_a(corr_seq)  # (N_valid, dim_a)

        # Stream B: CultureMERT-95M + LoRA + WeightedLayerSum
        feat_b = self.stream_b(valid_windows)  # (N_valid, dim_b)

        # Cross-modal fusion
        fused_valid = self.fusion(feat_a, feat_b)  # (N_valid, shared_dim)

        # Scatter back into (B, W, shared_dim)
        bag_feats = fused_valid.new_zeros((b_size * max_w, fused_valid.shape[-1]))
        bag_feats[flat_mask] = fused_valid
        bag_feats = bag_feats.view(b_size, max_w, -1)

        # Gated ABMIL pooling
        bag_emb, attn_weights = self.abmil(bag_feats, window_mask)
        logits = self.classifier(bag_emb)
        supcon_emb = F.normalize(self.supcon_head(bag_emb), p=2, dim=-1)

        return {
            "logits": logits,
            "supcon_emb": supcon_emb,
            "attention_weights": attn_weights,
            "bag_embedding": bag_emb,
            "layer_weights": F.softmax(self.stream_b.layer_weights, dim=0),
        }
