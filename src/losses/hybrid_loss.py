"""Hybrid Focal + Hard-Negative Supervised Contrastive Loss for debiasing MIR."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Multi-class Focal Loss with optional inverse-frequency class weights."""

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        target_log_p = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        target_p = probs.gather(1, targets.unsqueeze(1)).squeeze(1)

        focal_factor = (1.0 - target_p) ** self.gamma
        loss = -focal_factor * target_log_p
        if self.alpha is not None:
            w = self.alpha.to(device=logits.device, dtype=logits.dtype)[targets]
            loss = loss * w
        return loss.mean()


class HardNegativeSupConLoss(nn.Module):
    """Supervised Contrastive Loss penalizing artist/instrument shortcuts.

    Pairs sharing the same Dastgah are pulled together, while pairs that share
    the same artist or instrument across DIFFERENT Dastgahs receive amplified
    negative weight (`hard_neg_weight`) in the denominator so the latent space
    cannot rely on timbre or performer identity.
    """

    def __init__(
        self, temperature: float = 0.07, hard_neg_weight: float = 2.0
    ) -> None:
        super().__init__()
        self.temperature = temperature
        self.hard_neg_weight = hard_neg_weight

    def forward(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
        artist_ids: Optional[Sequence[str]] = None,
        instruments: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        device = embeddings.device
        bsz = embeddings.shape[0]
        if bsz < 2:
            return embeddings.new_zeros(())

        emb = F.normalize(embeddings.float(), p=2, dim=-1)
        sim = torch.matmul(emb, emb.T) / self.temperature  # (B, B)

        # Mask out self-similarity
        eye = torch.eye(bsz, dtype=torch.bool, device=device)
        labels_eq = labels.unsqueeze(0) == labels.unsqueeze(1)
        pos_mask = labels_eq & (~eye)

        # Hard-negative weighting for same artist or same instrument with different Dastgah
        neg_weights = torch.ones((bsz, bsz), dtype=torch.float32, device=device)
        diff_label = ~labels_eq
        if artist_ids is not None:
            same_artist = torch.tensor(
                [[a1 == a2 for a2 in artist_ids] for a1 in artist_ids],
                dtype=torch.bool,
                device=device,
            )
            neg_weights = torch.where(
                same_artist & diff_label,
                torch.full_like(neg_weights, self.hard_neg_weight),
                neg_weights,
            )
        if instruments is not None:
            same_inst = instruments.unsqueeze(0) == instruments.unsqueeze(1)
            neg_weights = torch.where(
                same_inst & diff_label,
                torch.maximum(
                    neg_weights, torch.full_like(neg_weights, self.hard_neg_weight)
                ),
                neg_weights,
            )

        # Numerical stability: subtract row-wise max excluding self
        sim_masked = sim.masked_fill(eye, -1e4)
        logits_max = sim_masked.max(dim=1, keepdim=True).values.detach()
        logits = sim - logits_max

        exp_logits = torch.exp(logits) * (~eye).float() * neg_weights
        denom = exp_logits.sum(dim=1, keepdim=True).clamp(min=1e-8)
        log_prob = logits - torch.log(denom)

        pos_counts = pos_mask.sum(dim=1)
        valid_anchors = pos_counts > 0
        if not valid_anchors.any():
            return embeddings.new_zeros(())

        mean_log_prob_pos = (pos_mask.float() * log_prob).sum(dim=1)[
            valid_anchors
        ] / pos_counts[valid_anchors].float()
        return -mean_log_prob_pos.mean()


class HybridModalLoss(nn.Module):
    """Combined Focal Loss + Hard-Negative SupCon Loss."""

    def __init__(
        self,
        focal_gamma: float = 2.0,
        class_weights: Optional[torch.Tensor] = None,
        supcon_weight: float = 0.35,
        supcon_temperature: float = 0.07,
        hard_neg_weight: float = 2.0,
    ) -> None:
        super().__init__()
        self.focal = FocalLoss(gamma=focal_gamma, alpha=class_weights)
        self.supcon = HardNegativeSupConLoss(
            temperature=supcon_temperature, hard_neg_weight=hard_neg_weight
        )
        self.supcon_weight = supcon_weight

    def forward(
        self,
        logits: torch.Tensor,
        supcon_emb: torch.Tensor,
        labels: torch.Tensor,
        artist_ids: Optional[Sequence[str]] = None,
        instruments: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        l_focal = self.focal(logits, labels)
        l_supcon = self.supcon(
            supcon_emb, labels, artist_ids=artist_ids, instruments=instruments
        )
        total = l_focal + self.supcon_weight * l_supcon
        return {
            "loss": total,
            "focal_loss": l_focal.detach(),
            "supcon_loss": l_supcon.detach(),
        }
