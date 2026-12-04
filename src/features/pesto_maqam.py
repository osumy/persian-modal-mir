"""PESTO microtonal pitch contour + MaqamNet tonic-independent circular correlation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import yaml


def load_radif_templates(
    radif_yaml_path: str | Path,
) -> Tuple[torch.Tensor, List[str], int, float]:
    """Load theoretical 18-tone Radif dang templates from YAML as `(D, B)` tensor."""
    with open(radif_yaml_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    bins_per_octave = int(cfg.get("bins_per_octave", 60))
    sigma_cents = float(cfg.get("gaussian_sigma_cents", 18.0))
    dangs_dict: Dict[str, List[float]] = cfg["dangs"]

    bin_width = 1200.0 / bins_per_octave
    bin_centers = torch.arange(bins_per_octave, dtype=torch.float32) * bin_width

    names: List[str] = []
    templates: List[torch.Tensor] = []
    for name, intervals in dangs_dict.items():
        names.append(name)
        tpl = torch.zeros(bins_per_octave, dtype=torch.float32)
        for cent in intervals:
            diff = torch.abs(bin_centers - (float(cent) % 1200.0))
            circ_diff = torch.minimum(diff, 1200.0 - diff)
            tpl = tpl + torch.exp(-0.5 * (circ_diff / sigma_cents) ** 2)
        tpl = tpl / (torch.norm(tpl, p=2) + 1e-8)
        templates.append(tpl)

    return torch.stack(templates, dim=0), names, bins_per_octave, sigma_cents


def circular_cross_correlate(
    hist: torch.Tensor, templates: torch.Tensor
) -> torch.Tensor:
    """Compute circular cross-correlation via FFT between pitch histograms and dang templates.

    Args:
        hist: Tensor of shape `(..., B)` representing folded pitch-class histograms.
        templates: Tensor of shape `(D, B)` representing theoretical dang templates.

    Returns:
        Correlation tensor of shape `(..., D, B)` across all `B` candidate tonic shifts.
    """
    bins = hist.shape[-1]
    hist_f = hist.float()
    tpl_f = templates.float()

    h_fft = torch.fft.rfft(hist_f, n=bins, dim=-1)  # (..., B//2 + 1)
    t_fft = torch.fft.rfft(tpl_f, n=bins, dim=-1)   # (D, B//2 + 1)

    # Broadcast templates along leading dims of hist
    for _ in range(h_fft.dim() - 1):
        t_fft = t_fft.unsqueeze(0)
    prod = h_fft.unsqueeze(-2) * torch.conj(t_fft)
    return torch.fft.irfft(prod, n=bins, dim=-1)


class PestoMaqamFrontend(nn.Module):
    """Frozen PESTO front-end + soft microtonal histogram + MaqamNet circular correlation."""

    def __init__(
        self,
        radif_yaml_path: str | Path,
        sample_rate: int = 16000,
        pesto_checkpoint: str = "mir-1k_g7",
        pesto_step_size_ms: float = 20.0,
        subwindow_sec: float = 1.0,
        subwindow_hop_sec: float = 0.5,
        reference_hz: float = 55.0,
        chunk_size: int = 8,
        chroma_roll_max_bins: int = 0,
    ) -> None:
        super().__init__()
        from pesto import load_model

        self.sample_rate = sample_rate
        self.pesto_step_size_ms = pesto_step_size_ms
        self.reference_hz = reference_hz
        self.chunk_size = max(1, int(chunk_size))
        self.chroma_roll_max_bins = max(0, int(chroma_roll_max_bins))

        templates, dang_names, bins_per_octave, sigma_cents = load_radif_templates(
            radif_yaml_path
        )
        self.dang_names = dang_names
        self.num_dangs = templates.shape[0]
        self.bins_per_octave = bins_per_octave
        self.sigma_cents = sigma_cents

        bin_width = 1200.0 / bins_per_octave
        bin_centers = torch.arange(bins_per_octave, dtype=torch.float32) * bin_width
        self.register_buffer("bin_centers", bin_centers)
        self.register_buffer("templates", templates)  # (D, B)

        frames_per_sec = 1000.0 / pesto_step_size_ms
        self.sub_frames = max(1, int(round(subwindow_sec * frames_per_sec)))
        self.hop_frames = max(1, int(round(subwindow_hop_sec * frames_per_sec)))

        self.pesto = load_model(
            pesto_checkpoint,
            step_size=pesto_step_size_ms,
            sampling_rate=sample_rate,
        )
        for p in self.pesto.parameters():
            p.requires_grad = False
        self.pesto.eval()

    @property
    def output_dim(self) -> int:
        return self.num_dangs * self.bins_per_octave

    def train(self, mode: bool = True) -> "PestoMaqamFrontend":
        """Toggle training mode for chroma-roll augmentation while keeping PESTO frozen in eval."""
        super().train(mode)
        self.pesto.eval()
        return self

    def _forward_chunk(self, waveforms: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        self.pesto.eval()
        # Run PESTO in float32 for numerical stability under AMP autocast
        with torch.amp.autocast(device_type=waveforms.device.type, enabled=False):
            wav_fp32 = waveforms.float()
            f0_hz, conf, _ = self.pesto(
                wav_fp32, convert_to_freq=True, return_activations=False
            )

        valid = torch.isfinite(f0_hz) & (f0_hz > 25.0) & (f0_hz < 4000.0)
        safe_f0 = torch.clamp(torch.nan_to_num(f0_hz, nan=self.reference_hz), min=25.0)
        cents_mod = (1200.0 * torch.log2(safe_f0 / self.reference_hz)) % 1200.0

        # Soft Gaussian histogram per frame: (N, T_pesto, B)
        diff = torch.abs(cents_mod.unsqueeze(-1) - self.bin_centers.view(1, 1, -1))
        circ_diff = torch.minimum(diff, 1200.0 - diff)
        frame_weights = torch.exp(-0.5 * (circ_diff / self.sigma_cents) ** 2)
        frame_weights = frame_weights * (conf.clamp(min=0.0) * valid.float()).unsqueeze(-1)

        # Aggregate into 1s sub-windows with 0.5s hop
        n_frames = frame_weights.shape[1]
        if n_frames < self.sub_frames:
            sub_hist = frame_weights.sum(dim=1, keepdim=True)  # (N, 1, B)
        else:
            # unfold -> (N, T_sub, B, sub_frames)
            unfolded = frame_weights.unfold(
                dimension=1, size=self.sub_frames, step=self.hop_frames
            )
            sub_hist = unfolded.sum(dim=-1)  # (N, T_sub, B)

        sub_hist = sub_hist / (torch.norm(sub_hist, p=2, dim=-1, keepdim=True) + 1e-6)
        if self.training and self.chroma_roll_max_bins > 0:
            shifts = torch.randint(
                -self.chroma_roll_max_bins,
                self.chroma_roll_max_bins + 1,
                (sub_hist.shape[0],),
                device=sub_hist.device,
            )
            sub_hist = torch.stack(
                [torch.roll(sub_hist[i], shifts=int(shifts[i].item()), dims=-1) for i in range(sub_hist.shape[0])],
                dim=0,
            )
        corr = circular_cross_correlate(sub_hist, self.templates)  # (N, T_sub, D, B)
        corr_flat = corr.flatten(start_dim=2)  # (N, T_sub, D * B)
        return corr_flat, sub_hist

    @torch.no_grad()
    def forward(self, waveforms: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract MaqamNet correlation sequence from a batch of audio windows.

        Args:
            waveforms: `(N, L)` mono audio tensor at `self.sample_rate`.

        Returns:
            corr_seq: `(N, T_sub, D * B)` circular cross-correlation sequence.
            pitch_hist: `(N, T_sub, B)` confidence-weighted pitch-class histograms.
        """
        n_win = waveforms.shape[0]
        if n_win <= self.chunk_size:
            return self._forward_chunk(waveforms)

        corr_chunks: List[torch.Tensor] = []
        hist_chunks: List[torch.Tensor] = []
        for start in range(0, n_win, self.chunk_size):
            end = min(n_win, start + self.chunk_size)
            c_part, h_part = self._forward_chunk(waveforms[start:end])
            corr_chunks.append(c_part)
            hist_chunks.append(h_part)
        return torch.cat(corr_chunks, dim=0), torch.cat(hist_chunks, dim=0)
