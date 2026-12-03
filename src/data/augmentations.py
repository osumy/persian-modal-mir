"""Permitted audio augmentations for Persian modal music (ISMIR 2021 guidelines).

Uses time-domain pitch shifting (SoX `pitch + rate`, with `torchaudio.functional.pitch_shift`
fallback when `libsox` is unavailable) and gentle time masking. Strictly avoids Rubberband,
direct spectrogram frequency warping, Gaussian white noise, and loudness perturbation.
"""

from __future__ import annotations

import math
import random
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Tuple

import soundfile as sf
import torch
import torchaudio


def sox_time_domain_pitch_shift(
    waveform: torch.Tensor, sample_rate: int, cents: float
) -> torch.Tensor:
    """Apply label-preserving time-domain pitch shift in cents.

    Prefers `torchaudio.sox_effects.apply_effects_tensor` or the `sox` CLI when
    available, falling back cleanly to `torchaudio.functional.pitch_shift`.
    """
    if abs(cents) < 1e-3:
        return waveform

    orig_dim = waveform.dim()
    wav_2d = waveform.unsqueeze(0) if orig_dim == 1 else waveform

    # 1. Try torchaudio.sox_effects if built in this torchaudio wheel
    sox_mod = getattr(torchaudio, "sox_effects", None)
    if sox_mod is not None:
        try:
            shifted, out_sr = sox_mod.apply_effects_tensor(
                wav_2d.cpu(),
                sample_rate,
                [["pitch", f"{cents:.2f}"], ["rate", str(sample_rate)]],
            )
            if out_sr == sample_rate:
                shifted = shifted[..., : wav_2d.shape[-1]]
                if shifted.shape[-1] < wav_2d.shape[-1]:
                    shifted = torch.nn.functional.pad(
                        shifted, (0, wav_2d.shape[-1] - shifted.shape[-1])
                    )
                return shifted.squeeze(0) if orig_dim == 1 else shifted
        except Exception:
            pass

    # 2. Try `sox` CLI binary if installed on Linux/Kaggle (supports 1D or 2D (W, L) batch as channels)
    if shutil.which("sox") is not None:
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                in_p = Path(tmpdir) / "in.wav"
                out_p = Path(tmpdir) / "out.wav"
                # Write (L, W) so SoX shifts all windows in parallel in C++
                sf.write(str(in_p), wav_2d.cpu().numpy().T, sample_rate)
                subprocess.run(
                    ["sox", str(in_p), str(out_p), "pitch", f"{cents:.2f}", "rate", str(sample_rate)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                data, _ = sf.read(str(out_p), dtype="float32", always_2d=True)
                shifted = torch.from_numpy(data.T)
                if shifted.shape[-1] >= wav_2d.shape[-1]:
                    shifted = shifted[..., : wav_2d.shape[-1]]
                else:
                    shifted = torch.nn.functional.pad(
                        shifted, (0, wav_2d.shape[-1] - shifted.shape[-1])
                    )
                return shifted.squeeze(0) if orig_dim == 1 else shifted
        except Exception:
            pass

    # 3. Pure PyTorch fallback (process window-by-window to bound peak RAM)
    n_steps = cents / 100.0
    if wav_2d.shape[0] > 1:
        shifted_rows = [
            torchaudio.functional.pitch_shift(
                wav_2d[i : i + 1], sample_rate, n_steps=n_steps
            ).squeeze(0)
            for i in range(wav_2d.shape[0])
        ]
        shifted = torch.stack(shifted_rows, dim=0)
    else:
        shifted = torchaudio.functional.pitch_shift(wav_2d, sample_rate, n_steps=n_steps)
    return shifted.squeeze(0) if orig_dim == 1 else shifted


def apply_time_mask(waveform: torch.Tensor, max_ratio: float = 0.10) -> torch.Tensor:
    """Zero out a short contiguous segment of the waveform up to `max_ratio` of duration."""
    if max_ratio <= 0.0:
        return waveform
    total_len = waveform.shape[-1]
    max_len = max(1, int(math.floor(total_len * max_ratio)))
    mask_len = random.randint(1, max_len)
    start = random.randint(0, max(0, total_len - mask_len))
    out = waveform.clone()
    out[..., start : start + mask_len] = 0.0
    return out


class PermittedAudioAugmenter:
    """Applies stochastic permitted augmentations during training."""

    def __init__(
        self,
        enabled: bool = True,
        pitch_shift_cents: Tuple[float, float] = (-200.0, 200.0),
        time_mask_max_ratio: float = 0.10,
        prob: float = 0.5,
    ) -> None:
        self.enabled = enabled
        self.pitch_shift_cents = pitch_shift_cents
        self.time_mask_max_ratio = time_mask_max_ratio
        self.prob = prob

    def __call__(self, waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
        if not self.enabled or random.random() > self.prob:
            return waveform

        out = waveform
        lo, hi = self.pitch_shift_cents
        if hi > lo:
            cents = random.uniform(lo, hi)
            out = sox_time_domain_pitch_shift(out, sample_rate, cents)

        if self.time_mask_max_ratio > 0.0 and random.random() < 0.5:
            out = apply_time_mask(out, self.time_mask_max_ratio)

        return out
