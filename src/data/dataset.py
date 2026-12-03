"""Bag-of-Windows dataset and dynamic batch collation for NAVA recordings."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from tqdm import tqdm

from .augmentations import PermittedAudioAugmenter
from .splitter import TrackRecord


def reflect_pad_to_length(waveform: torch.Tensor, target_len: int) -> torch.Tensor:
    """Iteratively reflect-pad a 1D tensor until its length reaches `target_len`.

    PyTorch's `F.pad(..., mode='reflect')` fails when `pad >= input_length`.
    Iterative reflection handles arbitrarily short clips (e.g., 7.8s tracks -> 30s)
    without discontinuity artifacts.
    """
    if waveform.shape[-1] >= target_len:
        return waveform[..., :target_len]
    out = waveform
    if out.shape[-1] <= 1:
        return out.repeat(target_len)[..., :target_len]
    while out.shape[-1] < target_len:
        rev = torch.flip(out, dims=[-1])
        out = torch.cat([out, rev], dim=-1)
    return out[..., :target_len]


def load_mono_audio(
    filepath: str, target_sr: int, cache_dir: Optional[str | Path] = None
) -> torch.Tensor:
    """Load an audio file as 1D mono float32 tensor at `target_sr`.

    If `cache_dir` is provided, reads/writes `.npy` int16 cached waveforms to
    eliminate repeated MP3 decoding overhead across epochs.
    """
    src_path = Path(filepath)
    if cache_dir is not None:
        cache_path = Path(cache_dir) / f"{src_path.stem}_{target_sr}.npy"
        if cache_path.is_file():
            arr = np.load(cache_path)
            return torch.from_numpy(arr.astype(np.float32) / 32767.0)

    try:
        audio_np, orig_sr = sf.read(filepath, dtype="float32", always_2d=True)
        mono = audio_np.mean(axis=1)
        del audio_np
        if orig_sr != target_sr:
            mono = librosa.resample(mono, orig_sr=orig_sr, target_sr=target_sr)
    except Exception:
        mono, _ = librosa.load(filepath, sr=target_sr, mono=True)

    mono = np.asarray(mono, dtype=np.float32)
    if cache_dir is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        cache_path = Path(cache_dir) / f"{src_path.stem}_{target_sr}.npy"
        clipped = np.clip(mono * 32767.0, -32767.0, 32767.0).astype(np.int16)
        np.save(cache_path, clipped)

    return torch.from_numpy(mono)


def precache_audio_files(
    records: List[TrackRecord],
    target_sr: int,
    cache_dir: str | Path,
    max_workers: int = 4,
) -> None:
    """Decode and cache all audio files once as compact int16 `.npy` arrays."""
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    missing = [
        r
        for r in records
        if not (cdir / f"{Path(r.filepath).stem}_{target_sr}.npy").is_file()
    ]
    if not missing:
        return

    def _worker(rec: TrackRecord) -> None:
        load_mono_audio(rec.filepath, target_sr, cache_dir=cdir)

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        list(
            tqdm(
                ex.map(_worker, missing),
                total=len(missing),
                desc=f"Pre-caching {len(missing)} tracks @ {target_sr}Hz",
            )
        )


class NavaBagDataset(Dataset):
    """Produces variable-size Bags of sliding 30s windows for MIL training & eval."""

    def __init__(
        self,
        records: List[TrackRecord],
        sample_rate: int = 16000,
        window_sec: float = 30.0,
        hop_sec: float = 15.0,
        max_windows_per_bag: Optional[int] = 16,
        is_train: bool = True,
        augmenter: Optional[PermittedAudioAugmenter] = None,
        cache_dir: Optional[str | Path] = None,
    ) -> None:
        self.records = records
        self.sample_rate = sample_rate
        self.window_len = int(round(window_sec * sample_rate))
        self.hop_len = int(round(hop_sec * sample_rate))
        self.max_windows_per_bag = max_windows_per_bag
        self.is_train = is_train
        self.augmenter = augmenter
        self.cache_dir = cache_dir

    def __len__(self) -> int:
        return len(self.records)

    def _slice_windows(self, waveform: torch.Tensor) -> torch.Tensor:
        total_len = waveform.shape[-1]
        if total_len <= self.window_len:
            return reflect_pad_to_length(waveform, self.window_len).unsqueeze(0)

        starts = list(range(0, total_len - self.window_len + 1, self.hop_len))
        # Ensure tail coverage if the last hop didn't reach the end
        last_start = total_len - self.window_len
        if starts[-1] != last_start and (last_start - starts[-1]) >= self.hop_len // 2:
            starts.append(last_start)

        if self.max_windows_per_bag is not None and len(starts) > self.max_windows_per_bag:
            # Uniform strided sampling preserves global timeline (daramad -> gusheh -> forud)
            indices = np.linspace(0, len(starts) - 1, self.max_windows_per_bag, dtype=int)
            if self.is_train and len(starts) > self.max_windows_per_bag:
                # Add slight random jitter within stride during training
                stride = max(1, (len(starts) - 1) // self.max_windows_per_bag)
                jitter = np.random.randint(0, stride, size=len(indices))
                indices = np.clip(indices + jitter, 0, len(starts) - 1)
            starts = [starts[int(i)] for i in indices]

        windows = [waveform[s : s + self.window_len] for s in starts]
        return torch.stack(windows, dim=0)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        rec = self.records[idx]
        waveform = load_mono_audio(rec.filepath, self.sample_rate, cache_dir=self.cache_dir)
        windows = self._slice_windows(waveform)  # (W, window_len)
        del waveform

        # Slice windows first so long recordings (up to 34+ min) only augment selected windows
        if self.is_train and self.augmenter is not None:
            windows = self.augmenter(windows, self.sample_rate)

        return {
            "windows": windows,
            "label": rec.dastgah,
            "instrument": rec.instrument,
            "artist_id": rec.artist_id,
            "track_id": rec.track_id,
        }


def collate_nava_bags(batch: List[Dict[str, object]]) -> Dict[str, object]:
    """Collate variable-length bags into padded tensor `(B, W_max, L_win)` + `window_mask`."""
    batch_size = len(batch)
    max_w = max(item["windows"].shape[0] for item in batch)  # type: ignore[union-attr]
    win_len = batch[0]["windows"].shape[1]  # type: ignore[union-attr]

    padded_windows = torch.zeros((batch_size, max_w, win_len), dtype=torch.float32)
    window_mask = torch.zeros((batch_size, max_w), dtype=torch.bool)

    labels = torch.tensor([int(item["label"]) for item in batch], dtype=torch.long)
    instruments = torch.tensor([int(item["instrument"]) for item in batch], dtype=torch.long)
    artist_ids: List[str] = []
    track_ids: List[str] = []

    for i, item in enumerate(batch):
        w_tensor: torch.Tensor = item["windows"]  # type: ignore[assignment]
        n_w = w_tensor.shape[0]
        padded_windows[i, :n_w] = w_tensor
        window_mask[i, :n_w] = True
        artist_ids.append(str(item["artist_id"]))
        track_ids.append(str(item["track_id"]))

    return {
        "windows": padded_windows,
        "window_mask": window_mask,
        "labels": labels,
        "instruments": instruments,
        "artist_ids": artist_ids,
        "track_ids": track_ids,
    }
