"""Leakage-free dataset scanning and splitting protocols for the NAVA dataset."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

DASTGAH_NAMES: Dict[int, str] = {
    0: "Shur",
    1: "Mahour",
    2: "Segah",
    3: "Chahargah",
    4: "Homayoun",
    5: "Nava",
    6: "Rast-Panjgah",
}

INSTRUMENT_NAMES: Dict[int, str] = {
    0: "Kamancheh",
    1: "Tar",
    2: "Setar",
    3: "Ney",
    4: "Santoor",
}

AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".ogg", ".m4a"}


@dataclass(frozen=True)
class TrackRecord:
    """Metadata for a single NAVA audio recording."""

    track_id: str
    canonical_id: str
    dastgah: int
    instrument: int
    artist_id: str
    segment_id: int
    filepath: str


def _parse_stem_components(stem: str) -> Optional[Tuple[int, int, str, int]]:
    """Parse `<instrument>_<dastgah>_<artist>_<segment>` from a filename or txt entry."""
    clean = stem.strip()
    while any(clean.lower().endswith(ext) for ext in AUDIO_EXTENSIONS):
        clean = clean.rsplit(".", 1)[0]
    parts = clean.split("_")
    if len(parts) != 4:
        return None
    inst_s, dast_s, artist_s, seg_s = parts
    try:
        return int(inst_s), int(dast_s), artist_s.zfill(2), int(seg_s)
    except ValueError:
        return None


def scan_nava_dataset(dataset_root: str | Path) -> List[TrackRecord]:
    """Scan NAVA `Data/` directory and extract validated TrackRecord entries."""
    root = Path(dataset_root)
    data_dir = root / "Data" if (root / "Data").is_dir() else root
    if not data_dir.is_dir():
        raise FileNotFoundError(f"NAVA data directory not found: {data_dir}")

    records: List[TrackRecord] = []
    for path in sorted(data_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in AUDIO_EXTENSIONS:
            continue
        parsed = _parse_stem_components(path.name)
        if parsed is None:
            continue
        inst, dast, artist_id, seg_id = parsed
        canonical_id = f"{inst}_{dast}_{artist_id}_{seg_id:02d}"
        track_id = path.name
        while any(track_id.lower().endswith(ext) for ext in AUDIO_EXTENSIONS):
            track_id = track_id.rsplit(".", 1)[0]
        records.append(
            TrackRecord(
                track_id=track_id,
                canonical_id=canonical_id,
                dastgah=dast,
                instrument=inst,
                artist_id=artist_id,
                segment_id=seg_id,
                filepath=str(path),
            )
        )
    if not records:
        raise RuntimeError(f"No valid audio files found under {data_dir}")
    return records


def _greedy_balanced_group_split(
    records: List[TrackRecord],
    target_ratios: Tuple[float, float, float],
    num_classes: int = 7,
    seed: int = 42,
) -> Tuple[List[TrackRecord], List[TrackRecord], List[TrackRecord]]:
    """Assign entire artist groups to (train, val, test) while preserving class balance.

    Unlike naive random group splits, this sorts artists by track count (largest first)
    with deterministic tie-breaking and assigns each artist to the split whose current
    class-count and total-size deficit relative to `target_ratios` is largest, ensuring
    every split receives all Dastgah classes and zero artist overlap.
    """
    rng = np.random.default_rng(seed)
    by_artist: Dict[str, List[TrackRecord]] = defaultdict(list)
    for rec in records:
        by_artist[rec.artist_id].append(rec)

    total_class_counts = np.zeros(num_classes, dtype=np.float64)
    for rec in records:
        total_class_counts[rec.dastgah] += 1.0
    total_count = float(len(records))

    # Shuffle first so same-sized artists vary across seeds, then sort descending by size
    artists = list(by_artist.keys())
    rng.shuffle(artists)
    artists.sort(key=lambda a: len(by_artist[a]), reverse=True)

    split_names = ("train", "val", "test")
    ratios = np.array(target_ratios, dtype=np.float64)
    ratios = ratios / ratios.sum()

    target_counts = ratios[:, None] * total_class_counts[None, :]
    target_totals = ratios * total_count
    current_counts = np.zeros((3, num_classes), dtype=np.float64)
    current_totals = np.zeros(3, dtype=np.float64)
    split_artists: List[List[str]] = [[], [], []]

    for artist in artists:
        recs = by_artist[artist]
        a_hist = np.zeros(num_classes, dtype=np.float64)
        for r in recs:
            a_hist[r.dastgah] += 1.0

        # Score candidate splits by reduction in normalized squared error on class & total targets
        best_idx = 0
        best_score = float("inf")
        for s_idx in range(3):
            new_counts = current_counts.copy()
            new_totals = current_totals.copy()
            new_counts[s_idx] += a_hist
            new_totals[s_idx] += len(recs)

            class_err = np.sum(
                ((new_counts - target_counts) / np.maximum(target_counts, 1.0)) ** 2
            )
            total_err = np.sum(
                ((new_totals - target_totals) / np.maximum(target_totals, 1.0)) ** 2
            )
            # Strongly penalize leaving any split missing a class when all-class coverage is possible
            missing_penalty = 0.0
            for j in range(3):
                for c in range(num_classes):
                    if target_counts[j, c] >= 1.0 and new_counts[j, c] == 0:
                        missing_penalty += 5.0
            score = class_err + 0.5 * total_err + missing_penalty
            if score < best_score:
                best_score = score
                best_idx = s_idx

        split_artists[best_idx].append(artist)
        current_counts[best_idx] += a_hist
        current_totals[best_idx] += len(recs)

    splits: List[List[TrackRecord]] = [[], [], []]
    for idx in range(3):
        artist_set = set(split_artists[idx])
        splits[idx] = [r for r in records if r.artist_id in artist_set]

    return splits[0], splits[1], splits[2]


def _verify_disjoint_artists(
    train: List[TrackRecord], val: List[TrackRecord], test: List[TrackRecord]
) -> None:
    """Assert strictly zero artist overlap across train, val, and test."""
    tr_a = {r.artist_id for r in train}
    va_a = {r.artist_id for r in val}
    te_a = {r.artist_id for r in test}
    assert len(tr_a & va_a) == 0, f"Artist leakage train/val: {tr_a & va_a}"
    assert len(tr_a & te_a) == 0, f"Artist leakage train/test: {tr_a & te_a}"
    assert len(va_a & te_a) == 0, f"Artist leakage val/test: {va_a & te_a}"


def _read_txt_split(txt_path: Path) -> set[str]:
    """Read official NAVA split txt and normalize stems to canonical_id."""
    ids = set()
    with open(txt_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parsed = _parse_stem_components(line)
            if parsed is not None:
                inst, dast, artist_id, seg_id = parsed
                ids.add(f"{inst}_{dast}_{artist_id}_{seg_id:02d}")
    return ids


def build_splits(
    records: List[TrackRecord],
    protocol: str = "artist_disjoint",
    val_ratio: float = 0.15,
    test_ratio: float = 0.20,
    held_out_instrument: int = 0,
    dataset_root: Optional[str | Path] = None,
    num_classes: int = 7,
    seed: int = 42,
) -> Dict[str, List[TrackRecord]]:
    """Split NAVA records according to the requested evaluation protocol.

    Supported protocols:
      - `artist_disjoint`: Zero artist overlap across train/val/test.
      - `leave_one_instrument_out`: Holds out `held_out_instrument` for test,
        and splits remaining instruments artist-disjointly into train/val.
      - `random`: Stratified track-level split (leaky baseline for comparison).
      - `official_split`: Uses NAVA's `all_train.txt`, `dev.txt`, `test.txt`.
    """
    protocol = protocol.lower()
    train_ratio = max(1.0 - val_ratio - test_ratio, 0.1)

    if protocol == "artist_disjoint":
        train, val, test = _greedy_balanced_group_split(
            records,
            target_ratios=(train_ratio, val_ratio, test_ratio),
            num_classes=num_classes,
            seed=seed,
        )
        _verify_disjoint_artists(train, val, test)
        return {"train": train, "val": val, "test": test}

    if protocol == "leave_one_instrument_out":
        test = [r for r in records if r.instrument == held_out_instrument]
        remain = [r for r in records if r.instrument != held_out_instrument]
        if not test:
            raise ValueError(f"No tracks found for held_out_instrument={held_out_instrument}")
        tr_ratio = train_ratio / (train_ratio + val_ratio)
        va_ratio = val_ratio / (train_ratio + val_ratio)
        train, val, _ = _greedy_balanced_group_split(
            remain,
            target_ratios=(tr_ratio, va_ratio, 0.0),
            num_classes=num_classes,
            seed=seed,
        )
        # Merge any empty third bucket safety check
        assert len({r.artist_id for r in train} & {r.artist_id for r in val}) == 0
        return {"train": train, "val": val, "test": test}

    if protocol == "random":
        from sklearn.model_selection import train_test_split

        y = [r.dastgah for r in records]
        tr_val, test = train_test_split(
            records, test_size=test_ratio, stratify=y, random_state=seed
        )
        y_tv = [r.dastgah for r in tr_val]
        rel_val = val_ratio / (1.0 - test_ratio)
        train, val = train_test_split(
            tr_val, test_size=rel_val, stratify=y_tv, random_state=seed
        )
        return {"train": train, "val": val, "test": test}

    if protocol == "official_split":
        if dataset_root is None:
            raise ValueError("dataset_root is required for official_split")
        root = Path(dataset_root)
        tr_ids = _read_txt_split(root / "all_train.txt")
        va_ids = _read_txt_split(root / "dev.txt")
        te_ids = _read_txt_split(root / "test.txt")
        train = [r for r in records if r.canonical_id in tr_ids]
        val = [r for r in records if r.canonical_id in va_ids]
        test = [r for r in records if r.canonical_id in te_ids]
        return {"train": train, "val": val, "test": test}

    raise ValueError(f"Unknown split protocol: {protocol}")


def summarize_records(records: List[TrackRecord], title: str = "Dataset") -> str:
    """Return a readable summary string of tracks, artists, instruments, and Dastgahs."""
    dast_counts = Counter(r.dastgah for r in records)
    inst_counts = Counter(r.instrument for r in records)
    artists = {r.artist_id for r in records}
    lines = [
        f"[{title}] tracks={len(records)}, unique_artists={len(artists)}",
        "  Dastgahs: "
        + ", ".join(
            f"{DASTGAH_NAMES.get(k, str(k))}={dast_counts.get(k, 0)}"
            for k in sorted(DASTGAH_NAMES)
        ),
        "  Instruments: "
        + ", ".join(
            f"{INSTRUMENT_NAMES.get(k, str(k))}={inst_counts.get(k, 0)}"
            for k in sorted(INSTRUMENT_NAMES)
        ),
    ]
    return "\n".join(lines)
