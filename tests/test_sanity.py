"""Sanity checks for leakage-free splitting, tonic invariance, shapes/grads, and VRAM."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.augmentations import PermittedAudioAugmenter
from src.data.dataset import NavaBagDataset, collate_nava_bags, reflect_pad_to_length
from src.data.splitter import TrackRecord, build_splits, scan_nava_dataset
from src.features.pesto_maqam import (
    PestoMaqamFrontend,
    circular_cross_correlate,
    load_radif_templates,
)
from src.losses.hybrid_loss import HybridModalLoss
from src.models import (
    DualStreamPersianModalNet,
    StreamAConformer,
    StreamBCultureMERT,
)

RADIF_YAML = ROOT_DIR / "configs" / "radif_intervals.yaml"


def _make_synthetic_records(n_artists: int = 25, num_classes: int = 7) -> list[TrackRecord]:
    records: list[TrackRecord] = []
    idx = 0
    for a in range(n_artists):
        inst = a % 5
        for d in range(num_classes):
            if (a + d) % 3 == 0:
                continue
            for seg in range(2):
                aid = f"{a:02d}"
                cid = f"{inst}_{d}_{aid}_{seg:02d}"
                records.append(
                    TrackRecord(
                        track_id=cid,
                        canonical_id=cid,
                        dastgah=d,
                        instrument=inst,
                        artist_id=aid,
                        segment_id=seg,
                        filepath=f"/fake/{cid}.mp3",
                    )
                )
                idx += 1
    return records


def test_artist_disjoint_leakage() -> None:
    """Verify zero artist overlap across train/val/test and full class coverage."""
    real_root = Path("/tmp/nava_data")
    if not real_root.is_dir():
        real_root = ROOT_DIR / "data" / "NAVA"

    records = (
        scan_nava_dataset(real_root)
        if (real_root / "Data").is_dir()
        else _make_synthetic_records()
    )
    splits = build_splits(
        records, protocol="artist_disjoint", val_ratio=0.15, test_ratio=0.20, seed=42
    )
    tr_a = {r.artist_id for r in splits["train"]}
    va_a = {r.artist_id for r in splits["val"]}
    te_a = {r.artist_id for r in splits["test"]}

    assert len(tr_a & va_a) == 0
    assert len(tr_a & te_a) == 0
    assert len(va_a & te_a) == 0
    for name in ("train", "val", "test"):
        classes = {r.dastgah for r in splits[name]}
        insts = {r.instrument for r in splits[name]}
        assert len(classes) == 7, f"Split {name} missing classes: {classes}"
        assert len(insts) == 5, f"Split {name} missing instruments: {insts}"

    # Verify K-fold covers all artists cleanly without leakage or empty folds
    all_artists = {r.artist_id for r in records}
    fold_test_artists: set[str] = set()
    for fold in range(5):
        kf = build_splits(
            records,
            protocol="artist_disjoint_kfold",
            num_folds=5,
            fold_idx=fold,
            seed=42,
        )
        assert len(kf["test"]) > 0
        kf_tr = {r.artist_id for r in kf["train"]}
        kf_va = {r.artist_id for r in kf["val"]}
        kf_te = {r.artist_id for r in kf["test"]}
        assert len(kf_tr & kf_va) == 0
        assert len(kf_tr & kf_te) == 0
        assert len(kf_va & kf_te) == 0
        fold_test_artists |= kf_te
    assert fold_test_artists == all_artists

    loio = build_splits(
        records, protocol="leave_one_instrument_out", held_out_instrument=0, seed=42
    )
    assert all(r.instrument == 0 for r in loio["test"])
    assert all(r.instrument != 0 for r in loio["train"] + loio["val"])
    assert len({r.artist_id for r in loio["train"]} & {r.artist_id for r in loio["val"]}) == 0


def test_circular_correlation_invariance() -> None:
    """Prove MaqamNet circular cross-correlation max-response is tonic-invariant."""
    templates, _, bins, sigma = load_radif_templates(RADIF_YAML)
    bin_width = 1200.0 / bins
    bin_centers = torch.arange(bins, dtype=torch.float32) * bin_width

    def make_hist(shift_cents: float) -> torch.Tensor:
        # Shur dang shifted by `shift_cents`
        base_intervals = [0.0, 150.0, 300.0, 500.0, 700.0, 800.0, 1000.0]
        h = torch.zeros(bins, dtype=torch.float32)
        for c in base_intervals:
            target = (c + shift_cents) % 1200.0
            d = torch.abs(bin_centers - target)
            cd = torch.minimum(d, 1200.0 - d)
            h = h + torch.exp(-0.5 * (cd / sigma) ** 2)
        return h / (torch.norm(h, p=2) + 1e-8)

    h0 = make_hist(0.0).unsqueeze(0)
    h_shift = make_hist(340.0).unsqueeze(0)  # +340 cents transposition (17 bins)

    corr0 = circular_cross_correlate(h0, templates)        # (1, 7, 60)
    corr_s = circular_cross_correlate(h_shift, templates)  # (1, 7, 60)

    max0 = corr0.max(dim=-1).values
    max_s = corr_s.max(dim=-1).values
    assert torch.allclose(max0, max_s, atol=1e-5)
    # Shur dang (index 0) achieves the peak correlation (tied with its 5th-degree rotation Nava)
    assert max0[0, 0].item() >= max0.max().item() - 1e-5


def test_short_clip_reflect_padding() -> None:
    """Verify reflect_pad_to_length handles clips much shorter than 30s (e.g. 7.8s)."""
    short = torch.randn(16000 * 7)  # 7s -> pad to 30s (>3x length)
    padded = reflect_pad_to_length(short, 16000 * 30)
    assert padded.shape == (16000 * 30,)
    assert torch.isfinite(padded).all()


def test_forward_backward_shapes() -> None:
    """Run full dual-stream forward + HybridLoss + backward on synthetic 2x4 bags."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sr = 16000
    # Use full 30s windows on CUDA GPU; 4s windows on CPU-only environments for speed
    win_sec = 30.0 if device.type == "cuda" else 4.0
    win_len = int(sr * win_sec)

    frontend = PestoMaqamFrontend(
        radif_yaml_path=RADIF_YAML,
        sample_rate=sr,
        pesto_checkpoint="mir-1k_g7",
    )
    stream_a = StreamAConformer(
        input_dim=frontend.output_dim, d_model=128, num_layers=3, num_heads=4
    )
    stream_b = StreamBCultureMERT(
        backbone_name="ntua-slp/CultureMERT-95M",
        input_sample_rate=sr,
        target_sample_rate=24000,
        freeze_backbone=True,
        use_lora=True,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.10,
        lora_target_modules=["q_proj", "v_proj"],
        weighted_layer_sum=True,
        window_chunk_size=2,
        gradient_checkpointing=True,
    )
    # Confirm LoRA keeps CultureMERT trainable parameters < 0.8M
    sb_trainable = sum(p.numel() for p in stream_b.backbone.parameters() if p.requires_grad)
    assert sb_trainable < 800_000, f"Too many LoRA params: {sb_trainable}"

    model = DualStreamPersianModalNet(
        frontend=frontend,
        stream_a=stream_a,
        stream_b=stream_b,
        shared_dim=256,
        abmil_hidden_dim=128,
        supcon_proj_dim=128,
        num_classes=7,
    ).to(device)
    model.train()

    # Synthetic harmonic audio (2 bags, 4 windows each; bag 1 has 3 valid windows)
    t = torch.linspace(0.0, win_sec, win_len)
    tone = 0.2 * torch.sin(2.0 * math.pi * 220.0 * t)
    windows = tone.view(1, 1, -1).repeat(2, 4, 1).to(device)
    window_mask = torch.tensor(
        [[True, True, True, True], [True, True, True, False]],
        dtype=torch.bool,
        device=device,
    )
    labels = torch.tensor([0, 4], dtype=torch.long, device=device)
    instruments = torch.tensor([1, 1], dtype=torch.long, device=device)
    artist_ids = ["07", "07"]  # Same artist, different Dastgah -> hard negative test

    out = model(windows, window_mask)
    assert out["logits"].shape == (2, 7)
    assert out["supcon_emb"].shape == (2, 128)
    assert out["attention_weights"].shape == (2, 4)
    assert torch.allclose(
        out["attention_weights"].sum(dim=-1), torch.ones(2, device=device), atol=1e-4
    )
    # Masked 4th window of bag 1 must receive 0 attention
    assert out["attention_weights"][1, 3].item() == pytest.approx(0.0, abs=1e-6)

    criterion = HybridModalLoss(focal_gamma=2.0, supcon_weight=0.35, supcon_temperature=0.07)
    loss_dict = criterion(
        out["logits"], out["supcon_emb"], labels, artist_ids=artist_ids, instruments=instruments
    )
    loss_dict["loss"].backward()

    # Check gradients flow into both Stream A and Stream B LoRA/layer_weights
    assert model.stream_b.layer_weights.grad is not None
    assert model.stream_a.input_proj[1].weight.grad is not None
    assert any(
        p.grad is not None
        for n, p in model.stream_b.backbone.named_parameters()
        if p.requires_grad
    )


def test_stream_a_only_and_v11_features(tmp_path: Path) -> None:
    """Verify Stream-A-only mode (including Trainer train/eval), chroma roll, and temporal PE."""
    from torch.utils.data import DataLoader
    from src.training.trainer import Trainer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sr = 16000
    win_len = sr * 4

    frontend = PestoMaqamFrontend(
        radif_yaml_path=RADIF_YAML,
        sample_rate=sr,
        pesto_checkpoint="mir-1k_g7",
        chroma_roll_max_bins=15,
    )
    stream_a = StreamAConformer(
        input_dim=frontend.output_dim, d_model=128, num_layers=2, num_heads=4
    )
    model = DualStreamPersianModalNet(
        frontend=frontend,
        stream_a=stream_a,
        stream_b=None,
        shared_dim=128,
        abmil_hidden_dim=64,
        supcon_proj_dim=64,
        num_classes=7,
        stream_mode="stream_a_only",
        use_temporal_pe=True,
    ).to(device)
    model.train()
    assert model.frontend.training is True
    assert model.frontend.pesto.training is False

    windows = 0.2 * torch.randn(2, 3, win_len, device=device)
    mask = torch.tensor(
        [[True, True, True], [True, True, False]], dtype=torch.bool, device=device
    )
    out = model(windows, mask)
    assert out["logits"].shape == (2, 7)
    assert out["layer_weights"] is None
    assert out["attention_weights"][1, 2].item() == pytest.approx(0.0, abs=1e-6)

    loss = out["logits"].sum() + out["supcon_emb"].sum()
    loss.backward()
    assert model.stream_a.input_proj[1].weight.grad is not None
    assert model.abmil.temporal_scale.grad is not None

    # Verify Trainer train_one_epoch + evaluate end-to-end with stream_b=None
    batch_item = {
        "windows": 0.2 * torch.randn(2, win_len),
        "label": 0,
        "instrument": 1,
        "artist_id": "01",
        "track_id": "1_0_01_01",
    }
    batch_item2 = {
        "windows": 0.2 * torch.randn(2, win_len),
        "label": 1,
        "instrument": 2,
        "artist_id": "02",
        "track_id": "2_1_02_01",
    }
    loader = DataLoader([batch_item, batch_item2], batch_size=2, collate_fn=collate_nava_bags)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    trainer = Trainer(
        model=model,
        criterion=HybridModalLoss(),
        optimizer=opt,
        scheduler=None,
        device=device,
        output_dir=tmp_path,
        grad_accum_steps=1,
        use_amp_fp16=False,
    )
    tr_loss, _, _ = trainer.train_one_epoch(loader, epoch=1)
    assert math.isfinite(tr_loss)
    assert model.frontend.training is True
    assert model.frontend.pesto.training is False

    val_out = trainer.evaluate(loader, split_name="Val")
    assert val_out["layer_weights"] is None
    assert "macro_f1" in val_out["metrics"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for VRAM budget test")
def test_vram_budget_fp16() -> None:
    """Confirm FP16 forward+backward on a 30s window fits well under 2.5 GB VRAM."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda")

    frontend = PestoMaqamFrontend(radif_yaml_path=RADIF_YAML, sample_rate=16000)
    stream_a = StreamAConformer(input_dim=frontend.output_dim, d_model=128)
    stream_b = StreamBCultureMERT(
        backbone_name="ntua-slp/CultureMERT-95M",
        input_sample_rate=16000,
        target_sample_rate=24000,
        window_chunk_size=1,
        gradient_checkpointing=True,
    )
    model = DualStreamPersianModalNet(
        frontend=frontend, stream_a=stream_a, stream_b=stream_b
    ).to(device)
    model.train()

    windows = torch.randn(1, 1, 16000 * 30, device=device)
    mask = torch.ones((1, 1), dtype=torch.bool, device=device)
    labels = torch.tensor([0], dtype=torch.long, device=device)

    with torch.amp.autocast("cuda", enabled=True):
        out = model(windows, mask)
        loss = torch.nn.functional.cross_entropy(out["logits"], labels)
    loss.backward()

    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    print(f"Peak FP16 VRAM (30s window): {peak_gb:.3f} GB")
    assert peak_gb < 2.5, f"VRAM exceeded 2.5 GB budget: {peak_gb:.3f} GB"


def test_real_nava_bag_loading() -> None:
    """Verify real NAVA MP3 loading (including .mp3.mp3 and short 7.8s clips)."""
    real_root = Path("/tmp/nava_data")
    if not (real_root / "Data").is_dir():
        pytest.skip("Local NAVA dataset not present under /tmp/nava_data")

    records = scan_nava_dataset(real_root)
    short_rec = next(r for r in records if r.track_id == "4_4_00_14")
    double_ext_rec = next(r for r in records if r.filepath.endswith(".mp3.mp3"))
    aug = PermittedAudioAugmenter(enabled=True, prob=1.0)
    ds = NavaBagDataset(
        [short_rec, double_ext_rec],
        sample_rate=16000,
        window_sec=30.0,
        hop_sec=15.0,
        max_windows_per_bag=4,
        is_train=True,
        augmenter=aug,
    )
    batch = collate_nava_bags([ds[0], ds[1]])
    assert batch["windows"].shape[0] == 2
    assert batch["windows"].shape[2] == 16000 * 30
    assert batch["window_mask"].dtype == torch.bool
    assert batch["window_mask"][0, 0].item() is True

