"""CLI entrypoint for training and evaluating DualStreamPersianModalNet on NAVA."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import random
import sys
import traceback
from collections import Counter
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data import (
    NavaBagDataset,
    PermittedAudioAugmenter,
    build_splits,
    collate_nava_bags,
    precache_audio_files,
    scan_nava_dataset,
    summarize_records,
)
from src.evaluation.metrics_xai import evaluate_and_save_artifacts
from src.features.pesto_maqam import PestoMaqamFrontend
from src.losses.hybrid_loss import HybridModalLoss
from src.models import (
    DualStreamPersianModalNet,
    StreamAConformer,
    StreamBCultureMERT,
)
from src.training.trainer import Trainer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_inverse_class_weights(labels: list[int], num_classes: int) -> torch.Tensor:
    counts = Counter(labels)
    total = sum(counts.values())
    weights = []
    for c in range(num_classes):
        cnt = max(1, counts.get(c, 1))
        weights.append(total / (num_classes * cnt))
    w_tensor = torch.tensor(weights, dtype=torch.float32)
    return w_tensor / w_tensor.mean()


def build_model_from_config(cfg: Dict, radif_yaml: Path) -> DualStreamPersianModalNet:
    data_cfg = cfg["data"]
    sa_cfg = cfg["stream_a"]
    sb_cfg = cfg["stream_b"]
    fm_cfg = cfg["fusion_and_mil"]

    frontend = PestoMaqamFrontend(
        radif_yaml_path=radif_yaml,
        sample_rate=int(data_cfg["sample_rate"]),
        pesto_checkpoint=str(sa_cfg["pesto_checkpoint"]),
        pesto_step_size_ms=float(sa_cfg.get("pesto_step_size_ms", 20.0)),
        subwindow_sec=float(sa_cfg.get("subwindow_sec", 1.0)),
        subwindow_hop_sec=float(sa_cfg.get("subwindow_hop_sec", 0.5)),
    )
    stream_a = StreamAConformer(
        input_dim=frontend.output_dim,
        d_model=int(sa_cfg["conformer_dim"]),
        num_layers=int(sa_cfg["conformer_layers"]),
        num_heads=int(sa_cfg["conformer_heads"]),
        conv_kernel=int(sa_cfg.get("conformer_conv_kernel", 15)),
        dropout=float(sa_cfg["dropout"]),
    )
    stream_b = StreamBCultureMERT(
        backbone_name=str(sb_cfg["backbone_name"]),
        input_sample_rate=int(data_cfg["sample_rate"]),
        target_sample_rate=int(data_cfg.get("culturemert_sample_rate", 24000)),
        freeze_backbone=bool(sb_cfg["freeze_backbone"]),
        use_lora=bool(sb_cfg["use_lora"]),
        lora_r=int(sb_cfg["lora_r"]),
        lora_alpha=int(sb_cfg["lora_alpha"]),
        lora_dropout=float(sb_cfg["lora_dropout"]),
        lora_target_modules=sb_cfg["lora_target_modules"],
        weighted_layer_sum=bool(sb_cfg["weighted_layer_sum"]),
        window_chunk_size=int(sb_cfg.get("window_chunk_size", 4)),
        gradient_checkpointing=bool(sb_cfg.get("gradient_checkpointing", True)),
    )
    return DualStreamPersianModalNet(
        frontend=frontend,
        stream_a=stream_a,
        stream_b=stream_b,
        shared_dim=int(fm_cfg["shared_dim"]),
        abmil_hidden_dim=int(fm_cfg["abmil_hidden_dim"]),
        supcon_proj_dim=int(fm_cfg["supcon_proj_dim"]),
        num_classes=int(data_cfg["num_classes"]),
        dropout=float(fm_cfg["dropout"]),
    )


def run_protocol(
    cfg: Dict,
    protocol: str,
    radif_yaml: Path,
    cache_dir: Optional[str] = None,
    max_minutes: Optional[float] = None,
    rank: int = 0,
    local_rank: int = 0,
    world_size: int = 1,
) -> Dict[str, object]:
    is_distributed = world_size > 1
    set_seed(int(cfg["seed"]) + rank)
    data_cfg = cfg["data"]
    aug_cfg = cfg["augmentation"]
    tr_cfg = cfg["training"]
    loss_cfg = cfg["loss"]

    dataset_root = Path(data_cfg["dataset_root"])
    out_dir = Path(tr_cfg["output_dir"]) / protocol
    out_dir.mkdir(parents=True, exist_ok=True)

    records = scan_nava_dataset(dataset_root)
    splits = build_splits(
        records,
        protocol=protocol,
        val_ratio=float(data_cfg["val_ratio"]),
        test_ratio=float(data_cfg["test_ratio"]),
        held_out_instrument=int(data_cfg.get("held_out_instrument", 0)),
        dataset_root=dataset_root,
        num_classes=int(data_cfg["num_classes"]),
        seed=int(cfg["seed"]),
    )

    if rank == 0:
        for split_name in ("train", "val", "test"):
            print(summarize_records(splits[split_name], title=f"{protocol}/{split_name}"))

    if cache_dir is not None and rank == 0:
        precache_audio_files(
            splits["train"] + splits["val"] + splits["test"],
            target_sr=int(data_cfg["sample_rate"]),
            cache_dir=cache_dir,
            max_workers=4,
        )
    if is_distributed:
        dist.barrier()

    augmenter = PermittedAudioAugmenter(
        enabled=bool(aug_cfg["enabled"]),
        pitch_shift_cents=tuple(aug_cfg["sox_pitch_shift_cents"]),  # type: ignore[arg-type]
        time_mask_max_ratio=float(aug_cfg["time_mask_max_ratio"]),
        prob=float(aug_cfg["prob"]),
    )

    train_ds = NavaBagDataset(
        splits["train"],
        sample_rate=int(data_cfg["sample_rate"]),
        window_sec=float(data_cfg["window_sec"]),
        hop_sec=float(data_cfg["hop_sec"]),
        max_windows_per_bag=int(data_cfg["max_windows_per_bag"]),
        is_train=True,
        augmenter=augmenter,
        cache_dir=cache_dir,
    )
    val_ds = NavaBagDataset(
        splits["val"],
        sample_rate=int(data_cfg["sample_rate"]),
        window_sec=float(data_cfg["window_sec"]),
        hop_sec=float(data_cfg["hop_sec"]),
        max_windows_per_bag=data_cfg.get("eval_max_windows_per_bag"),
        is_train=False,
        cache_dir=cache_dir,
    )
    test_ds = NavaBagDataset(
        splits["test"],
        sample_rate=int(data_cfg["sample_rate"]),
        window_sec=float(data_cfg["window_sec"]),
        hop_sec=float(data_cfg["hop_sec"]),
        max_windows_per_bag=data_cfg.get("eval_max_windows_per_bag"),
        is_train=False,
        cache_dir=cache_dir,
    )

    num_workers = int(tr_cfg["num_workers"])
    use_pin_memory = torch.cuda.is_available() and num_workers > 0

    train_sampler = (
        DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True)
        if is_distributed
        else None
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=int(tr_cfg["batch_size"]),
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        collate_fn=collate_nava_bags,
        pin_memory=use_pin_memory,
    )
    val_eval_ds = (
        Subset(val_ds, list(range(rank, len(val_ds), world_size)))
        if is_distributed
        else val_ds
    )
    test_eval_ds = (
        Subset(test_ds, list(range(rank, len(test_ds), world_size)))
        if is_distributed
        else test_ds
    )

    val_loader = DataLoader(
        val_eval_ds,
        batch_size=int(tr_cfg["batch_size"]),
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_nava_bags,
        pin_memory=use_pin_memory,
    )
    test_loader = DataLoader(
        test_eval_ds,
        batch_size=int(tr_cfg["batch_size"]),
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_nava_bags,
        pin_memory=use_pin_memory,
    )

    device = (
        torch.device(f"cuda:{local_rank}")
        if (is_distributed and torch.cuda.is_available())
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = build_model_from_config(cfg, radif_yaml).to(device)
    if is_distributed:
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
        )
    raw_model = model.module if hasattr(model, "module") else model
    if rank == 0:
        trainable = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in raw_model.parameters())
        print(
            f"Model params: trainable={trainable:,} / total={total:,} "
            f"({100*trainable/total:.2f}%) | world_size={world_size}"
        )

    class_weights = compute_inverse_class_weights(
        [r.dastgah for r in splits["train"]], num_classes=int(data_cfg["num_classes"])
    )
    criterion = HybridModalLoss(
        focal_gamma=float(loss_cfg["focal_gamma"]),
        class_weights=class_weights,
        supcon_weight=float(loss_cfg["supcon_weight"]),
        supcon_temperature=float(loss_cfg["supcon_temperature"]),
    )

    stream_a_params = [p for p in raw_model.stream_a.parameters() if p.requires_grad]
    other_params = [
        p
        for n, p in raw_model.named_parameters()
        if p.requires_grad and not n.startswith("stream_a.")
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": stream_a_params, "lr": float(tr_cfg["lr_stream_a"])},
            {"params": other_params, "lr": float(tr_cfg["lr_lora_and_heads"])},
        ],
        weight_decay=float(tr_cfg["weight_decay"]),
    )
    epochs = int(tr_cfg["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=1e-6
    )

    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        output_dir=out_dir,
        grad_accum_steps=int(tr_cfg["grad_accum_steps"]),
        use_amp_fp16=bool(tr_cfg["use_amp_fp16"]),
        early_stopping_patience=int(tr_cfg.get("early_stopping_patience", 7)),
        is_distributed=is_distributed,
        rank=rank,
    )
    best_ckpt = trainer.fit(
        train_loader,
        val_loader,
        epochs=epochs,
        max_minutes=max_minutes,
        train_sampler=train_sampler,
    )
    if is_distributed:
        dist.barrier()

    saved_metrics: Dict[str, object] = {}
    trainer.load_trainable_checkpoint(best_ckpt)
    test_out = trainer.evaluate(test_loader, split_name="Test")
    if rank == 0:
        saved_metrics = evaluate_and_save_artifacts(
            y_true=test_out["y_true"],  # type: ignore[arg-type]
            y_pred=test_out["y_pred"],  # type: ignore[arg-type]
            instruments=test_out["instruments"],  # type: ignore[arg-type]
            track_ids=test_out["track_ids"],  # type: ignore[arg-type]
            attention_weights_list=test_out["attention_weights"],  # type: ignore[arg-type]
            layer_weights=test_out["layer_weights"],  # type: ignore[arg-type]
            output_dir=out_dir,
            prefix=f"{protocol}_test",
            hop_sec=float(data_cfg["hop_sec"]),
        )
        print(
            f"[{protocol}] Test Accuracy={saved_metrics['accuracy']:.4f} | "
            f"Macro-F1={saved_metrics['macro_f1']:.4f} | "
            f"Weighted-F1={saved_metrics['weighted_f1']:.4f}",
            flush=True,
        )
        print(
            "Overlapping pairs:",
            json.dumps(saved_metrics["overlapping_pairs"], indent=2),
            flush=True,
        )
    if is_distributed:
        dist.barrier()
    return saved_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Persian-Modal-MIR experiment.")
    parser.add_argument("--config", type=str, default="configs/default_config.yaml")
    parser.add_argument("--radif-config", type=str, default="configs/radif_intervals.yaml")
    parser.add_argument("--protocol", type=str, default=None)
    parser.add_argument("--compare-random", action="store_true")
    parser.add_argument("--dataset-root", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--max-minutes", type=float, default=None)
    args = parser.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_distributed = world_size > 1
    if is_distributed:
        dist.init_process_group(
            backend="nccl",
            timeout=datetime.timedelta(minutes=120),
        )
        torch.cuda.set_device(local_rank)

    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    if args.dataset_root:
        cfg["data"]["dataset_root"] = args.dataset_root
    if args.output_dir:
        cfg["training"]["output_dir"] = args.output_dir
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size
    if args.grad_accum is not None:
        cfg["training"]["grad_accum_steps"] = args.grad_accum
    if args.num_workers is not None:
        cfg["training"]["num_workers"] = args.num_workers
    if args.max_windows is not None:
        cfg["data"]["max_windows_per_bag"] = args.max_windows

    protocol = args.protocol or cfg["data"]["split_protocol"]
    radif_yaml = Path(args.radif_config)

    had_error = False
    try:
        results = {}
        results[protocol] = run_protocol(
            cfg,
            protocol=protocol,
            radif_yaml=radif_yaml,
            cache_dir=args.cache_dir,
            max_minutes=args.max_minutes,
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
        )

        if args.compare_random and protocol != "random":
            if rank == 0:
                print("\n=== Running leaky Random Split baseline for comparison ===", flush=True)
            results["random"] = run_protocol(
                cfg,
                protocol="random",
                radif_yaml=radif_yaml,
                cache_dir=args.cache_dir,
                max_minutes=args.max_minutes,
                rank=rank,
                local_rank=local_rank,
                world_size=world_size,
            )
            if rank == 0:
                summary_path = Path(cfg["training"]["output_dir"]) / "protocol_comparison.json"
                with open(summary_path, "w", encoding="utf-8") as fh:
                    json.dump(results, fh, indent=2)
                print(f"\nSaved protocol comparison to {summary_path}", flush=True)
    except BaseException:
        had_error = True
        traceback.print_exc()
        sys.stderr.flush()
        sys.stdout.flush()
        raise
    finally:
        if is_distributed and dist.is_initialized() and not had_error:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
