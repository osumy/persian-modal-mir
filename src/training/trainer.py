"""AMP FP16 training loop, gradient accumulation, checkpointing, and evaluation."""

from __future__ import annotations

import contextlib
import gc
import json
import math
import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.evaluation.metrics_xai import compute_classification_metrics


class Trainer:
    """Manages training and validation of DualStreamPersianModalNet."""

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
        device: torch.device,
        output_dir: str | Path,
        grad_accum_steps: int = 4,
        use_amp_fp16: bool = True,
        early_stopping_patience: int = 7,
        supcon_queue_size: int = 32,
        is_distributed: bool = False,
        rank: int = 0,
    ) -> None:
        self.model = model
        self.raw_model = model.module if hasattr(model, "module") else model
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.grad_accum_steps = max(1, int(grad_accum_steps))
        self.use_amp = bool(use_amp_fp16 and device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.early_stopping_patience = early_stopping_patience
        self.supcon_queue_size = supcon_queue_size
        self.is_distributed = is_distributed
        self.rank = rank

        self.best_val_f1 = -1.0
        self.history: List[Dict[str, float]] = []

    def _save_trainable_checkpoint(self, path: Path) -> None:
        """Save only trainable parameters + non-frozen buffers for compact checkpoints."""
        trainable_names = {
            n for n, p in self.raw_model.named_parameters() if p.requires_grad
        }
        state = {
            k: v.detach().cpu()
            for k, v in self.raw_model.state_dict().items()
            if k in trainable_names or "layer_weights" in k
        }
        torch.save(state, path)

    def load_trainable_checkpoint(self, path: str | Path) -> None:
        state = torch.load(path, map_location=self.device)
        self.raw_model.load_state_dict(state, strict=False)

    def train_one_epoch(
        self, loader: DataLoader, epoch: int, sampler: Optional[object] = None
    ) -> Tuple[float, float, float]:
        self.model.train()
        # Keep frozen PESTO strictly in eval mode while allowing frontend chroma-roll during training
        self.raw_model.frontend.pesto.eval()
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)

        self.optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        total_focal = 0.0
        total_supcon = 0.0
        num_steps = 0

        # Small FIFO queue of detached embeddings to stabilize SupCon at small batch sizes
        emb_queue: Deque[torch.Tensor] = deque(maxlen=self.supcon_queue_size)
        lbl_queue: Deque[torch.Tensor] = deque(maxlen=self.supcon_queue_size)
        art_queue: Deque[str] = deque(maxlen=self.supcon_queue_size)
        inst_queue: Deque[torch.Tensor] = deque(maxlen=self.supcon_queue_size)

        pbar = tqdm(
            loader,
            desc=f"Epoch {epoch} [Train]",
            leave=False,
            disable=(self.rank != 0),
        )
        for step_idx, batch in enumerate(pbar):
            windows = batch["windows"].to(self.device, non_blocking=True)
            window_mask = batch["window_mask"].to(self.device, non_blocking=True)
            labels = batch["labels"].to(self.device, non_blocking=True)
            instruments = batch["instruments"].to(self.device, non_blocking=True)
            artist_ids = batch["artist_ids"]

            should_step = (step_idx + 1) % self.grad_accum_steps == 0 or (step_idx + 1) == len(loader)
            sync_ctx = (
                self.model.no_sync()
                if (self.is_distributed and not should_step and hasattr(self.model, "no_sync"))
                else contextlib.nullcontext()
            )

            with sync_ctx:
                with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                    out = self.model(windows, window_mask)
                    logits = out["logits"]
                    supcon_emb = out["supcon_emb"]

                    # Compute Focal + SupCon (augmenting SupCon batch with FIFO queue keys if populated)
                    l_focal = self.criterion.focal(logits, labels)
                    if len(emb_queue) > 0:
                        all_emb = torch.cat([supcon_emb, torch.stack(list(emb_queue), dim=0)], dim=0)
                        all_lbl = torch.cat([labels, torch.stack(list(lbl_queue), dim=0)], dim=0)
                        all_art = list(artist_ids) + list(art_queue)
                        all_inst = torch.cat([instruments, torch.stack(list(inst_queue), dim=0)], dim=0)
                        l_supcon = self.criterion.supcon(
                            all_emb, all_lbl, artist_ids=all_art, instruments=all_inst
                        )
                    else:
                        l_supcon = self.criterion.supcon(
                            supcon_emb, labels, artist_ids=artist_ids, instruments=instruments
                        )
                    loss = l_focal + self.criterion.supcon_weight * l_supcon
                    scaled_loss = loss / self.grad_accum_steps

                self.scaler.scale(scaled_loss).backward()

            # Enqueue detached representations for subsequent SupCon steps
            for i in range(supcon_emb.shape[0]):
                emb_queue.append(supcon_emb[i].detach())
                lbl_queue.append(labels[i].detach())
                art_queue.append(artist_ids[i])
                inst_queue.append(instruments[i].detach())

            if should_step:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.model.parameters() if p.requires_grad], max_norm=1.0
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)

            total_loss += float(loss.detach().item())
            total_focal += float(l_focal.detach().item())
            total_supcon += float(l_supcon.detach().item())
            num_steps += 1
            if self.rank == 0:
                mem_avail_gb = None
                try:
                    with open("/proc/meminfo", "r", encoding="utf-8") as mf:
                        for line in mf:
                            if line.startswith("MemAvailable:"):
                                mem_avail_gb = int(line.split()[1]) / (1024.0 * 1024.0)
                                break
                except Exception:
                    pass
                postfix = {
                    "loss": f"{total_loss / num_steps:.3f}",
                    "focal": f"{total_focal / num_steps:.3f}",
                }
                if mem_avail_gb is not None:
                    postfix["ram_free"] = f"{mem_avail_gb:.1f}G"
                pbar.set_postfix(**postfix)

        if self.scheduler is not None:
            self.scheduler.step()

        if self.is_distributed and dist.is_initialized():
            stats = torch.tensor(
                [total_loss, total_focal, total_supcon, float(num_steps)],
                dtype=torch.float64,
                device=self.device,
            )
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            total_loss, total_focal, total_supcon, num_steps = (
                float(stats[0].item()),
                float(stats[1].item()),
                float(stats[2].item()),
                int(stats[3].item()),
            )

        gc.collect()
        denom = max(1, num_steps)
        return total_loss / denom, total_focal / denom, total_supcon / denom

    @torch.no_grad()
    def evaluate(self, loader: DataLoader, split_name: str = "Val") -> Dict[str, object]:
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self.raw_model.eval()
        y_true: List[int] = []
        y_pred: List[int] = []
        instruments: List[int] = []
        track_ids: List[str] = []
        attn_list: List[np.ndarray] = []
        last_layer_weights: Optional[List[float]] = (
            self.raw_model.stream_b.normalized_layer_weights()
            .detach()
            .cpu()
            .tolist()
            if getattr(self.raw_model, "stream_b", None) is not None
            else None
        )

        for batch in tqdm(
            loader, desc=f"[{split_name}]", leave=False, disable=(self.rank != 0)
        ):
            windows = batch["windows"].to(self.device, non_blocking=True)
            window_mask = batch["window_mask"].to(self.device, non_blocking=True)
            labels = batch["labels"]

            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                out = self.raw_model(windows, window_mask)

            preds = out["logits"].argmax(dim=-1).cpu().tolist()
            attn = out["attention_weights"].cpu().numpy()
            mask_np = window_mask.cpu().numpy()
            last_layer_weights = (
                out["layer_weights"].cpu().tolist()
                if out.get("layer_weights") is not None
                else None
            )

            for i in range(len(preds)):
                y_true.append(int(labels[i].item()))
                y_pred.append(int(preds[i]))
                instruments.append(int(batch["instruments"][i].item()))
                track_ids.append(str(batch["track_ids"][i]))
                valid_len = int(mask_np[i].sum())
                attn_list.append(attn[i, :valid_len].astype(np.float32))

        if self.is_distributed and dist.is_initialized():
            local_payload = {
                "y_true": y_true,
                "y_pred": y_pred,
                "instruments": instruments,
                "track_ids": track_ids,
                "attention_weights": [a.tolist() for a in attn_list],
            }
            gathered: List[Optional[Dict[str, object]]] = [None] * dist.get_world_size()
            dist.all_gather_object(gathered, local_payload)
            if self.rank == 0:
                y_true, y_pred, instruments, track_ids, attn_list = [], [], [], [], []
                for part in gathered:
                    if not part:
                        continue
                    y_true.extend(part["y_true"])  # type: ignore[arg-type]
                    y_pred.extend(part["y_pred"])  # type: ignore[arg-type]
                    instruments.extend(part["instruments"])  # type: ignore[arg-type]
                    track_ids.extend(part["track_ids"])  # type: ignore[arg-type]
                    attn_list.extend(
                        np.asarray(w, dtype=np.float32)
                        for w in part["attention_weights"]  # type: ignore[union-attr]
                    )

        metrics = (
            compute_classification_metrics(y_true, y_pred)
            if (not self.is_distributed or self.rank == 0)
            else {}
        )
        return {
            "metrics": metrics,
            "y_true": y_true,
            "y_pred": y_pred,
            "instruments": instruments,
            "track_ids": track_ids,
            "attention_weights": attn_list,
            "layer_weights": last_layer_weights,
        }

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int,
        max_minutes: Optional[float] = None,
        train_sampler: Optional[object] = None,
    ) -> Path:
        """Train for up to `epochs`, saving best checkpoint by validation Macro-F1."""
        best_ckpt = self.output_dir / "best_model.pt"
        no_improve = 0
        start_time = time.time()

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            tr_loss, tr_focal, tr_supcon = self.train_one_epoch(
                train_loader, epoch, sampler=train_sampler
            )
            val_out = self.evaluate(val_loader, split_name="Val")
            should_stop = False
            if self.rank == 0:
                val_metrics = val_out["metrics"]
                val_acc = float(val_metrics["accuracy"])  # type: ignore[index]
                val_f1 = float(val_metrics["macro_f1"])  # type: ignore[index]
                dt = time.time() - t0

                row = {
                    "epoch": epoch,
                    "train_loss": tr_loss,
                    "train_focal": tr_focal,
                    "train_supcon": tr_supcon,
                    "val_accuracy": val_acc,
                    "val_macro_f1": val_f1,
                    "epoch_sec": dt,
                }
                self.history.append(row)
                print(
                    f"Epoch {epoch:02d}/{epochs:02d} ({dt:.1f}s) | "
                    f"Train Loss={tr_loss:.4f} (Focal={tr_focal:.4f}, SupCon={tr_supcon:.4f}) | "
                    f"Val Acc={val_acc:.4f} | Val Macro-F1={val_f1:.4f}",
                    flush=True,
                )

                if val_f1 > self.best_val_f1:
                    self.best_val_f1 = val_f1
                    self._save_trainable_checkpoint(best_ckpt)
                    no_improve = 0
                    print(
                        f"  -> Saved new best checkpoint (Val Macro-F1={val_f1:.4f})",
                        flush=True,
                    )
                else:
                    no_improve += 1

                with open(self.output_dir / "history.json", "w", encoding="utf-8") as fh:
                    json.dump(self.history, fh, indent=2)

                if no_improve >= self.early_stopping_patience:
                    print(
                        f"Early stopping triggered after {epoch} epochs "
                        f"(patience={self.early_stopping_patience})."
                    )
                    should_stop = True

                if max_minutes is not None and (time.time() - start_time) / 60.0 >= max_minutes:
                    print(f"Time budget reached ({max_minutes:.1f} min); stopping cleanly.")
                    should_stop = True

            if self.is_distributed and dist.is_initialized():
                dist.barrier()
                flag = torch.tensor([1 if should_stop else 0], dtype=torch.int64, device=self.device)
                dist.broadcast(flag, src=0)
                should_stop = bool(flag.item())

            if should_stop:
                break

        return best_ckpt
