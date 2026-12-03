"""Evaluation metrics, overlapping Dastgah analysis, and Gated ABMIL XAI plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from src.data.splitter import DASTGAH_NAMES, INSTRUMENT_NAMES


OVERLAPPING_PAIRS = [
    ("Shur", "Nava", (0, 5)),
    ("Mahour", "Rast-Panjgah", (1, 6)),
]


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Optional[Dict[int, str]] = None,
) -> Dict[str, object]:
    """Compute Accuracy, Macro-F1, Weighted-F1, per-class metrics, and overlapping pair error."""
    names_map = class_names or DASTGAH_NAMES
    labels_sorted = sorted(names_map.keys())
    target_names = [names_map[i] for i in labels_sorted]

    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)

    acc = float(accuracy_score(y_t, y_p))
    macro_f1 = float(f1_score(y_t, y_p, labels=labels_sorted, average="macro", zero_division=0))
    weighted_f1 = float(
        f1_score(y_t, y_p, labels=labels_sorted, average="weighted", zero_division=0)
    )
    cm = confusion_matrix(y_t, y_p, labels=labels_sorted)
    report = classification_report(
        y_t,
        y_p,
        labels=labels_sorted,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )

    pair_analysis: Dict[str, Dict[str, float]] = {}
    for name_a, name_b, (idx_a, idx_b) in OVERLAPPING_PAIRS:
        mask_ab = (y_t == idx_a) | (y_t == idx_b)
        total_ab = int(mask_ab.sum())
        if total_ab > 0:
            a_as_b = int(((y_t == idx_a) & (y_p == idx_b)).sum())
            b_as_a = int(((y_t == idx_b) & (y_p == idx_a)).sum())
            pair_acc = float((y_t[mask_ab] == y_p[mask_ab]).mean())
            confusion_rate = float((a_as_b + b_as_a) / total_ab)
        else:
            a_as_b, b_as_a, pair_acc, confusion_rate = 0, 0, 0.0, 0.0
        pair_analysis[f"{name_a}_vs_{name_b}"] = {
            "support": total_ab,
            "pair_accuracy": pair_acc,
            "mutual_confusion_rate": confusion_rate,
            f"{name_a}_predicted_as_{name_b}": a_as_b,
            f"{name_b}_predicted_as_{name_a}": b_as_a,
        }

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "overlapping_pairs": pair_analysis,
    }


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    out_path: str | Path,
    title: str = "Persian Dastgah Confusion Matrix",
) -> None:
    """Save a normalized + raw count confusion matrix heatmap."""
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j] * 100:.1f}%)"

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        vmin=0.0,
        vmax=1.0,
        ax=ax,
    )
    ax.set_xlabel("Predicted Dastgah")
    ax.set_ylabel("True Dastgah")
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_abmil_attention(
    attention_samples: List[Dict[str, object]],
    out_path: str | Path,
    hop_sec: float = 15.0,
) -> None:
    """Plot temporal Gated ABMIL attention weights for representative test tracks."""
    if not attention_samples:
        return
    n_plots = min(6, len(attention_samples))
    fig, axes = plt.subplots(n_plots, 1, figsize=(10, 2.3 * n_plots), squeeze=False)
    for idx in range(n_plots):
        sample = attention_samples[idx]
        weights = np.asarray(sample["weights"], dtype=np.float32)
        times = np.arange(len(weights)) * hop_sec
        ax = axes[idx, 0]
        ax.bar(times, weights, width=max(4.0, hop_sec * 0.7), color="#2b6cb0", alpha=0.85)
        ax.set_ylabel("Attn $a_k$")
        ax.set_title(
            f"Track {sample['track_id']} | True: {sample['true_name']} | "
            f"Pred: {sample['pred_name']} ({sample['instrument_name']})"
        )
        ax.grid(axis="y", alpha=0.3)
    axes[-1, 0].set_xlabel("Window Start Time (seconds)")
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_layer_weights(layer_weights: Sequence[float], out_path: str | Path) -> None:
    """Plot learned softmax weights across all 13 CultureMERT-95M hidden states."""
    w = np.asarray(layer_weights, dtype=np.float32)
    labels = ["CNN/Emb"] + [f"L{i}" for i in range(1, len(w))]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(range(len(w)), w, color="#2f855a", alpha=0.88)
    ax.set_xticks(range(len(w)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Softmax Weight")
    ax.set_title("CultureMERT-95M Learned Layer Importance")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def evaluate_and_save_artifacts(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    instruments: Sequence[int],
    track_ids: Sequence[str],
    attention_weights_list: Sequence[np.ndarray],
    layer_weights: Optional[Sequence[float]],
    output_dir: str | Path,
    prefix: str = "test",
    hop_sec: float = 15.0,
) -> Dict[str, object]:
    """Compute full metrics, per-instrument accuracy, and export JSON + XAI figures."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = compute_classification_metrics(y_true, y_pred)

    # Per-instrument breakdown to verify cross-timbre robustness
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    inst_arr = np.asarray(instruments, dtype=int)
    inst_metrics: Dict[str, Dict[str, float]] = {}
    for inst_id, inst_name in INSTRUMENT_NAMES.items():
        mask = inst_arr == inst_id
        if mask.any():
            inst_metrics[inst_name] = {
                "count": int(mask.sum()),
                "accuracy": float((y_t[mask] == y_p[mask]).mean()),
                "macro_f1": float(
                    f1_score(y_t[mask], y_p[mask], average="macro", zero_division=0)
                ),
            }
    metrics["per_instrument"] = inst_metrics
    if layer_weights is not None:
        metrics["culturemert_layer_weights"] = [float(x) for x in layer_weights]

    with open(out_dir / f"{prefix}_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    class_names = [DASTGAH_NAMES[i] for i in sorted(DASTGAH_NAMES)]
    plot_confusion_matrix(
        np.asarray(metrics["confusion_matrix"]),
        class_names=class_names,
        out_path=out_dir / f"{prefix}_confusion_matrix.png",
        title=f"Persian Dastgah Confusion Matrix ({prefix})",
    )

    # Select representative multi-window tracks for ABMIL visualization
    attn_samples: List[Dict[str, object]] = []
    ranked = sorted(
        range(len(attention_weights_list)),
        key=lambda i: len(attention_weights_list[i]),
        reverse=True,
    )
    for i in ranked[:6]:
        if len(attention_weights_list[i]) >= 2:
            attn_samples.append(
                {
                    "track_id": track_ids[i],
                    "weights": attention_weights_list[i].tolist(),
                    "true_name": DASTGAH_NAMES.get(int(y_t[i]), str(y_t[i])),
                    "pred_name": DASTGAH_NAMES.get(int(y_p[i]), str(y_p[i])),
                    "instrument_name": INSTRUMENT_NAMES.get(
                        int(inst_arr[i]), str(inst_arr[i])
                    ),
                }
            )
    if attn_samples:
        plot_abmil_attention(
            attn_samples,
            out_path=out_dir / f"{prefix}_abmil_attention.png",
            hop_sec=hop_sec,
        )
        with open(out_dir / f"{prefix}_abmil_samples.json", "w", encoding="utf-8") as fh:
            json.dump(attn_samples, fh, indent=2)

    if layer_weights is not None:
        plot_layer_weights(layer_weights, out_path=out_dir / f"{prefix}_layer_weights.png")

    return metrics
