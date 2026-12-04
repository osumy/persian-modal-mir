"""Generate publication-grade analytical figures from Kaggle V10 experiment outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DASTGAH_ORDER = [
    "Shur",
    "Mahour",
    "Segah",
    "Chahargah",
    "Homayoun",
    "Nava",
    "Rast-Panjgah",
]
INSTRUMENT_ORDER = ["Kamancheh", "Tar", "Setar", "Ney", "Santoor"]

# Exact split distributions observed in Kaggle Version 10 training logs
SPLIT_SUMMARY: Dict[str, Dict[str, Dict[str, Any]]] = {
    "artist_disjoint": {
        "train": {
            "tracks": 1092,
            "unique_artists": 30,
            "instruments": {"Kamancheh": 142, "Tar": 230, "Setar": 170, "Ney": 158, "Santoor": 392},
        },
        "val": {
            "tracks": 278,
            "unique_artists": 6,
            "instruments": {"Kamancheh": 10, "Tar": 1, "Setar": 265, "Ney": 1, "Santoor": 1},
        },
        "test": {
            "tracks": 415,
            "unique_artists": 3,
            "instruments": {"Kamancheh": 196, "Tar": 10, "Setar": 3, "Ney": 205, "Santoor": 1},
        },
    },
    "random": {
        "train": {
            "tracks": 1160,
            "unique_artists": 37,
            "instruments": {"Kamancheh": 227, "Tar": 154, "Setar": 287, "Ney": 232, "Santoor": 260},
        },
        "val": {
            "tracks": 268,
            "unique_artists": 26,
            "instruments": {"Kamancheh": 59, "Tar": 37, "Setar": 62, "Ney": 57, "Santoor": 53},
        },
        "test": {
            "tracks": 357,
            "unique_artists": 32,
            "instruments": {"Kamancheh": 62, "Tar": 50, "Setar": 89, "Ney": 75, "Santoor": 81},
        },
    },
}


def _load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.8,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def plot_training_curves(
    hist_ad: List[Dict[str, Any]],
    hist_rand: List[Dict[str, Any]],
    out_path: Path,
) -> None:
    """Plot training loss breakdown and validation generalization trajectories."""
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4), dpi=300)

    ep_ad = [h["epoch"] for h in hist_ad]
    ep_rand = [h["epoch"] for h in hist_rand]

    # Panel 1: Focal Loss
    ax = axes[0]
    ax.plot(ep_ad, [h["train_focal"] for h in hist_ad], "o-", color="#dc2626", lw=2.2, label="Artist-Disjoint Focal")
    ax.plot(ep_rand, [h["train_focal"] for h in hist_rand], "s--", color="#2563eb", lw=2.2, label="Random Focal")
    ax.set_title("Training Focal Loss (Rapid Memorization vs. Steady Fit)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Focal Loss")
    ax.set_xticks(range(1, 9))
    ax.grid(True, alpha=0.8)
    ax.legend(frameon=True, fontsize=8.5)
    ax.annotate(
        f"Ep8 Focal = {hist_ad[-1]['train_focal']:.3f}",
        xy=(8, hist_ad[-1]["train_focal"]),
        xytext=(5.2, 0.45),
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.0},
        fontsize=8.5,
        color="#991b1b",
    )

    # Panel 2: Total & SupCon Loss
    ax = axes[1]
    ax.plot(ep_ad, [h["train_supcon"] for h in hist_ad], "o-", color="#ea580c", lw=2.0, label="AD SupCon Loss")
    ax.plot(ep_rand, [h["train_supcon"] for h in hist_rand], "s--", color="#0891b2", lw=2.0, label="Random SupCon Loss")
    ax.plot(ep_ad, [h["train_loss"] for h in hist_ad], "o:", color="#7f1d1d", lw=1.6, label="AD Total Loss")
    ax.plot(ep_rand, [h["train_loss"] for h in hist_rand], "s:", color="#1e3a8a", lw=1.6, label="Random Total Loss")
    ax.set_title("Contrastive (SupCon) & Hybrid Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_xticks(range(1, 9))
    ax.grid(True, alpha=0.8)
    ax.legend(frameon=True, fontsize=8.0)

    # Panel 3: Validation Macro-F1 & Accuracy
    ax = axes[2]
    ax.plot(ep_ad, [h["val_macro_f1"] * 100 for h in hist_ad], "o-", color="#dc2626", lw=2.2, label="Artist-Disjoint Val Macro-F1")
    ax.plot(ep_ad, [h["val_accuracy"] * 100 for h in hist_ad], "o:", color="#f87171", lw=1.6, label="Artist-Disjoint Val Acc")
    ax.plot(ep_rand, [h["val_macro_f1"] * 100 for h in hist_rand], "s-", color="#2563eb", lw=2.2, label="Random Val Macro-F1")
    ax.plot(ep_rand, [h["val_accuracy"] * 100 for h in hist_rand], "s:", color="#60a5fa", lw=1.6, label="Random Val Acc")
    ax.axhline(100.0 / 7.0, color="#64748b", ls="-.", lw=1.1, label="Random Chance (14.3%)")

    best_ad = max(hist_ad, key=lambda x: x["val_macro_f1"])
    ax.annotate(
        f"AD Peak Ep{best_ad['epoch']}: {best_ad['val_macro_f1']*100:.1f}% F1",
        xy=(best_ad["epoch"], best_ad["val_macro_f1"] * 100),
        xytext=(3.2, 19.0),
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.0},
        fontsize=8.5,
        color="#991b1b",
    )
    ax.set_title("Validation Trajectory (Plateau vs. Climbing)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score (%)")
    ax.set_xticks(range(1, 9))
    ax.set_ylim(0, 75)
    ax.grid(True, alpha=0.8)
    ax.legend(frameon=True, fontsize=7.8, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_and_collapse(
    met_ad: Dict[str, Any],
    met_rand: Dict[str, Any],
    out_path: Path,
) -> None:
    """Plot per-Dastgah F1 score comparison and artist-disjoint prediction collapse."""
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8), dpi=300)
    x = np.arange(len(DASTGAH_ORDER))
    width = 0.36

    # Left: Per-class F1
    f1_ad = [met_ad["classification_report"][d]["f1-score"] * 100 for d in DASTGAH_ORDER]
    f1_rand = [met_rand["classification_report"][d]["f1-score"] * 100 for d in DASTGAH_ORDER]

    ax = axes[0]
    b1 = ax.bar(x - width / 2, f1_ad, width, color="#dc2626", alpha=0.88, label="Artist-Disjoint Test")
    b2 = ax.bar(x + width / 2, f1_rand, width, color="#2563eb", alpha=0.88, label="Random Test")
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8, color="#991b1b")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8, color="#1e3a8a")
    ax.set_title("Per-Dastgah Test F1-Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(DASTGAH_ORDER, rotation=22, ha="right")
    ax.set_ylabel("F1-Score (%)")
    ax.set_ylim(0, 88)
    ax.grid(True, axis="y", alpha=0.8)
    ax.legend(frameon=True, fontsize=9)

    # Right: True vs Predicted distribution in Artist-Disjoint & Random (shares %)
    cm_ad = np.array(met_ad["confusion_matrix"], dtype=np.float64)
    cm_rand = np.array(met_rand["confusion_matrix"], dtype=np.float64)
    true_share_ad = cm_ad.sum(axis=1) / cm_ad.sum() * 100.0
    pred_share_ad = cm_ad.sum(axis=0) / cm_ad.sum() * 100.0
    pred_share_rand = cm_rand.sum(axis=0) / cm_rand.sum() * 100.0

    ax = axes[1]
    w3 = 0.27
    ax.bar(x - w3, true_share_ad, w3, color="#64748b", alpha=0.85, label="Ground Truth Share (AD Test)")
    b_pred_ad = ax.bar(x, pred_share_ad, w3, color="#dc2626", alpha=0.88, label="Predicted Share (Artist-Disjoint)")
    ax.bar(x + w3, pred_share_rand, w3, color="#2563eb", alpha=0.88, label="Predicted Share (Random)")

    for bar in b_pred_ad:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5, color="#991b1b")

    ax.set_title("Prediction Collapse Diagnostic (Share of Test Predictions)")
    ax.set_xticks(x)
    ax.set_xticklabels(DASTGAH_ORDER, rotation=22, ha="right")
    ax.set_ylabel("Percentage of All Test Tracks (%)")
    ax.set_ylim(0, 54)
    ax.grid(True, axis="y", alpha=0.8)
    ax.legend(frameon=True, fontsize=8.2, loc="upper left")
    ax.annotate(
        "82.7% of AD predictions collapse\nonto Mahour (37.6%) + Rast-Panjgah (45.1%)",
        xy=(6, pred_share_ad[6]),
        xytext=(1.7, 41.0),
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.1},
        bbox={"boxstyle": "round,pad=0.35", "fc": "#fef2f2", "ec": "#fca5a5"},
        fontsize=8.2,
        color="#7f1d1d",
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_instrument_and_split_skew(
    met_ad: Dict[str, Any],
    met_rand: Dict[str, Any],
    out_path: Path,
) -> None:
    """Plot split instrument composition skew and per-instrument test generalization."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8), dpi=300)

    # Left: Stacked percentage of instruments across Train/Val/Test
    splits = [
        ("AD Train\n(30 artists, n=1092)", SPLIT_SUMMARY["artist_disjoint"]["train"]["instruments"]),
        ("AD Val\n(6 artists, n=278)", SPLIT_SUMMARY["artist_disjoint"]["val"]["instruments"]),
        ("AD Test\n(3 artists, n=415)", SPLIT_SUMMARY["artist_disjoint"]["test"]["instruments"]),
        ("Rand Train\n(37 artists, n=1160)", SPLIT_SUMMARY["random"]["train"]["instruments"]),
        ("Rand Val\n(26 artists, n=268)", SPLIT_SUMMARY["random"]["val"]["instruments"]),
        ("Rand Test\n(32 artists, n=357)", SPLIT_SUMMARY["random"]["test"]["instruments"]),
    ]
    colors = {
        "Kamancheh": "#2563eb",
        "Tar": "#f59e0b",
        "Setar": "#10b981",
        "Ney": "#dc2626",
        "Santoor": "#8b5cf6",
    }

    ax = axes[0]
    y_pos = np.arange(len(splits))
    bottom = np.zeros(len(splits))
    for inst in INSTRUMENT_ORDER:
        vals = np.array([s[1][inst] / sum(s[1].values()) * 100.0 for s in splits])
        bars = ax.barh(y_pos, vals, left=bottom, height=0.62, color=colors[inst], alpha=0.9, label=inst)
        for idx, v in enumerate(vals):
            if v >= 12.0:
                ax.text(bottom[idx] + v / 2.0, y_pos[idx], f"{v:.0f}%", va="center", ha="center", color="white", fontsize=8.2, fontweight="bold")
        bottom += vals

    ax.set_yticks(y_pos)
    ax.set_yticklabels([s[0] for s in splits], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Instrument Composition (%)")
    ax.set_title("Split Instrument Skew (Root Cause of Val->Test Drop)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=5, frameon=True, fontsize=8.5)

    # Right: Per-instrument test Accuracy & Macro-F1
    ax = axes[1]
    x = np.arange(len(INSTRUMENT_ORDER))
    w = 0.25
    acc_rand = [met_rand["per_instrument"][i]["accuracy"] * 100 for i in INSTRUMENT_ORDER]
    f1_rand = [met_rand["per_instrument"][i]["macro_f1"] * 100 for i in INSTRUMENT_ORDER]
    acc_ad = [met_ad["per_instrument"][i]["accuracy"] * 100 for i in INSTRUMENT_ORDER]
    cnt_ad = [met_ad["per_instrument"][i]["count"] for i in INSTRUMENT_ORDER]
    cnt_rand = [met_rand["per_instrument"][i]["count"] for i in INSTRUMENT_ORDER]

    b1 = ax.bar(x - w, acc_ad, w, color="#dc2626", alpha=0.88, label="AD Test Accuracy")
    b2 = ax.bar(x, acc_rand, w, color="#2563eb", alpha=0.88, label="Random Test Accuracy")
    b3 = ax.bar(x + w, f1_rand, w, color="#0ea5e9", alpha=0.88, label="Random Test Macro-F1")

    for idx, bar in enumerate(b1):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2 - 0.04, h + 1.5, f"{h:.0f}%\n(n={cnt_ad[idx]})", ha="center", va="bottom", fontsize=6.6, color="#991b1b")
    for idx, bar in enumerate(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2 + 0.04, h + 1.5, f"{h:.1f}%\n(n={cnt_rand[idx]})", ha="center", va="bottom", fontsize=6.6, color="#1e3a8a")

    ax.set_title("Per-Instrument Test Generalization")
    ax.set_xticks(x)
    ax.set_xticklabels(INSTRUMENT_ORDER)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 98)
    ax.grid(True, axis="y", alpha=0.8)
    ax.legend(frameon=True, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_pairs_and_xai(
    met_ad: Dict[str, Any],
    met_rand: Dict[str, Any],
    out_path: Path,
) -> None:
    """Plot overlapping modal pair diagnostics and CultureMERT learned layer weights."""
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.5), dpi=300)

    # Left: Overlapping pairs
    ax = axes[0]
    labels = [
        "Shur vs Nava\nPair Acc",
        "Shur vs Nava\nMutual Confusion",
        "Mahour vs Rast-P.\nPair Acc",
        "Mahour vs Rast-P.\nMutual Confusion",
    ]
    p_ad = met_ad["overlapping_pairs"]
    p_rand = met_rand["overlapping_pairs"]
    vals_ad = [
        p_ad["Shur_vs_Nava"]["pair_accuracy"] * 100,
        p_ad["Shur_vs_Nava"]["mutual_confusion_rate"] * 100,
        p_ad["Mahour_vs_Rast-Panjgah"]["pair_accuracy"] * 100,
        p_ad["Mahour_vs_Rast-Panjgah"]["mutual_confusion_rate"] * 100,
    ]
    vals_rand = [
        p_rand["Shur_vs_Nava"]["pair_accuracy"] * 100,
        p_rand["Shur_vs_Nava"]["mutual_confusion_rate"] * 100,
        p_rand["Mahour_vs_Rast-Panjgah"]["pair_accuracy"] * 100,
        p_rand["Mahour_vs_Rast-Panjgah"]["mutual_confusion_rate"] * 100,
    ]
    x = np.arange(len(labels))
    w = 0.35
    b1 = ax.bar(x - w / 2, vals_ad, w, color="#dc2626", alpha=0.88, label="Artist-Disjoint")
    b2 = ax.bar(x + w / 2, vals_rand, w, color="#2563eb", alpha=0.88, label="Random")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0)

    ax.set_title("Overlapping Modal Pairs Diagnostics")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(0, 82)
    ax.grid(True, axis="y", alpha=0.8)
    ax.legend(frameon=True, fontsize=9)

    # Right: CultureMERT Layer Weights (zoomed)
    ax = axes[1]
    lw_ad = np.array(met_ad["culturemert_layer_weights"])
    lw_rand = np.array(met_rand["culturemert_layer_weights"])
    states = ["CNN"] + [f"L{i}" for i in range(1, 13)]
    xs = np.arange(len(states))

    ax.plot(xs, lw_ad, "o-", color="#dc2626", lw=2.0, label="Artist-Disjoint (Ep 5 ckpt)")
    ax.plot(xs, lw_rand, "s-", color="#2563eb", lw=2.0, label="Random (Ep 5 ckpt)")
    ax.axhline(1.0 / 13.0, color="#64748b", ls="--", lw=1.2, label=f"Uniform Baseline ({1/13:.4f})")
    ax.set_title("CultureMERT-95M Learned Layer Weights (Zoomed)")
    ax.set_xticks(xs)
    ax.set_xticklabels(states, fontsize=8.5)
    ax.set_ylabel("Softmax Weight")
    ax.set_ylim(0.074, 0.082)
    ax.grid(True, alpha=0.8)
    ax.legend(frameon=True, fontsize=8.5, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    res_dir = repo_root / "results" / "kaggle_v10"
    plots_dir = res_dir / "analysis_plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    _setup_style()
    hist_ad = _load_json(res_dir / "artist_disjoint" / "history.json")
    hist_rand = _load_json(res_dir / "random" / "history.json")
    met_ad = _load_json(res_dir / "artist_disjoint" / "artist_disjoint_test_metrics.json")
    met_rand = _load_json(res_dir / "random" / "random_test_metrics.json")

    plot_training_curves(hist_ad, hist_rand, plots_dir / "training_curves.png")
    plot_per_class_and_collapse(met_ad, met_rand, plots_dir / "per_class_f1_and_prediction_bias.png")
    plot_instrument_and_split_skew(met_ad, met_rand, plots_dir / "instrument_and_split_skew.png")
    plot_pairs_and_xai(met_ad, met_rand, plots_dir / "overlapping_pairs_and_xai.png")
    print(f"Saved analytical plots to {plots_dir}")


if __name__ == "__main__":
    main()
