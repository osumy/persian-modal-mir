# Persian-Modal-MIR

**Sequence-Based, Cross-Cultural, and Performer-Debiased Persian Classical Music (Dastgah) Classification**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

`Persian-Modal-MIR` addresses the **NAVA Benchmark Paradox** in Persian Traditional Music Information Retrieval: prior global-pooling pipelines report inflated accuracies (96–98%) due to **artist/timbre shortcuts** when evaluated on overlapping-artist splits, whereas Western music foundation models (`MERT-v1-95M`) struggle on Dastgah classification (24.7%) due to 12-tone equal temperament bias and lack of microtonal / melodic-contour (*Seyr*) awareness.

This repository implements a lightweight, **dual-stream Bag-of-Windows architecture** with **Gated Attention-Based Multiple Instance Learning (Gated ABMIL)** and **Hard-Negative Supervised Contrastive Learning**, designed to train comfortably within a single **Kaggle T4 (16 GB)** GPU budget (< 2.5 GB VRAM in FP16).

---

## Architecture Overview

```text
  Audio Track (7.8s to 34+ min)
         │
         ▼  Sliding 30s Windows (15s hop, reflect-padded short clips, strided bags up to 16 windows)
  ┌──────┴──────────────────────────────────────────────────────┐
  │                                                             │
  ▼ Stream A (Microtonal & Seyr Contour)                        ▼ Stream B (Cross-Cultural Acoustic Context)
  Frozen PESTO (mir-1k_g7, 50 Hz F0 + confidence)               Resample 16 kHz -> 24 kHz + Utterance Norm
  │                                                             │
  ▼ Folded 60-bin Pitch-Class Histogram (20-cent resolution)    ▼ CultureMERT-95M (650h Greek/Turkish/Indian CPT)
  ▼ FFT Circular Cross-Correlation vs. 7 Radif Dang Templates     + LoRA Adapters (r=16, q_proj/v_proj, ~0.59M params)
  │ (Tonic-independent MaqamNet-style representation, 420-d)    ▼ Learnable Softmax Weighted Sum over 13 Hidden States
  ▼ 3-Layer Conformer Encoder (128-d)                           │ (768-d)
  └──────────────────────────┬──────────────────────────────────┘
                             ▼
               Cross-Modal Gated Fusion (256-d)
                             │
                             ▼
            Gated ABMIL Pooling (Ilse et al., 2018)
       [Identifies Daramad, characteristic Gusheh, Forud]
                             │
             ┌───────────────┴───────────────┐
             ▼                               ▼
     Classifier Head (7 Dastgahs)     SupCon Projector (128-d L2)
     Focal Loss (gamma=2.0)           Hard-Negative SupCon (temp=0.07)
                                      [Penalizes same-artist/instrument across Dastgahs]
```

---

## Key Features

- **Leakage-Free Evaluation (`src/data/splitter.py`)**:
  - `artist_disjoint`: Class-balanced greedy group splitting with strict zero-overlap assertions across `train`, `val`, and `test`.
  - `leave_one_instrument_out`: Evaluates cross-timbre generalization by holding out an entire instrument (e.g., *Kamancheh*, *Tar*, *Setar*, *Ney*, or *Santoor*).
  - `random` & `official_split`: Supported strictly as reference baselines to quantify performer-shortcut inflation.
- **Permitted Audio Augmentation (`src/data/augmentations.py`)**:
  - Time-domain pitch shifting (`SoX pitch + rate` with `torchaudio.functional.pitch_shift` fallback) within `±200` cents and light time masking—explicitly avoiding Rubberband phase artifacts, spectrogram warping, and Gaussian noise.
- **Tonic-Independent Microtonal Front-End (`src/features/pesto_maqam.py`)**:
  - Uses frozen `PESTO` (`mir-1k_g7`) pitch & confidence contours folded modulo 1200 cents at 20-cent resolution (`60` bins/octave) to capture quarter-tone intervals (*Koron* at 150c, *Sori*).
  - Computes **FFT-based circular cross-correlation** against 7 canonical 18-tone *Radif* dang templates (`configs/radif_intervals.yaml`), guaranteeing invariance to arbitrary transposition/tonic estimation errors.
- **Cross-Cultural Transfer via LoRA (`src/models/stream_b_culturemert.py`)**:
  - Adapts `ntua-slp/CultureMERT-95M` (24 kHz) using LoRA (`r=16`, `alpha=32` on `q_proj`/`v_proj`, `< 0.6M` trainable backbone parameters), learnable 13-layer softmax aggregation, and chunked gradient checkpointing.
- **Explainability (XAI) (`src/evaluation/metrics_xai.py`)**:
  - Exports confusion matrices, overlapping-mode diagnostics (*Shur vs. Nava*, *Mahour vs. Rast-Panjgah*), per-instrument breakdowns, temporal `Gated ABMIL` attention profiles, and `CultureMERT` layer importance weights.

---

## Repository Structure

```text
persian-modal-mir/
├── configs/
│   ├── default_config.yaml          # Hyperparameters, protocols, LoRA, loss, training settings
│   └── radif_intervals.yaml         # 18-tone Radif dang interval templates (in cents)
├── src/
│   ├── data/
│   │   ├── splitter.py              # Artist-disjoint, LOIO, random, and official NAVA splitters
│   │   ├── augmentations.py         # Permitted time-domain pitch shifting + time masking
│   │   └── dataset.py               # Bag-of-Windows dataset, iterative reflect padding, collation
│   ├── features/
│   │   └── pesto_maqam.py           # PESTO F0 + soft pitch histogram + FFT circular correlation
│   ├── models/
│   │   ├── stream_a_conformer.py    # 3-layer Conformer sequence encoder
│   │   ├── stream_b_culturemert.py  # CultureMERT-95M + LoRA + 13-layer weighted sum
│   │   └── dual_stream_abmil.py     # Cross-modal gated fusion + Gated ABMIL + dual heads
│   ├── losses/
│   │   └── hybrid_loss.py           # Inverse-weighted Focal Loss + Hard-Negative SupCon
│   ├── training/
│   │   └── trainer.py               # AMP FP16 trainer, grad accumulation, SupCon queue, ckpting
│   └── evaluation/
│       └── metrics_xai.py           # Macro-F1, overlapping-pair analysis, ABMIL & layer plots
├── tests/
│   └── test_sanity.py               # Leakage, tonic invariance, forward/backward, VRAM tests
├── scripts/
│   ├── download_dataset.py          # Google Drive NAVA dataset downloader & statistics reporter
│   └── run_experiment.py            # Main CLI training & evaluation entrypoint
├── notebooks/
│   ├── kaggle_train_pipeline.ipynb  # Ready-to-run Kaggle GPU notebook
│   └── kernel-metadata.json         # Kaggle CLI push metadata
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Installation
```bash
git clone https://github.com/osumy/persian-modal-mir.git
cd persian-modal-mir
pip install -r requirements.txt
```

### 2. Download the NAVA Dataset
```bash
python scripts/download_dataset.py \
  --url "https://drive.google.com/file/d/1-EFTQrF7VxZyMLy5_PtjuHfXBh505l6K/view?usp=drive_link" \
  --output-dir ./data/NAVA
```
NAVA comprises **1,785 solo recordings** across **39 unique artists**, **5 instruments** (*Kamancheh, Tar, Setar, Ney, Santoor*), and **7 Dastgahs** (*Shur, Mahour, Segah, Chahargah, Homayoun, Nava, Rast-Panjgah*), ranging from 7.8s to 34.4 minutes.

### 3. Run Sanity Checks
```bash
pytest -v tests/test_sanity.py
```

### 4. Train & Evaluate (Artist-Disjoint vs. Random Baseline)
```bash
python scripts/run_experiment.py \
  --config configs/default_config.yaml \
  --protocol artist_disjoint \
  --compare-random \
  --cache-dir ./data/nava_cache
```

### 5. Run on Kaggle GPU
```bash
kaggle kernels push -p notebooks/
```

---

## Latest Experimental Results (Kaggle Run V10)

| Protocol | Epochs | Test Accuracy | Test Macro-F1 | Test Weighted-F1 | Full Report |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`random`** (leaky artist baseline) | 5 | **68.63%** | **0.6810** | **0.6792** | [Markdown Report](reports/EXPERIMENTAL_REPORT_V10.md) |
| **`artist_disjoint`** (3 unseen test artists) | 8 (best Ep 5) | **17.59%** *(Val: 37.05%)* | **0.1364** *(Val: 0.3247)* | **0.1333** | [Scientific PDF Report](reports/Persian_Modal_MIR_Experimental_Report.pdf) |

- All V10 metrics, training histories, Kaggle plots, and analytical figures are archived in [`results/kaggle_v10/`](results/kaggle_v10/).
- See [`reports/EXPERIMENTAL_REPORT_V10.md`](reports/EXPERIMENTAL_REPORT_V10.md) and [`reports/Persian_Modal_MIR_Experimental_Report.pdf`](reports/Persian_Modal_MIR_Experimental_Report.pdf) for the complete diagnostic (including the split instrument skew finding and V11 roadmap).
