# Experimental Analysis Report — Kaggle Run V10 (`Persian-Modal-MIR`)

**Experiment Date:** December 4, 2026  
**Kernel:** `amiraliaraghi/persian-modal-mir-training` (Version 10, `2× NVIDIA T4` DDP, total runtime `~4h 50m`)  
**Dataset:** NAVA Persian Classical Music Dataset (`1,785` solo recordings, `7` Dastgahs, `5` instruments)  
**Model:** Dual-Stream (`Stream A`: PESTO + FFT 7-Radif Dang Cross-Correlation + 3-Layer Conformer `128-d`; `Stream B`: `CultureMERT-95M` + LoRA `r=16` + 13-Layer Softmax Weighted Sum `768-d`) + Cross-Modal Gated Fusion (`256-d`) + Gated ABMIL + Hybrid Focal / Hard-Negative SupCon Loss  

---

## Executive Summary

1. **Both protocols completed end-to-end without error** (`artist_disjoint`: 8 epochs; `random`: 5 epochs), validating the Version 10 DDP sharded evaluation, chunked PESTO front-end (`chunk_size=8`), and chunked CultureMERT resampling/normalization fixes under T4 memory limits (`~2.48 GB` peak FP16 VRAM in sanity tests; `24.7–24.8 GB` host RAM free).
2. **Quantifying the Performer-Shortcut Gap ([protocol_comparison.json](../results/kaggle_v10/protocol_comparison.json)):**
   - Under `random` track-level splitting (where artists overlap across splits), **Test Accuracy reached `68.63%`** (**Macro-F1 = `0.6810`**, **Weighted-F1 = `0.6792`**) after only 5 epochs—and validation scores were still climbing monotonically on Epoch 5.
   - Under `artist_disjoint` splitting, **Validation Accuracy peaked at `37.05%`** (**Macro-F1 = `0.3247`**) on Epoch 5 before plateauing/overfitting, while **Test Accuracy collapsed to `17.59%`** (**Macro-F1 = `0.1364`**) with `82.7%` of all predictions collapsing onto `Rast-Panjgah` (`45.1%`) and `Mahour` (`37.6%`).
3. **Critical Root-Cause Discoveries:**
   - **Severe Split Instrument Skew in `artist_disjoint`:** Because `src/data/splitter.py` (`_greedy_balanced_group_split`) balances Dastgah counts without balancing instruments or minimum unique artists per split, `artist_disjoint/val` became **`95.3%` Setar** (`265/278`, 6 artists) while `artist_disjoint/test` became **`96.6%` Kamancheh + Ney** (`401/415`, **only `3` unique artist IDs**). Checkpoint selection therefore tuned for *Setar* and tested on *Kamancheh/Ney*.
   - **Disabled Transposition/Pitch Augmentation + Stream B Capacity Dominance:** `sox_pitch_shift_cents` was set to `[0, 0]` (zero pitch shift) and `chroma_roll_max_bins` in `configs/default_config.yaml` is unused in code. Combined with high-capacity `Stream B` (`CultureMERT-95M` `768-d` vs `Stream A` `128-d`), `Train Focal Loss` plunged to `0.0951` by Epoch 8 as the model memorized training artist acoustics/timbre and absolute tonic frequencies rather than generalizable modal interval contours.

---

## 1. Protocol & Split Composition Diagnostics

| Protocol & Split | Tracks | Unique Artists | Kamancheh | Tar | Setar | Ney | Santoor |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`artist_disjoint` / Train** | 1,092 | 30 | 142 (13.0%) | 230 (21.1%) | 170 (15.6%) | 158 (14.5%) | 392 (35.9%) |
| **`artist_disjoint` / Val** | 278 | 6 | 10 (3.6%) | 1 (0.4%) | **265 (95.3%)** | 1 (0.4%) | 1 (0.4%) |
| **`artist_disjoint` / Test** | 415 | **3** | **196 (47.2%)** | 10 (2.4%) | 3 (0.7%) | **205 (49.4%)** | 1 (0.2%) |
| **`random` / Train** | 1,160 | 37 | 227 (19.6%) | 154 (13.3%) | 287 (24.7%) | 232 (20.0%) | 260 (22.4%) |
| **`random` / Val** | 268 | 26 | 59 (22.0%) | 37 (13.8%) | 62 (23.1%) | 57 (21.3%) | 53 (19.8%) |
| **`random` / Test** | 357 | 32 | 62 (17.4%) | 50 (14.0%) | 89 (24.9%) | 75 (21.0%) | 81 (22.7%) |

![Instrument Skew and Per-Instrument Generalization](../results/kaggle_v10/analysis_plots/instrument_and_split_skew.png)

> **Key Diagnostic:** In `artist_disjoint`, sorting artist groups by size descending and optimizing only Dastgah class balance produced a near-monolithic *Setar* validation set (`95.3%`) and a 3-artist *Kamancheh/Ney* test set (`96.6%`). Any evaluation protocol where `test` consists of only 3 performers cannot separate true modal failure from 3-artist acoustic distribution shift.

---

## 2. Training Dynamics (`history.json`)

![Training Curves Comparison](../results/kaggle_v10/analysis_plots/training_curves.png)

### `artist_disjoint` Trajectory (8 Epochs, Best Checkpoint = Epoch 5)
| Epoch | Train Loss | Train Focal | Train SupCon | Val Acc | Val Macro-F1 | Time (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 2.6506 | 1.3418 | 3.7396 | 16.55% | 0.0923 | 1432.2 |
| 2 | 2.2021 | 0.9544 | 3.5648 | 17.63% | 0.1464 | 1278.1 |
| 3 | 1.7750 | 0.6075 | 3.3357 | 25.18% | 0.2325 | 1292.1 |
| 4 | 1.4284 | 0.3882 | 2.9721 | 32.73% | 0.2981 | 1291.5 |
| **5** | **1.1778** | **0.2430** | **2.6708** | **37.05%** | **0.3247** | **1287.2** |
| 6 | 1.0166 | 0.1696 | 2.4201 | 30.94% | 0.2772 | 1286.3 |
| 7 | 0.8973 | 0.1191 | 2.2232 | 35.61% | 0.3158 | 1285.8 |
| 8 | 0.8400 | 0.0951 | 2.1282 | 34.53% | 0.3132 | 1292.1 |

### `random` Trajectory (5 Epochs, Best Checkpoint = Epoch 5)
| Epoch | Train Loss | Train Focal | Train SupCon | Val Acc | Val Macro-F1 | Time (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 2.7317 | 1.4240 | 3.7362 | 27.61% | 0.2395 | 1291.6 |
| 2 | 2.3928 | 1.1265 | 3.6180 | 41.04% | 0.4063 | 1285.0 |
| 3 | 1.8544 | 0.6839 | 3.3443 | 50.37% | 0.4904 | 1288.6 |
| 4 | 1.5352 | 0.4615 | 3.0678 | 63.43% | 0.6221 | 1289.6 |
| **5** | **1.2825** | **0.3037** | **2.7967** | **64.55%** | **0.6388** | **1324.2** |

Notice that `artist_disjoint` training Focal Loss collapsed below `0.10` while Validation Macro-F1 stalled after Epoch 5—classic overfitting to the 30 training performers. Conversely, `random` improved cleanly on every single epoch and had not yet saturated by Epoch 5.

---

## 3. Per-Dastgah, Confusion Matrix & Overlapping-Mode Analysis

![Per-Dastgah F1 and Prediction Collapse](../results/kaggle_v10/analysis_plots/per_class_f1_and_prediction_bias.png)

### Per-Dastgah Test Breakdown
| Dastgah | `artist_disjoint` Support | AD Prec | AD Recall | AD F1 | `random` Support | Rand Prec | Rand Recall | Rand F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Shur** | 64 | 0.000 | 0.000 | 0.000 | 56 | 0.808 | 0.375 | 0.512 |
| **Mahour** | 50 | 0.122 | 0.380 | 0.184 | 50 | 0.773 | 0.680 | 0.723 |
| **Segah** | 72 | 0.200 | 0.014 | 0.026 | 54 | 0.717 | 0.704 | 0.710 |
| **Chahargah** | 53 | 0.588 | 0.189 | 0.286 | 51 | 0.690 | 0.784 | 0.734 |
| **Homayoun** | 74 | 0.421 | 0.108 | 0.172 | 43 | 0.542 | 0.907 | 0.678 |
| **Nava** | 45 | 0.000 | 0.000 | 0.000 | 49 | 0.667 | 0.694 | 0.680 |
| **Rast-Panjgah** | 57 | 0.187 | 0.614 | 0.287 | 54 | 0.736 | 0.722 | 0.729 |

| Artist-Disjoint Confusion Matrix | Random Confusion Matrix |
| :---: | :---: |
| ![AD CM](../results/kaggle_v10/artist_disjoint/artist_disjoint_test_confusion_matrix.png) | ![Random CM](../results/kaggle_v10/random/random_test_confusion_matrix.png) |

### Overlapping Modal Pairs & Per-Instrument Generalization

![Overlapping Pairs and CultureMERT Layers](../results/kaggle_v10/analysis_plots/overlapping_pairs_and_xai.png)

- **`Mahour vs. Rast-Panjgah`:** Under `random`, mutual confusion was only **`2.88%`** (`pair_accuracy = 70.19%`; `3/104` cross-confusions), showing the model can distinguish their *Seyr* and modulation cues when acoustic domain shift is small. Under `artist_disjoint`, mutual confusion jumped to **`45.79%`** (`27` Mahour -> Rast-Panjgah, `22` Rast-Panjgah -> Mahour).
- **`Shur vs. Nava`:** Under `random`, `pair_accuracy = 52.38%` (`mutual_confusion_rate = 9.52%`), with asymmetric confusion (`Shur -> Nava: 9`, `Nava -> Shur: 1`). Shur remains the hardest class (`Recall = 37.5%`), likely reflecting *Nava*'s sharing of *Shur* tetrachordal intervals at higher registers.
- **Per-Instrument (`random`):** `Kamancheh` (`82.26%` Acc / `0.800` F1), `Santoor` (`72.84%` / `0.717`), `Setar` (`70.79%` / `0.694`), `Ney` (`65.33%` / `0.610`), and **`Tar` (`46.00%` / `0.376`)**. Tar suffers disproportionately even under random splits, pointing to sensitivity to plucked transient dynamics or under-representation in `random/train` (`154` tracks, smallest class).

---

## 4. Explainability (XAI) Analysis

1. **CultureMERT-95M Layer Importance** ([AD weights](../results/kaggle_v10/artist_disjoint/artist_disjoint_test_layer_weights.png), [Random weights](../results/kaggle_v10/random/random_test_layer_weights.png)):
   - Across both runs, learned softmax weights stayed close to the uniform `1/13 ≈ 0.0769` initialization (`0.0751–0.0805` in `artist_disjoint`; `0.0762–0.0788` in `random`), with a gentle upward slope in **L10–L12** (`0.0782, 0.0799, 0.0805` for AD; `0.0775, 0.0788, 0.0787` for Random).
   - **Implication:** With `dropout=0.20` and only 5–8 epochs of training on `layer_weights` (initialized at zeros), CultureMERT aggregates nearly uniformly across acoustic low/mid layers (timbre-heavy `CNN–L8`) and top semantic layers (`L10–L12`), letting low-level timbre bleed into the representation.
2. **Gated ABMIL Window Attention** ([AD attention](../results/kaggle_v10/artist_disjoint/artist_disjoint_test_abmil_attention.png), [Random attention](../results/kaggle_v10/random/random_test_abmil_attention.png)):
   - Across tracks of 20–32 windows (`~300–480s`), attention weights `a_k` range smoothly between `~0.020` and `0.065` rather than concentrating sharply on isolated *Daramad* openings or *Forud* cadences (e.g., `Track 3_4_17_06` peaks at `0.0605` mid-track around `180s`; `Track 1_4_17_09` peaks at `0.0653` around `270s`).

---

## 5. Deep Architectural Diagnosis & Actionable Roadmap (V11+)

### Why Unseen-Artist Generalization Failed (`17.59%` Test / `37.05%` Val)
1. **Protocol Flaw (`splitter.py`):** Optimizes class balance while allowing `val` = 95% Setar and `test` = 3 artists (97% Kamancheh + Ney).
2. **Stream B Timbre Dominance (`dual_stream_abmil.py`):** `Stream B` feeds `768-d` acoustic/timbral embeddings alongside `128-d` modal contour embeddings (`Stream A`) with unconstrained sigmoid gating (`g * ha + (1-g) * hb`). Without pitch transposition augmentation, `Stream B` solves training loss via performer timbre + absolute pitch shortcuts.
3. **Unused Pitch/Chroma Roll (`configs/default_config.yaml`):** `sox_pitch_shift_cents: [0, 0]` disabled time-domain pitch augmentation, and `chroma_roll_max_bins: 15` is not wired into `PestoMaqamFrontend` or `NavaBagDataset`.
4. **Hard-Negative SupCon Batch Coupling (`trainer.py`):** With `batch_size=2` per GPU and a FIFO queue of `supcon_emb`, gradient pressure flows predominantly through the two live samples in each forward step; moreover, cross-GPU queue synchronization does not occur, weakening batch-level artist-negative contrast.

### Ranked Recommendations for V11
1. **[P0 — Evaluation Integrity] Instrument-Aware K-Fold Artist-Disjoint Splitting (`src/data/splitter.py`):**
   - Add an instrument-histogram error term and a minimum-artist-count penalty (`min_artists_per_split`) to `_greedy_balanced_group_split`, and evaluate **5-Fold Artist-Disjoint Cross-Validation** (mean ± std across all 39 artists) alongside **Leave-One-Instrument-Out (LOIO)**.
   - Verify whether NAVA's numeric `artist_id` (`00..17`) collides across instruments (e.g., Kamancheh artist `17` vs Ney artist `17` vs Tar artist `17`) or identifies unique performers globally.
2. **[P0 — Tonic & Timbre Debiasing] Ablate & Re-weight Stream A vs. Stream B:**
   - **Train Stream A Alone (PESTO + FFT Radif Correlation + Conformer)** as an explicit **timbre-blind baseline** on `artist_disjoint` to measure pure microtonal modal generalization without CultureMERT's timbral leakage.
   - Actually wire **`chroma_roll_max_bins`** into `PestoMaqamFrontend` during training *or* re-enable fast GPU/CPU **time-domain pitch shifting** (`torchaudio.functional.pitch_shift` / `sox` within `±200` cents) so neither Stream A nor Stream B can memorize absolute *Kook* (tuning frequency).
   - Restrict CultureMERT LoRA / layer weights to **upper semantic layers (`L7–L12`)** (or initialize `layer_weights` away from `CNN/Emb–L5`) and add stronger regularization (`weight_decay`, LoRA dropout, and **adversarial artist/instrument gradient-reversal loss** alongside Hard-Negative SupCon).
3. **[P1 — Optimization & Checkpoint Resume] Add `--resume` + Longer Schedule for Converged Comparisons:**
   - Add `--resume-ckpt` to `scripts/run_experiment.py` (calling `trainer.load_trainable_checkpoint(...)`) and train `random` beyond Epoch 5 (where Val F1 was still climbing steeply) while tuning LR / early-stopping patience on the corrected `artist_disjoint` CV splits.
4. **[P1 — Overlapping Classes] Shur vs. Nava & Mahour vs. Rast-Panjgah:**
   - Track frame-level *Seyr* temporal trajectory statistics (comparing opening 30% *Daramad* vs middle vs closing *Forud* windows) rather than permutation-invariant bag pooling (`GatedABMIL` currently has **zero window-level positional encoding**, treating window 0 identically to window 20!). Adding window positional embeddings inside `GatedABMIL` or a light Temporal Attention layer over windows directly models *Daramad -> Awj -> Forud* modal progression, which distinguishes *Shur* from *Nava* and *Mahour* from *Rast-Panjgah*.

---

## Artifact Index
- Raw Comparison: [`results/kaggle_v10/protocol_comparison.json`](../results/kaggle_v10/protocol_comparison.json)
- Artist-Disjoint Outputs: [`results/kaggle_v10/artist_disjoint/`](../results/kaggle_v10/artist_disjoint/)
- Random Baseline Outputs: [`results/kaggle_v10/random/`](../results/kaggle_v10/random/)
- Analytical Plots Generator: [`scripts/analyze_results.py`](../scripts/analyze_results.py)
- PDF Report: [`reports/Persian_Modal_MIR_Experimental_Report.pdf`](Persian_Modal_MIR_Experimental_Report.pdf)
