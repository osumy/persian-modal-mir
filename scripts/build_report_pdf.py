"""Build a multi-page scientific analytical PDF report from Kaggle V10 outputs."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List


def _load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _fmt_pct(val: float) -> str:
    return f"{val * 100.0:.2f}%"


def _build_html(repo_root: Path) -> str:
    res = repo_root / "results" / "kaggle_v10"
    met_ad = _load_json(res / "artist_disjoint" / "artist_disjoint_test_metrics.json")
    met_rand = _load_json(res / "random" / "random_test_metrics.json")
    hist_ad: List[Dict[str, Any]] = _load_json(res / "artist_disjoint" / "history.json")
    hist_rand: List[Dict[str, Any]] = _load_json(res / "random" / "history.json")

    dastgahs = ["Shur", "Mahour", "Segah", "Chahargah", "Homayoun", "Nava", "Rast-Panjgah"]
    instruments = ["Kamancheh", "Tar", "Setar", "Ney", "Santoor"]

    per_class_rows = ""
    for d in dastgahs:
        ra = met_ad["classification_report"][d]
        rr = met_rand["classification_report"][d]
        per_class_rows += (
            f"<tr>"
            f"<td><strong>{d}</strong></td>"
            f"<td>{int(ra['support'])}</td>"
            f"<td>{ra['precision']:.3f}</td>"
            f"<td>{ra['recall']:.3f}</td>"
            f"<td>{ra['f1-score']:.3f}</td>"
            f"<td>{int(rr['support'])}</td>"
            f"<td>{rr['precision']:.3f}</td>"
            f"<td>{rr['recall']:.3f}</td>"
            f"<td><strong>{rr['f1-score']:.3f}</strong></td>"
            f"</tr>\n"
        )

    per_inst_rows = ""
    for inst in instruments:
        ia = met_ad["per_instrument"][inst]
        ir = met_rand["per_instrument"][inst]
        per_inst_rows += (
            f"<tr>"
            f"<td><strong>{inst}</strong></td>"
            f"<td>{ia['count']}</td>"
            f"<td>{_fmt_pct(ia['accuracy'])}</td>"
            f"<td>{ia['macro_f1']:.3f}</td>"
            f"<td>{ir['count']}</td>"
            f"<td>{_fmt_pct(ir['accuracy'])}</td>"
            f"<td><strong>{ir['macro_f1']:.3f}</strong></td>"
            f"</tr>\n"
        )

    hist_ad_rows = ""
    for h in hist_ad:
        cls = ' class="highlight-row"' if h["epoch"] == 5 else ""
        hist_ad_rows += (
            f"<tr{cls}><td>{h['epoch']}</td><td>{h['train_loss']:.4f}</td>"
            f"<td>{h['train_focal']:.4f}</td><td>{h['train_supcon']:.4f}</td>"
            f"<td>{_fmt_pct(h['val_accuracy'])}</td><td><strong>{h['val_macro_f1']:.4f}</strong></td>"
            f"<td>{h['epoch_sec']:.1f}s</td></tr>\n"
        )

    hist_rand_rows = ""
    for h in hist_rand:
        cls = ' class="highlight-row"' if h["epoch"] == 5 else ""
        hist_rand_rows += (
            f"<tr{cls}><td>{h['epoch']}</td><td>{h['train_loss']:.4f}</td>"
            f"<td>{h['train_focal']:.4f}</td><td>{h['train_supcon']:.4f}</td>"
            f"<td>{_fmt_pct(h['val_accuracy'])}</td><td><strong>{h['val_macro_f1']:.4f}</strong></td>"
            f"<td>{h['epoch_sec']:.1f}s</td></tr>\n"
        )

    fig_curves = (res / "analysis_plots" / "training_curves.png").resolve().as_uri()
    fig_collapse = (res / "analysis_plots" / "per_class_f1_and_prediction_bias.png").resolve().as_uri()
    fig_skew = (res / "analysis_plots" / "instrument_and_split_skew.png").resolve().as_uri()
    fig_pairs = (res / "analysis_plots" / "overlapping_pairs_and_xai.png").resolve().as_uri()
    fig_cm_ad = (res / "artist_disjoint" / "artist_disjoint_test_confusion_matrix.png").resolve().as_uri()
    fig_cm_rand = (res / "random" / "random_test_confusion_matrix.png").resolve().as_uri()
    fig_attn_ad = (res / "artist_disjoint" / "artist_disjoint_test_abmil_attention.png").resolve().as_uri()
    fig_attn_rand = (res / "random" / "random_test_abmil_attention.png").resolve().as_uri()

    p_ad = met_ad["overlapping_pairs"]
    p_rand = met_rand["overlapping_pairs"]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Persian-Modal-MIR: Experimental Analysis Report (Kaggle V10)</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 14mm 14mm 15mm 14mm;
  }}
  body {{
    font-family: "DejaVu Sans", Arial, sans-serif;
    font-size: 9.5pt;
    line-height: 1.48;
    color: #1e293b;
    margin: 0;
    padding: 0;
  }}
  .header-banner {{
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
    color: #ffffff;
    padding: 18px 22px;
    border-radius: 8px;
    margin-bottom: 14px;
  }}
  .header-banner .kicker {{
    font-size: 8pt;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    color: #93c5fd;
    margin-bottom: 4px;
  }}
  .header-banner h1 {{
    font-size: 16.5pt;
    margin: 0 0 6px 0;
    line-height: 1.22;
    color: #ffffff;
  }}
  .header-banner .subtitle {{
    font-size: 9.5pt;
    color: #e2e8f0;
    margin: 0 0 8px 0;
  }}
  .meta-bar {{
    font-size: 8pt;
    color: #cbd5e1;
    border-top: 1px solid rgba(255,255,255,0.22);
    padding-top: 6px;
  }}
  h2 {{
    font-size: 12pt;
    color: #0f172a;
    border-bottom: 2px solid #2563eb;
    padding-bottom: 3px;
    margin: 14px 0 8px 0;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10pt;
    color: #1e3a8a;
    margin: 10px 0 5px 0;
    page-break-after: avoid;
  }}
  p {{
    margin: 0 0 7px 0;
    text-align: justify;
  }}
  ul, ol {{
    margin: 4px 0 8px 0;
    padding-left: 18px;
  }}
  li {{
    margin-bottom: 4px;
  }}
  .kpi-grid {{
    display: table;
    width: 100%;
    table-layout: fixed;
    border-spacing: 8px 0;
    margin: 8px -8px 12px -8px;
  }}
  .kpi-card {{
    display: table-cell;
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-top: 3px solid #2563eb;
    border-radius: 6px;
    padding: 8px 10px;
    vertical-align: top;
  }}
  .kpi-card.alert {{
    border-top-color: #dc2626;
    background: #fef2f2;
  }}
  .kpi-card.good {{
    border-top-color: #16a34a;
    background: #f0fdf4;
  }}
  .kpi-label {{
    font-size: 7.5pt;
    text-transform: uppercase;
    color: #475569;
    font-weight: bold;
  }}
  .kpi-val {{
    font-size: 14.5pt;
    font-weight: bold;
    color: #0f172a;
    margin: 2px 0;
  }}
  .kpi-sub {{
    font-size: 7.5pt;
    color: #475569;
  }}
  .callout {{
    background: #eff6ff;
    border-left: 4px solid #2563eb;
    padding: 9px 12px;
    border-radius: 4px;
    margin: 9px 0;
    page-break-inside: avoid;
  }}
  .callout.warn {{
    background: #fef2f2;
    border-left-color: #dc2626;
  }}
  .callout-title {{
    font-weight: bold;
    font-size: 9.2pt;
    margin-bottom: 3px;
    color: #0f172a;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 7px 0 11px 0;
    font-size: 8.3pt;
    page-break-inside: avoid;
  }}
  th {{
    background: #1e293b;
    color: #ffffff;
    font-weight: bold;
    text-align: center;
    padding: 5px 6px;
    border: 1px solid #334155;
  }}
  th:first-child, td:first-child {{
    text-align: left;
  }}
  td {{
    padding: 4px 6px;
    border: 1px solid #cbd5e1;
    text-align: center;
  }}
  tr:nth-child(even) {{
    background: #f8fafc;
  }}
  tr.highlight-row {{
    background: #dbeafe !important;
    font-weight: bold;
  }}
  .fig-box {{
    text-align: center;
    margin: 9px 0 11px 0;
    page-break-inside: avoid;
  }}
  .fig-box img {{
    max-width: 100%;
    height: auto;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
  }}
  .fig-caption {{
    font-size: 8pt;
    color: #475569;
    margin-top: 4px;
    text-align: left;
  }}
  .two-col {{
    display: table;
    width: 100%;
    table-layout: fixed;
    border-spacing: 10px 0;
    margin: 6px -10px;
    page-break-inside: avoid;
  }}
  .col {{
    display: table-cell;
    vertical-align: top;
    width: 50%;
  }}
  .page-break {{
    page-break-before: always;
  }}
  code {{
    font-family: "DejaVu Sans Mono", monospace;
    font-size: 8.3pt;
    background: #f1f5f9;
    padding: 1px 4px;
    border-radius: 3px;
    color: #0f172a;
  }}
  .badge {{
    display: inline-block;
    padding: 1px 6px;
    border-radius: 3px;
    font-size: 7.5pt;
    font-weight: bold;
    color: white;
    background: #dc2626;
  }}
  .badge.p1 {{
    background: #d97706;
  }}
</style>
</head>
<body>

<div class="header-banner">
  <div class="kicker">Experimental Technical Report &amp; Root-Cause Diagnostic &bull; Run V10</div>
  <h1>Persian-Modal-MIR: Dual-Stream Performer-Debiased Persian Dastgah Classification</h1>
  <div class="subtitle">Empirical Comparison of Artist-Disjoint vs. Random Splitting on the NAVA Benchmark, Failure Mode Diagnostics, and Roadmap for Cross-Performer Generalization</div>
  <div class="meta-bar">
    Repository: <code>osumy/persian-modal-mir</code> &bull; Kernel: <code>amiraliaraghi/persian-modal-mir-training (V10)</code> &bull;
    Hardware: 2&times; NVIDIA T4 DDP (4h 50m total) &bull; Date: December 4, 2026
  </div>
</div>

<div class="kpi-grid">
  <div class="kpi-card good">
    <div class="kpi-label">Random Test (5 Epochs)</div>
    <div class="kpi-val">{_fmt_pct(met_rand['accuracy'])}</div>
    <div class="kpi-sub">Macro-F1: {met_rand['macro_f1']:.4f} &bull; Weighted-F1: {met_rand['weighted_f1']:.4f}<br/>Still climbing at Epoch 5</div>
  </div>
  <div class="kpi-card alert">
    <div class="kpi-label">Artist-Disjoint Test (8 Epochs)</div>
    <div class="kpi-val">{_fmt_pct(met_ad['accuracy'])}</div>
    <div class="kpi-sub">Macro-F1: {met_ad['macro_f1']:.4f} &bull; Weighted-F1: {met_ad['weighted_f1']:.4f}<br/>Val peak was 37.05% (Ep 5)</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Performer-Shortcut Gap</div>
    <div class="kpi-val">+51.04 pp</div>
    <div class="kpi-sub">Test Acc gap (68.63% vs 17.59%)<br/>Val Acc gap: +27.50 pp</div>
  </div>
  <div class="kpi-card alert">
    <div class="kpi-label">AD Split Structural Skew</div>
    <div class="kpi-val">3 Test Artists</div>
    <div class="kpi-sub">AD Test: 96.6% Kamancheh+Ney<br/>AD Val: 95.3% Setar (6 artists)</div>
  </div>
</div>

<h2>1. Abstract &amp; Architectural Overview</h2>
<p>
Persian classical music classification across its seven primary modal systems (<em>Dastgahs</em>: <strong>Shur, Mahour, Segah, Chahargah, Homayoun, Nava, Rast-Panjgah</strong>) presents two fundamental MIR challenges: (1) Western equal-temperament foundation models fail to distinguish microtonal intervals such as the neutral second (<em>Koron</em>, ~150 cents) and raised intervals (<em>Sori</em>), and (2) standard track-level random splits suffer from severe <strong>performer/recording shortcuts</strong> where models memorize artist timbre, studio acoustics, and fixed instrument tuning rather than melodic modal syntax (<em>Seyr</em>).
</p>
<p>
<code>Persian-Modal-MIR</code> implements a two-stream Bag-of-Windows architecture over 30-second sliding windows (15s hop, up to 6 windows/bag in training and 32 windows/bag in evaluation):
</p>
<ul>
  <li><strong>Stream A (Tonic-Independent Microtonal Contour, 128-d):</strong> Frozen <code>PESTO (mir-1k_g7)</code> extracts 50 Hz F0 and confidence contours, folded modulo 1200 cents into a 60-bin pitch-class histogram (20-cent resolution), cross-correlated via circular FFT against 7 canonical 18-tone <em>Radif</em> dang templates (<code>420-d</code>), and encoded with a 3-layer <code>Conformer</code> (4 heads, depthwise conv kernel 15).</li>
  <li><strong>Stream B (Cross-Cultural Acoustic Backbone, 768-d):</strong> Resampled 24 kHz audio feeds <code>ntua-slp/CultureMERT-95M</code> (pretrained on Greek, Turkish, and Indian modal traditions) adapted with LoRA (<code>r=16, &alpha;=32</code> on <code>q_proj, v_proj</code>) and aggregated via learnable softmax weights across all 13 hidden states (CNN embedding + 12 transformer layers).</li>
  <li><strong>Fusion, Pooling &amp; Hybrid Objective:</strong> <code>CrossModalGatedFusion</code> projects both streams to <code>256-d</code> via sigmoid gating; <code>GatedABMIL</code> pools window representations into a track embedding; dual heads optimize inverse-frequency weighted <code>FocalLoss (&gamma;=2.0)</code> + <code>0.35 &times; HardNegativeSupConLoss (&tau;=0.07)</code> using a FIFO representation queue that amplifies negatives sharing an artist or instrument across different Dastgahs.</li>
</ul>

<h2>2. Experimental Setup &amp; Split Composition Diagnostic</h2>
<p>
Both experiments ran cleanly on Kaggle <code>2&times; NVIDIA T4</code> GPUs under PyTorch DDP (effective batch size = 16 tracks via per-GPU batch 2 &times; grad accum 8 in single-GPU vs 2&times; grad accum across 2 GPUs, AMP FP16, ~21.5 min/epoch). Crucially, inspecting the logged dataset summaries from Version 10 exposes an unexpected <strong>split-level confounding artifact</strong> in the <code>artist_disjoint</code> protocol.
</p>

<table>
  <thead>
    <tr>
      <th>Protocol &amp; Split</th>
      <th>Tracks</th>
      <th>Unique Artists</th>
      <th>Kamancheh</th>
      <th>Tar</th>
      <th>Setar</th>
      <th>Ney</th>
      <th>Santoor</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><strong>artist_disjoint / Train</strong></td><td>1,092</td><td>30</td><td>142 (13.0%)</td><td>230 (21.1%)</td><td>170 (15.6%)</td><td>158 (14.5%)</td><td>392 (35.9%)</td></tr>
    <tr class="highlight-row"><td><strong>artist_disjoint / Val</strong></td><td>278</td><td>6</td><td>10 (3.6%)</td><td>1 (0.4%)</td><td><strong>265 (95.3%)</strong></td><td>1 (0.4%)</td><td>1 (0.4%)</td></tr>
    <tr class="highlight-row"><td><strong>artist_disjoint / Test</strong></td><td>415</td><td><strong>3</strong></td><td><strong>196 (47.2%)</strong></td><td>10 (2.4%)</td><td>3 (0.7%)</td><td><strong>205 (49.4%)</strong></td><td>1 (0.2%)</td></tr>
    <tr><td><strong>random / Train</strong></td><td>1,160</td><td>37</td><td>227 (19.6%)</td><td>154 (13.3%)</td><td>287 (24.7%)</td><td>232 (20.0%)</td><td>260 (22.4%)</td></tr>
    <tr><td><strong>random / Val</strong></td><td>268</td><td>26</td><td>59 (22.0%)</td><td>37 (13.8%)</td><td>62 (23.1%)</td><td>57 (21.3%)</td><td>53 (19.8%)</td></tr>
    <tr><td><strong>random / Test</strong></td><td>357</td><td>32</td><td>62 (17.4%)</td><td>50 (14.0%)</td><td>89 (24.9%)</td><td>75 (21.0%)</td><td>81 (22.7%)</td></tr>
  </tbody>
</table>

<div class="fig-box">
  <img src="{fig_skew}" alt="Split Instrument Skew and Per-Instrument Test Accuracy" />
  <div class="fig-caption"><strong>Figure 1:</strong> (Left) Instrument composition across splits reveals that <code>artist_disjoint/val</code> was 95.3% <em>Setar</em> (6 artists), whereas <code>artist_disjoint/test</code> was 96.6% <em>Kamancheh + Ney</em> across only 3 artist IDs. (Right) Per-instrument generalization shows strong performance on <code>random</code> (up to 82.3% on Kamancheh) vs. collapse across unseen artists.</div>
</div>

<div class="page-break"></div>

<h2>3. Training Dynamics &amp; Convergence Analysis</h2>
<p>
Examining epoch-by-epoch metrics clarifies both why longer training helps the <code>random</code> baseline and why training more epochs from the saved checkpoint would <em>not</em> rescue <code>artist_disjoint</code>.
</p>

<div class="fig-box">
  <img src="{fig_curves}" alt="Training Loss and Validation Curves" />
  <div class="fig-caption"><strong>Figure 2:</strong> Comparison of Focal Loss, Hybrid/SupCon Loss, and Validation trajectories. In <code>artist_disjoint</code>, Training Focal Loss drops sharply to 0.0951 while Validation Macro-F1 stalls after Epoch 5 (0.3247). In <code>random</code>, Validation Macro-F1 climbs steadily every epoch through Epoch 5 (0.6388) without saturation.</div>
</div>

<div class="two-col">
  <div class="col">
    <h3>Artist-Disjoint History (8 Epochs)</h3>
    <table>
      <thead><tr><th>Ep</th><th>Loss</th><th>Focal</th><th>SupCon</th><th>Val Acc</th><th>Val F1</th><th>Time</th></tr></thead>
      <tbody>{hist_ad_rows}</tbody>
    </table>
  </div>
  <div class="col">
    <h3>Random Baseline History (5 Epochs)</h3>
    <table>
      <thead><tr><th>Ep</th><th>Loss</th><th>Focal</th><th>SupCon</th><th>Val Acc</th><th>Val F1</th><th>Time</th></tr></thead>
      <tbody>{hist_rand_rows}</tbody>
    </table>
  </div>
</div>

<div class="callout warn">
  <div class="callout-title">Key Optimization Insight</div>
  In <code>artist_disjoint</code>, training Focal Loss dropped by <strong>92.9%</strong> (1.3418 &rarr; 0.0951), yet Validation Macro-F1 peaked at Epoch 5 (0.3247) and regressed through Epochs 6&ndash;8. Meanwhile, <code>random</code> validation improved every single epoch (+0.0167 F1 from Ep 4 to Ep 5), confirming that 5 epochs underfit the leaky baseline while 8 epochs already overfit the artist-disjoint training set.
</div>

<h2>4. Test Evaluation: Per-Dastgah &amp; Confusion Matrix Diagnostics</h2>

<table>
  <thead>
    <tr>
      <th>Dastgah</th>
      <th>AD Supp</th><th>AD Prec</th><th>AD Rec</th><th>AD F1</th>
      <th>Rand Supp</th><th>Rand Prec</th><th>Rand Rec</th><th>Rand F1</th>
    </tr>
  </thead>
  <tbody>
    {per_class_rows}
    <tr class="highlight-row">
      <td>Macro Avg / Total</td>
      <td>415</td><td>0.217</td><td>0.186</td><td>0.136</td>
      <td>357</td><td>0.704</td><td>0.695</td><td>0.681</td>
    </tr>
  </tbody>
</table>

<div class="fig-box">
  <img src="{fig_collapse}" alt="Per-Class F1 and Prediction Collapse" />
  <div class="fig-caption"><strong>Figure 3:</strong> (Left) Under <code>random</code> splitting, 6 of 7 Dastgahs achieve 0.678&ndash;0.734 F1, with <em>Shur</em> trailing at 0.512. (Right) Under <code>artist_disjoint</code>, predictions collapse asymmetrically: 82.7% of all 415 test tracks are classified as either <em>Rast-Panjgah</em> (45.1%) or <em>Mahour</em> (37.6%), leaving <em>Shur</em> and <em>Nava</em> with 0.0% recall.</div>
</div>

<div class="two-col">
  <div class="col">
    <div class="fig-box">
      <img src="{fig_cm_ad}" alt="Artist-Disjoint Confusion Matrix" />
      <div class="fig-caption"><strong>Figure 4a:</strong> <code>artist_disjoint</code> confusion matrix showing column collapse onto <em>Mahour</em> and <em>Rast-Panjgah</em>.</div>
    </div>
  </div>
  <div class="col">
    <div class="fig-box">
      <img src="{fig_cm_rand}" alt="Random Confusion Matrix" />
      <div class="fig-caption"><strong>Figure 4b:</strong> <code>random</code> confusion matrix showing strong diagonal structure (Homayoun 90.7%, Chahargah 78.4%, Rast-Panjgah 72.2%).</div>
    </div>
  </div>
</div>

<div class="page-break"></div>

<h2>5. Overlapping Modal Pairs &amp; Per-Instrument Breakdown</h2>

<div class="two-col">
  <div class="col">
    <h3>Overlapping Modal Pairs</h3>
    <table>
      <thead><tr><th>Pair Metric</th><th>Artist-Disjoint</th><th>Random</th></tr></thead>
      <tbody>
        <tr><td>Shur vs. Nava (Support)</td><td>109</td><td>105</td></tr>
        <tr><td>Shur vs. Nava Pair Accuracy</td><td>0.0%</td><td><strong>52.38%</strong></td></tr>
        <tr><td>Shur vs. Nava Mutual Confusion</td><td>11.01% (12 / 0)</td><td>9.52% (9 / 1)</td></tr>
        <tr><td>Mahour vs. Rast-Panjgah (Support)</td><td>107</td><td>104</td></tr>
        <tr><td>Mahour vs. Rast-P. Pair Accuracy</td><td>50.47%</td><td><strong>70.19%</strong></td></tr>
        <tr><td>Mahour vs. Rast-P. Mutual Confusion</td><td><strong>45.79%</strong> (27 / 22)</td><td><strong>2.88%</strong> (3 / 0)</td></tr>
      </tbody>
    </table>
  </div>
  <div class="col">
    <h3>Per-Instrument Test Generalization</h3>
    <table>
      <thead><tr><th>Instrument</th><th>AD N</th><th>AD Acc</th><th>AD F1</th><th>Rand N</th><th>Rand Acc</th><th>Rand F1</th></tr></thead>
      <tbody>{per_inst_rows}</tbody>
    </table>
  </div>
</div>

<div class="fig-box">
  <img src="{fig_pairs}" alt="Overlapping Pairs and CultureMERT Layer Weights" />
  <div class="fig-caption"><strong>Figure 5:</strong> (Left) Modal pair diagnostics show that <em>Mahour vs. Rast-Panjgah</em> is cleanly separated in <code>random</code> (2.88% mutual confusion) but breaks down completely under unseen artists (45.79%). (Right) Zoomed CultureMERT-95M layer softmax weights reveal only mild departure from uniform initialization (0.0769), slightly favoring semantic layers <code>L10&ndash;L12</code>.</div>
</div>

<div class="page-break"></div>

<h2>6. Explainability (XAI) Findings</h2>
<div class="two-col">
  <div class="col">
    <div class="fig-box">
      <img src="{fig_attn_ad}" alt="AD ABMIL Attention" />
      <div class="fig-caption"><strong>Figure 6a:</strong> <code>artist_disjoint</code> temporal Gated ABMIL weights across 6 test tracks.</div>
    </div>
  </div>
  <div class="col">
    <div class="fig-box">
      <img src="{fig_attn_rand}" alt="Random ABMIL Attention" />
      <div class="fig-caption"><strong>Figure 6b:</strong> <code>random</code> temporal Gated ABMIL weights across 6 test tracks.</div>
    </div>
  </div>
</div>

<ul>
  <li><strong>CultureMERT Layer Gating:</strong> Softmax weights span <code>0.0751&ndash;0.0805</code> (AD) and <code>0.0762&ndash;0.0788</code> (Random). Because <code>CNN/Emb</code> through <code>L8</code> retain ~<code>0.076</code> weight per layer (over 68% of total weight mass), low-level acoustic/timbral features dominate fused embeddings, facilitating speaker/instrument shortcuts in Train.</li>
  <li><strong>ABMIL Temporal Attention &amp; Missing Positional Order:</strong> Attention values across 15s-hop windows fluctuate moderately (~<code>0.020&ndash;0.065</code>) with localized peaks (e.g., <code>0.0605</code> at ~180s in <code>3_4_17_06</code>; <code>0.0653</code> at ~270s in <code>1_4_17_09</code>). Notably, <code>GatedABMIL</code> is permutation-invariant over window order, preventing explicit modeling of temporal macro-form (<em>Daramad &rarr; Awj &rarr; Forud</em>) that differentiates <em>Nava</em> from <em>Shur</em> and <em>Rast-Panjgah</em> from <em>Mahour</em>.</li>
</ul>

<div class="page-break"></div>

<h2>7. Synthesized Root Causes &amp; Concrete V11 Improvement Plan</h2>

<p>
Combining code-level inspection with the empirical outputs identifies four coupled bottlenecks explaining why <code>artist_disjoint</code> scored 17.59% on test despite strong <code>random</code> learning:
</p>

<ol>
  <li><strong>Split Construction Confounding (<code>src/data/splitter.py</code>):</strong> <code>_greedy_balanced_group_split</code> minimizes Dastgah-class and split-size MSE without instrument stratification or a minimum artist-count floor. This created a <strong>95.3% Setar validation split</strong> and a <strong>3-artist (96.6% Kamancheh+Ney) test split</strong>, guaranteeing severe acoustic mismatch between checkpoint selection and final testing. Furthermore, whether NAVA's 2-digit <code>artist_id</code> codes are globally unique or per-instrument IDs must be verified directly on disk.</li>
  <li><strong>Disabled Transposition Augmentation &amp; Dead Config Parameter (<code>configs/default_config.yaml</code>):</strong> <code>sox_pitch_shift_cents</code> was set to <code>[0, 0]</code> (to avoid Kaggle SoX/librosa issues), while <code>chroma_roll_max_bins: 15</code> is currently <em>unused</em> in code. Thus, the entire dual-stream pipeline trained on <strong>unshifted absolute pitch</strong>, allowing both streams to overfit performer tuning (<em>Kook</em>).</li>
  <li><strong>Dimensionality &amp; Capacity Asymmetry (<code>src/models/dual_stream_abmil.py</code>):</strong> Stream B (CultureMERT-95M + LoRA, <code>768-d</code>) vastly out-capacities Stream A (PESTO + Conformer, <code>128-d</code>). In <code>CrossModalGatedFusion</code>, sigmoid gating can rapidly suppress Stream A whenever Stream B's low/mid acoustic features suffice to memorize the 30 training performers.</li>
  <li><strong>Weak Contrastive Signal at Micro-Batch Size 2 (<code>src/training/trainer.py</code>):</strong> Even with a FIFO queue, gradients flow only through the 2 live samples per step per GPU, and the FIFO queue is not shared across DDP ranks, reducing cross-artist hard-negative pressure.</li>
</ol>

<h3>Prioritized Action Roadmap for Next Iteration (V11)</h3>
<table>
  <thead>
    <tr>
      <th style="width: 7%;">Priority</th>
      <th style="width: 39%;">Engineering / Modeling Action</th>
      <th style="width: 24%;">Target File(s)</th>
      <th style="width: 30%;">Expected Impact</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><span class="badge">P0</span></td>
      <td><strong>Instrument-Balanced 5-Fold Artist-Disjoint CV:</strong> Add instrument-histogram MSE + minimum unique artists constraint to <code>_greedy_balanced_group_split</code>; run 5-fold CV (mean &plusmn; std) and Leave-One-Instrument-Out (LOIO).</td>
      <td><code>src/data/splitter.py</code></td>
      <td>Eliminates 3-artist &amp; single-instrument test skew; turns evaluation into an unbiased benchmark.</td>
    </tr>
    <tr>
      <td><span class="badge">P0</span></td>
      <td><strong>True Tonic-Invariance via Pitch Roll &amp; Stream A Isolation:</strong> Wire <code>chroma_roll_max_bins</code> into Stream A pitch histograms and/or enable fast <code>torchaudio.functional.pitch_shift</code>; run a <strong>Stream-A-only ablation</strong>.</td>
      <td><code>src/features/pesto_maqam.py</code><br/><code>src/data/augmentations.py</code></td>
      <td>Separates pure microtonal modal signal from CultureMERT timbral leakage; establishes timbre-blind floor.</td>
    </tr>
    <tr>
      <td><span class="badge p1">P1</span></td>
      <td><strong>Constrain CultureMERT to Semantic Layers + Regularize Fusion:</strong> Restrict weighted layer sum to <code>L7&ndash;L12</code> (masking timbre-heavy CNN&ndash;L6), add <strong>stream dropout</strong> (randomly zero Stream B during training), or add a Gradient Reversal artist adversary.</td>
      <td><code>src/models/stream_b_culturemert.py</code><br/><code>src/models/dual_stream_abmil.py</code></td>
      <td>Prevents Stream B from memorizing performer acoustics; forces cross-modal reliance on modal intervals.</td>
    </tr>
    <tr>
      <td><span class="badge p1">P1</span></td>
      <td><strong>Temporal Order Encoding in ABMIL &amp; Focal/SupCon Tuning:</strong> Add lightweight positional encoding over window indices inside <code>GatedABMIL</code> (modeling <em>Daramad &rarr; Forud</em> order); all-gather SupCon embeddings across DDP GPUs.</td>
      <td><code>src/models/dual_stream_abmil.py</code><br/><code>src/training/trainer.py</code></td>
      <td>Targets <em>Shur vs. Nava</em> and <em>Mahour vs. Rast-Panjgah</em> progression errors; strengthens contrastive debiasing.</td>
    </tr>
    <tr>
      <td><span class="badge p1">P1</span></td>
      <td><strong>Add <code>--resume-ckpt</code> CLI Support:</strong> Allow continuing the converging <code>random</code> checkpoint (currently 68.63% at Epoch 5) to establish a converged upper-bound baseline (~10&ndash;12 epochs).</td>
      <td><code>scripts/run_experiment.py</code></td>
      <td>Measures full converged random-split ceiling to pair cleanly against improved V11 artist-disjoint CV.</td>
    </tr>
  </tbody>
</table>

</body>
</html>
"""


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    reports_dir = repo_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    html_path = reports_dir / "_report_v10.html"
    pdf_path = reports_dir / "Persian_Modal_MIR_Experimental_Report.pdf"

    html = _build_html(repo_root)
    html_path.write_text(html, encoding="utf-8")

    cmd = [
        "wkhtmltopdf",
        "--enable-local-file-access",
        "--page-size", "A4",
        "--margin-top", "12mm",
        "--margin-bottom", "14mm",
        "--margin-left", "12mm",
        "--margin-right", "12mm",
        str(html_path),
        str(pdf_path),
    ]
    subprocess.run(cmd, check=True)
    html_path.unlink(missing_ok=True)
    print(f"Generated PDF report: {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
