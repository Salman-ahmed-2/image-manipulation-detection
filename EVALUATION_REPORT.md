# Model Evaluation Report — Streamlit Image Analysis Application

**Project:** Image Analysis — AI Origin & Manipulation Detection System  
**Date:** December 6, 2026

---

## 1. Executive Summary

This report distinguishes the active Streamlit checkpoints from historical baselines. The ViT v7 has a saved held-out ArtiFact evaluation. The CASIA-only CNN and MobileNetV2 results below are historical baselines; they are not evaluation results for the active CASIA + IMD2020 CNN v3. The two active app classifiers address **different tasks**, and their scores must not be compared as if they measured the same outcome:

1. **Active AI-Origin Classifier — Hugging Face ViT v7:** On **10,000** source-disjoint held-out ArtiFact images, accuracy is **74.35%** at the app threshold (`0.50`) and **74.99%** at the validation-selected threshold (`0.9844`), with `0.8182` ROC-AUC.
2. **Active Manipulation Classifier — CASIA + IMD2020 CNN v3:** The checkpoint is supplied in `artifacts/datasets/casia_cnn_v3.zip`. This repository does not contain a held-out evaluation for this exact v3 checkpoint, so no v3 accuracy is reported here.
3. **Historical baselines:** The earlier CASIA-only CNN and MobileNetV2 test results are retained for context only; neither is the active v3 checkpoint.

---

## 2. Quantitative Evaluation Results

### 2.1 Active AI-Origin Detection — Hugging Face ViT v7 on ArtiFact

- **Train / Val / Test Split:** `99,998` train / `10,000` validation / `10,000` test (disjoint source/generator groups, pHash near-duplicates removed, seed `42`).
- **Held-Out Test Metrics (`n = 10,000`: 5,000 Real, 5,000 AI-generated):**

| Metric | Value (Threshold = `0.9844`) | Value (App threshold = `0.5000`) |
|---|---:|---:|
| **Accuracy** | **74.99%** | **74.35%** |
| **Balanced Accuracy** | 74.99% | — |
| **Precision (AI-generated)** | 74.51% | — |
| **Recall (AI-generated)** | 75.96% | — |
| **F1-Score (AI-generated)** | 75.23% | — |
| **ROC-AUC** | **0.8182** | — |
| **Confusion Matrix (`TN / FP / FN / TP`)** | `3,701 / 1,299 / 1,202 / 3,798` | — |

At the app's `0.50` threshold, the saved test scores yield `74.35%` accuracy, `70.36%`
precision, `84.16%` recall, `76.64%` F1, and confusion counts
`3,227 / 1,773 / 792 / 4,208` (`TN / FP / FN / TP`). The `0.9844` threshold was selected
on validation data; the test set was not used for threshold or checkpoint selection.

### 2.2 Historical Manipulation Baselines — not the active CNN v3

These numbers describe older checkpoints. The active CASIA + IMD2020 CNN v3 has not
been evaluated in the results saved in this repository.

| Model | Test Split | $n$ | Threshold | Accuracy | Precision | Recall | F1-Score | ROC-AUC | CM (`TN / FP / FN / TP`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Earlier CASIA-only Custom CNN** | CASIA v2 held-out | 1,832 | 0.5031 | **62.50%** | 53.94% | 53.29% | 53.61% | 0.6501 | `748 / 339 / 348 / 397` |
| **Earlier CASIA-only Custom CNN** | CASIA v1 cross-dataset | 937 | 0.5031 | **46.96%** | 98.40% | 46.80% | 63.43% | 0.4899 | `9 / 7 / 490 / 431` |
| **MobileNetV2 (legacy)** | CASIA held-out | 2,154 | 0.5000 | **67.32%** | 62.00% | 61.06% | 61.53% | 0.7217 | `887 / 345 / 359 / 563` |

---

## 3. Visualizations

The presentation contains version-matched ViT v7 visuals: a comparison of its app and
validation-selected thresholds (slide 9), the app-threshold confusion matrix (slide 10),
and the saved two-epoch training history (slide 13). No active CNN v3 evaluation plot is
included because no held-out v3 metrics are available in this repository. Existing v8
plots are not used to support the v7 values in this report.

---

## 4. Error Analysis & Interpretation

1. **ViT v7 training behavior:** The saved v7 history covers two epochs. Training loss decreased from `0.0471` to `0.0328`, while validation loss increased from `1.6896` to `1.7619`. This short run shows a generalization gap; it is not evidence that additional training would improve results.
2. **ViT v7 domain shift by held-out source group:**
   - Real photos from `coco` (`n=3,664`) are classified at **89.74%** accuracy (`376` FP), whereas real portrait artworks from `metfaces` (`n=1,336`) drop to **30.91%** (`923` FP) — non-photographic paintings are frequently mistaken for AI-generated art.
   - Among unseen AI generators, `star_gan` is detected at **99.68%**, `projected_gan` at **72.32%**, `vq_diffusion` at **71.44%**, and `glide` at **60.40%** (`495` FN).
3. **Historical CASIA model comparison:** On the reported CASIA splits, the legacy MobileNetV2 baseline scored higher than the earlier scratch-trained CASIA CNN. These results do not establish the performance of the active CASIA + IMD2020 CNN v3.
4. **System-Level Mitigation:** To avoid over-relying on imperfect pixel classifiers alone, the application pairs model inference with **Stage 1 C2PA Content Credentials & EXIF/XMP provenance checks** and **Error Level Analysis (ELA)** as investigative aids, and surfaces explicit limitation notices on every result and PDF report.
