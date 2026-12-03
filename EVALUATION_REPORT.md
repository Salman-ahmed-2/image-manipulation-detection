# Model Evaluation & Performance Report

**Project:** Image Analysis — AI Origin & Manipulation Detection System  
**Date:** December 1, 2026  

---

## 1. Executive Summary

This report documents the empirical evaluation of the deep learning models trained and integrated into the application. Because the system addresses **two distinct forensic tasks**, each model is evaluated on its own held-out test split and is not directly comparable across tasks:

1. **AI-Generated vs. Real (`huggingface_vit`):** Fine-tuned Vision Transformer evaluated on **10,000** source-disjoint held-out images from the **ArtiFact** dataset → **74.99% accuracy** (`0.8182` ROC-AUC) at the validation-selected threshold (`0.9844`), and **74.35% accuracy** at the app's `0.50` threshold.
2. **Authentic vs. Manipulated (`casia_cnn`):** Custom CNN trained from scratch on **CASIA v2.0** and evaluated on **1,832** held-out CASIA v2 images → **62.50% accuracy** (`0.6501` ROC-AUC), plus a cross-dataset test on **937** CASIA v1 images → **46.96% accuracy**.
3. **Legacy Manipulation Baseline (`mobilenetv2.keras`):** MobileNetV2 transfer-learning model evaluated on **2,154** held-out CASIA images → **67.32% accuracy** (`0.7217` ROC-AUC, `5.04 ms` mean CPU inference).

---

## 2. Quantitative Evaluation Results

### 2.1 AI-Origin Detection (`huggingface_vit` on ArtiFact v6)

- **Train / Val / Test Split:** `99,998` train / `10,000` validation / `10,000` test (disjoint source/generator groups, pHash near-duplicates removed, seed `42`).
- **Held-Out Test Metrics (`n = 10,000`: 5,000 Real, 5,000 AI-generated):**

| Metric | Value (Threshold = `0.9844`) | Value (Threshold = `0.5000`) |
|---|---:|---:|
| **Accuracy** | **74.99%** | **74.35%** |
| **Balanced Accuracy** | 74.99% | — |
| **Precision (AI-generated)** | 74.51% | — |
| **Recall (AI-generated)** | 75.96% | — |
| **F1-Score (AI-generated)** | 75.23% | — |
| **ROC-AUC** | **0.8182** | — |
| **Confusion Matrix (`TN / FP / FN / TP`)** | `3,701 / 1,299 / 1,202 / 3,798` | — |

### 2.2 Manipulation Detection (`casia_cnn` & `mobilenetv2` on CASIA)

| Model | Test Split | $n$ | Threshold | Accuracy | Precision | Recall | F1-Score | ROC-AUC | CM (`TN / FP / FN / TP`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **CASIA Custom CNN** | CASIA v2 Held-Out | 1,832 | 0.5031 | **62.50%** | 53.94% | 53.29% | 53.61% | 0.6501 | `748 / 339 / 348 / 397` |
| **CASIA Custom CNN** | CASIA v1 Cross-Dataset | 937 | 0.5031 | **46.96%** | 98.40% | 46.80% | 63.43% | 0.4899 | `9 / 7 / 490 / 431` |
| **MobileNetV2 (Legacy)** | CASIA Held-Out | 2,154 | 0.5000 | **67.32%** | 62.00% | 61.06% | 61.53% | 0.7217 | `887 / 345 / 359 / 563` |

---

## 3. Visualizations

All plots are saved in [artifacts/plots/](file:///media/salman/p5/5th%20sem/ai/Project_ai/Project_semester/image-manipulation-detection/image-manipulation-detection/artifacts/plots):

- **ViT Confusion Matrix:** [huggingface_vit_confusion_matrix.png](file:///media/salman/p5/5th%20sem/ai/Project_ai/Project_semester/image-manipulation-detection/image-manipulation-detection/artifacts/plots/huggingface_vit_confusion_matrix.png)
- **ViT Training Curves:** [huggingface_vit_training_curves.png](file:///media/salman/p5/5th%20sem/ai/Project_ai/Project_semester/image-manipulation-detection/image-manipulation-detection/artifacts/plots/huggingface_vit_training_curves.png)
- **ViT Per-Source Accuracy:** [huggingface_vit_per_source_accuracy.png](file:///media/salman/p5/5th%20sem/ai/Project_ai/Project_semester/image-manipulation-detection/image-manipulation-detection/artifacts/plots/huggingface_vit_per_source_accuracy.png)
- **CASIA CNN Confusion Matrix:** [casia_cnn_confusion_matrix.png](file:///media/salman/p5/5th%20sem/ai/Project_ai/Project_semester/image-manipulation-detection/image-manipulation-detection/artifacts/plots/casia_cnn_confusion_matrix.png)
- **CASIA CNN Training Curves:** [casia_cnn_training_curves.png](file:///media/salman/p5/5th%20sem/ai/Project_ai/Project_semester/image-manipulation-detection/image-manipulation-detection/artifacts/plots/casia_cnn_training_curves.png)
- **CASIA + IMD2020 CNN v2 Training Curves:** [casia_cnn_v2_training_curves.png](file:///media/salman/p5/5th%20sem/ai/Project_ai/Project_semester/image-manipulation-detection/image-manipulation-detection/artifacts/plots/casia_cnn_v2_training_curves.png)
- **MobileNetV2 Confusion Matrix:** [mobilenetv2_confusion_matrix.png](file:///media/salman/p5/5th%20sem/ai/Project_ai/Project_semester/image-manipulation-detection/image-manipulation-detection/artifacts/plots/mobilenetv2_confusion_matrix.png)

---

## 4. Error Analysis & Interpretation

1. **ViT Overfitting & Calibration:** During 5 epochs of fine-tuning, training loss drops (`0.4162 → 0.0141`) while validation loss rises (`0.7575 → 1.5657`). This indicates the ViT memorizes training-source artifacts quickly and benefits from early stopping or stronger regularization.
2. **ViT Domain Shift by Source Group (`huggingface_vit_per_source_accuracy.png`):**
   - Real photos from `coco` (`n=3,664`) are classified at **89.74%** accuracy (`376` FP), whereas real portrait artworks from `metfaces` (`n=1,336`) drop to **30.91%** (`923` FP) — non-photographic paintings are frequently mistaken for AI-generated art.
   - Among unseen AI generators, `star_gan` is detected at **99.68%**, `projected_gan` at **72.32%**, `vq_diffusion` at **71.44%**, and `glide` at **60.40%** (`495` FN).
3. **CASIA CNN vs. MobileNetV2:** MobileNetV2 (`67.32%` acc, `0.7217` AUC) outperforms the scratch-trained CASIA CNN (`62.50%` acc, `0.6501` AUC) on CASIA, showing the benefit of ImageNet features. On CASIA v1 cross-dataset testing, the CASIA CNN's accuracy drops to `46.96%` (`490` FN out of `921` tampered images), highlighting sensitivity to compression/resolution differences across datasets.
4. **System-Level Mitigation:** To avoid over-relying on imperfect pixel classifiers alone, the application pairs model inference with **Stage 1 C2PA Content Credentials & EXIF/XMP provenance checks** and **Error Level Analysis (ELA)** as investigative aids, and surfaces explicit limitation notices on every result and PDF report.
