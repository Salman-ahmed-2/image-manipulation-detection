# Experimental Results Log & Evaluation Summary

## 1. Model Training Experiments Log

> All values below are recorded from actual training runs and held-out test evaluations in `artifacts/models/evaluation_results.json`, `artifacts/cifake/ai_vs_real_vit_artifact_v6.zip`, and `casia_manipulation_cnn_package.zip`.

| Run ID | Model Architecture | Task | Epochs | Batch Size | Learning Rate | Val Loss | Val Accuracy | Checkpoint / Artifact |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **EXP-01** | CASIA Custom CNN | Authentic vs. Manipulated | 10 (early stop) | 32 | $10^{-4}$ | 0.7686 | 63.45% | `casia_manipulation_cnn_best.keras` |
| **EXP-02** | MobileNetV2 (Legacy) | Authentic vs. Manipulated | 15 + 25 | 32 | $10^{-3} \rightarrow 10^{-5}$ | — | — | `mobilenetv2.keras` |
| **EXP-03** | Fine-tuned Hugging Face ViT (v6) | Real vs. AI-generated | 5 | — | $9.40 \times 10^{-6} \rightarrow 0$ | 1.5657 (epoch 5) / 0.7575 (epoch 1) | 71.80% (@0.50) | `huggingface_vit/` |

---

## 2. Final Test Set Evaluation Results (Held-Out Splits)

### 2.1 Manipulation Detection Models (CASIA)

| Evaluated Model | Test Split ($n$) | Threshold | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Confusion Matrix (TN / FP / FN / TP) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CASIA Custom CNN** | CASIA v2 Held-Out ($n=1,832$) | 0.5031 | 62.50% | 53.94% | 53.29% | 53.61% | 0.6501 | 748 / 339 / 348 / 397 |
| **CASIA Custom CNN** | CASIA v1 Cross-Dataset ($n=937$) | 0.5031 | 46.96% | 98.40% | 46.80% | 63.43% | 0.4899 | 9 / 7 / 490 / 431 |
| **MobileNetV2 (Legacy)** | CASIA Held-Out ($n=2,154$) | 0.5000 | 67.32% | 62.00% | 61.06% | 61.53% | 0.7217 | 887 / 345 / 359 / 563 |

*MobileNetV2 mean CPU inference latency: `5.04 ms` (median `4.39 ms`, std `3.29 ms`).*

### 2.2 AI-Origin Detection Model (ArtiFact v6)

| Evaluated Model | Test Split ($n$) | Threshold | Accuracy | Precision (AI) | Recall (AI) | F1 (AI) | ROC-AUC | Confusion Matrix (TN / FP / FN / TP) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hugging Face ViT (v6)** | ArtiFact Held-Out ($n=10,000$) | 0.9844 (val-selected) | 74.99% | 74.51% | 75.96% | 75.23% | 0.8182 | 3,701 / 1,299 / 1,202 / 3,798 |
| **Hugging Face ViT (v6)** | ArtiFact Held-Out ($n=10,000$) | 0.5000 (app default) | 74.35% | — | — | — | — | — |
