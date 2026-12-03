# Empirical Performance Analysis & Diagnostic Report

## 1. Analysis Framework
This report synthesizes observed training dynamics, held-out test metrics, and error patterns across the three evaluated models in this repository:
1. **CASIA Custom CNN** (`casia_cnn`) — Authentic vs. Manipulated (CASIA v2 & CASIA v1)
2. **MobileNetV2** (`mobilenetv2.keras`) — Authentic vs. Manipulated (Legacy CASIA split)
3. **Fine-tuned Hugging Face ViT** (`huggingface_vit`) — Real vs. AI-generated (ArtiFact v6)

Visualizations are stored in `artifacts/plots/`.

---

## 2. Convergence & Overfitting Analysis

### 2.1 CASIA Custom CNN Learning Curves
- **Training vs. Validation Loss (`casia_cnn_training_curves.png`):** Training loss drops sharply from `1.1373` (epoch 1) to `0.7947` (epoch 3) and plateaus around `0.7710–0.7857` through epoch 10. Validation loss reaches its minimum of `0.7459` at epoch 4 and fluctuates between `0.7536` and `0.7694` thereafter, with validation accuracy peaking at `63.56%` (epoch 5) and ending at `63.45%` (epoch 10).
- **Takeaway:** Regularization (BatchNorm + SpatialDropout2D) prevents severe divergence, but capacity and feature signal plateau near ~63% validation accuracy on raw RGB inputs without ELA/noise-residual features.

### 2.2 Fine-tuned Hugging Face ViT (ArtiFact v6) Dynamics
- **Overfitting Signal (`huggingface_vit_training_curves.png`):** Across 5 epochs, training loss decreases monotonically from `0.4162` to `0.0141`, while validation loss increases monotonically from `0.7575` (epoch 1) to `1.5657` (epoch 5). Validation accuracy at `0.50` improves modestly from `69.69%` to `72.03%` (epoch 4) and `71.80%` (epoch 5).
- **Calibration Impact:** Because the model becomes overconfident on training sources, a high validation-selected threshold (`0.9844`) is required to maximize balanced accuracy (`74.99%` on test vs. `74.35%` at `0.50`).

### 2.3 Legacy MobileNetV2
- Evaluated on 2,154 held-out CASIA test images (`artifacts/models/evaluation_results.json`), achieving `67.32%` accuracy and `0.7217` ROC-AUC — outperforming the scratch-trained CASIA Custom CNN (`62.50%` accuracy, `0.6501` ROC-AUC) due to ImageNet transfer learning.

---

## 3. Failure Mode & Error Breakdown

### 3.1 CASIA Custom CNN Error Patterns (`casia_cnn_confusion_matrix.png`)
- **Held-out CASIA v2 ($n=1,832$):** Balanced errors — `339` False Positives (31.2% of Authentic images flagged as Manipulated) and `348` False Negatives (46.7% of Manipulated images missed).
- **Cross-dataset CASIA v1 ($n=937$):** Accuracy drops to `46.96%` (`ROC-AUC = 0.4899`), missing `490 / 921` manipulated images (`FN = 490`, `TP = 431`). This demonstrates strong domain shift between CASIA v2 and CASIA v1.

### 3.2 MobileNetV2 Error Patterns (`mobilenetv2_confusion_matrix.png`)
- **Held-out CASIA ($n=2,154$):** `345` False Positives (`Specificity = 72.00%`) and `359` False Negatives (`Recall = 61.06%`). Still struggles on subtle splices and heavily compressed authentic images.

### 3.3 ViT v6 Source-Group Error Breakdown (`huggingface_vit_per_source_accuracy.png`)
On the 10,000-image ArtiFact test set (threshold `0.9844`):
- **Strongest Generator Detection:** `star_gan` (`99.68%` accuracy, `4` missed out of `1,250`), `projected_gan` (`72.32%`), `vq_diffusion` (`71.44%`).
- **Hardest Generator (False Negatives):** `glide` (`60.40%` accuracy — `495 / 1,250` diffusion images missed).
- **Worst Real-Image Domain Shift (False Positives):** `coco` achieves `89.74%` (`376` FP out of `3,664`), whereas `metfaces` (real portrait paintings/artworks) drops to **`30.91%`** (`923 / 1,336` real portraits misclassified as AI-generated!). This shows the ViT conflates artistic/painted textures with synthetic generation.
