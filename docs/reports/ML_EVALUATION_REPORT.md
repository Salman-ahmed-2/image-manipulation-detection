# Machine Learning Evaluation Report

**Project:** VeritasLens — AI Origin and Image Manipulation Detection
**Prepared:** 6 December 2026
**Active checkpoints:** Fine-tuned ViT v9 and CASIA + IMD2020 Custom CNN v4

## 1. Executive summary

VeritasLens contains two separate image classifiers. ViT v9 predicts **real photo vs.
AI-generated**. CNN v4 predicts **authentic vs. manipulated**. Their metrics describe
different tasks and test sets, so they must not be compared as if they were competing
models for one label.

| Checkpoint | Task | Test n | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ViT v9 | Real vs. AI-generated | 8,993 | 0.65 | 94.26% | 95.27% | 93.15% | 94.20% | 0.9864 |
| CNN v4 | Authentic vs. manipulated | 1,399 | 0.31 | 61.90% | 31.81% | 62.90% | 42.25% | 0.6795 |

**Latest accuracy update:** the active ViT v9 checkpoint is **94.26% accurate** on
its 8,993-example archived test set, and the active CNN v4 checkpoint is **61.90%
accurate** on its 1,399-example archived test set. These accuracies correspond to the
thresholds shown above.

These values are transcribed from the metrics JSON files packaged with the active
checkpoints: [`finetuned_vit_v9.zip`](../../artifacts/datasets/finetuned_vit_v9.zip)
and [`finetuned_cnn_v4.zip`](../../artifacts/datasets/finetuned_cnn_v4.zip). The
archives do not include test manifests or complete run metadata. Dataset composition,
source-group separation, and checkpoint-to-test provenance therefore cannot be
independently verified from the archived files. Treat these as reported training-run
results, not a guarantee for new images.

## 2. Evaluation method and metric meaning

The archived metrics include accuracy, balanced accuracy, precision, recall, F1,
ROC-AUC, threshold, and confusion matrix. For positive class 1, precision measures how
often positive predictions are correct; recall measures how many positive examples are
found. ROC-AUC measures ranking across thresholds. No metric alone establishes a
reliable operating point for every use case.

### Dataset used for each checkpoint

- **ViT v9 (AI-origin detection):** evaluated on a real-photo versus AI-generated
  image dataset. The packaged test set has **8,993 examples**. Input features are RGB
  images resized to 224 × 224 pixels and processed by the ViT image processor.
- **CNN v4 (image manipulation detection):** trained and evaluated using
  **CASIA + IMD2020** data. The packaged test set has **1,399 examples**. Input features
  are RGB images resized to 224 × 224 pixels and normalized before CNN inference.
- **Preprocessing:** image decoding, RGB conversion, resizing, and model-specific
  normalization. Training may include augmentation and stratified train/validation/test
  splits, but the packaged archives do not include test manifests or complete source
  metadata.

The two datasets and labels are not interchangeable: real versus AI-generated is an
origin task, while authentic versus manipulated is an editing-integrity task.

### ViT v9: real photo vs. AI-generated

The packaged test set contains 8,993 examples. At threshold 0.65, the confusion counts
(TN / FP / FN / TP) are **4,290 / 208 / 308 / 4,187**. The archived ROC-AUC is 0.9864.
The test manifest and full source/generator metadata are absent, so the reported count
and metrics are available but the split composition and leakage controls cannot be
independently audited here.

![ViT v9 held-out confusion matrix](assets/vit-v9-confusion-matrix.png)

**Figure 1.** ViT v9 confusion matrix from the checkpoint archive. Labels and counts are
from the packaged evaluation plot.

![ViT v9 held-out ROC curve](assets/vit-v9-roc-curve.png)

**Figure 2.** ViT v9 ROC curve from the checkpoint archive (AUC 0.9864).

### CNN v4: authentic vs. manipulated

The packaged test set contains 1,399 examples. At threshold 0.31, the confusion counts
(TN / FP / FN / TP) are **671 / 418 / 115 / 195**. The archived ROC-AUC is 0.6795.
Precision is 31.81%, so many positive predictions in this test result were false
positives. A manipulated prediction should be treated cautiously and checked by a human.

![CNN v4 held-out confusion matrix](assets/cnn-v4-confusion-matrix.png)

**Figure 3.** CNN v4 confusion matrix from the checkpoint archive.

![CNN v4 held-out ROC curve](assets/cnn-v4-roc-curve.png)

**Figure 4.** CNN v4 ROC curve from the checkpoint archive (AUC 0.6795).

## 3. Evidence limits and interpretation

- The two checkpoints solve different classification problems and use distinct test sets.
- The archived metric files do not provide test manifests or complete run metadata.
  The class balance, dataset sources, split procedure, and absence of overlap cannot be
  independently confirmed from the archives alone.
- CNN v4 has low positive precision in its saved evaluation. It is not reliable evidence
  on its own that an image was manipulated.
- A model score is not necessarily a calibrated probability. Threshold changes trade
  false positives against false negatives.
- Both classifiers return whole-image labels. They do not localize edited regions.
- Benchmark results do not establish performance on arbitrary internet images, unseen
  generators, editing tools, cameras, or social-media recompression.
- The classifiers are educational screening aids, not certified forensic evidence.
  ELA and metadata checks are also investigative clues, not proof.

The earlier ViT v7 and CNN v3 figures are historical and do not describe the active
checkpoints. Older screenshots and plots remain in `assets/` only as historical project
artifacts; the four figures above are the current checkpoint-matched plots.

## 4. Reproducibility artifacts

- Active model archives: [`artifacts/datasets/`](../../artifacts/datasets/)
- Application configuration: [`config.py`](../../config.py)
- Model loading: [`src/models/model_loader.py`](../../src/models/model_loader.py)
- Evaluation helpers: [`src/evaluation/`](../../src/evaluation/)
- Current concise evaluation summary: [`EVALUATION_REPORT.md`](../../EVALUATION_REPORT.md)

To make these results independently reproducible, retain the test manifests, label and
score arrays, complete run configuration, dataset/source identifiers, and checkpoint
hash alongside each evaluation.
