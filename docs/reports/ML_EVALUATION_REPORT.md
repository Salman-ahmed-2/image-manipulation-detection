# Machine Learning Evaluation Report

**Project:** VeritasLens — AI Origin and Image Manipulation Detection  
**Evaluation scope:** ViT v7, Custom CNN v3, and historical manipulation baselines  
**Prepared:** 6 December 2026

> **Interpretation warning:** The ViT and CNN solve different classification problems.
> ViT predicts **real photo vs. AI-generated**. CNN predicts **real/authentic vs.
> fake/manipulated**. Their scores are not directly comparable. All values below are
> tied to the checkpoint and evidence noted in each section. Where the original result
> JSON is absent, values derived from a plot are identified as derived.

## 1. Executive Summary

ML evaluation is implemented in this repository. There are evaluation metric helpers,
standalone evaluation and fine-tuning/evaluation scripts, test coverage, and saved
evaluation artifacts.

| Model / checkpoint | Task | Evaluation evidence | Summary |
|---|---|---|---|
| Fine-tuned Hugging Face ViT v7 | Real vs. AI-generated | Saved test labels, scores, and metrics JSON; 10,000 held-out images | 74.35% accuracy at app threshold 0.50; ROC-AUC 0.8182 |
| Custom CNN v3 | Real/authentic vs. fake/manipulated | Saved test confusion matrix and ROC plot; 13,219 plotted test examples | 82.18% accuracy and approximately 0.909 ROC-AUC, derived from saved plots; exact operating threshold and raw metrics JSON are unavailable in the repository |
| Earlier CASIA-only Custom CNN and legacy MobileNetV2 | Authentic vs. manipulated | Previously recorded held-out evaluations | Historical baselines only; not results for active CNN v3 |

The CNN v3 plots are evidence that an evaluation was run. However, the associated
`artifacts/reports/cnn_v3_metrics.json` output is not present in the checked-in
artifacts, so the exact threshold, metadata for that test split, and full-precision
metrics cannot be independently confirmed from the plots alone.

## 2. Evaluation Implementation

### 2.1 Metric calculation and visualizations

[`src/evaluation/metrics.py`](../../src/evaluation/metrics.py) implements binary
classification metrics and confusion-matrix counts, including validation of aligned
binary labels, finite probabilities, and threshold range. The reported metrics include:

- Accuracy, precision, recall, and F1-score at a specified decision threshold.
- Specificity from the true-negative and false-positive counts.
- ROC-AUC from the continuous class probabilities.
- Confusion matrix (TN, FP, FN, TP).

[`src/evaluation/confusion_matrix.py`](../../src/evaluation/confusion_matrix.py) and
[`src/evaluation/visualization.py`](../../src/evaluation/visualization.py) generate
confusion-matrix and ROC visualizations. The standalone
[`scripts/evaluate.py`](../../scripts/evaluate.py) evaluates configured Keras CNN and
MobileNet models against a selected dataset split, appends the measured results to
[`RESULTS_TEMPLATE.md`](RESULTS_TEMPLATE.md), and saves plots under `artifacts/plots/`.

[`scripts/finetune_local.py`](../../scripts/finetune_local.py) includes a separate
evaluation path for ViT and CNN fine-tuning runs. It chooses the decision threshold
using validation predictions, evaluates the selected checkpoint on test predictions,
computes metrics, and saves training/evaluation artifacts. The CNN v3 path writes
`artifacts/reports/cnn_v3_metrics.json` and the `cnn_v3` plots when the run completes.

The unit tests in [`tests/test_evaluation.py`](../../tests/test_evaluation.py) exercise
metric calculations, invalid inputs, plots, and evaluation orchestration on synthetic
images and deterministic fake model outputs. These tests validate software behavior;
they are not model-accuracy measurements.

### 2.2 Metric definitions

For positive class 1:

| Metric | Definition | Interpretation |
|---|---|---|
| Accuracy | (TP + TN) / (TP + TN + FP + FN) | Fraction of all examples classified correctly |
| Precision | TP / (TP + FP) | Fraction of positive predictions that are correct |
| Recall / sensitivity | TP / (TP + FN) | Fraction of positive examples detected |
| F1 | 2 × Precision × Recall / (Precision + Recall) | Harmonic mean of precision and recall |
| Specificity | TN / (TN + FP) | Fraction of negative examples correctly rejected |
| ROC-AUC | Area under ROC curve | Ranking performance across decision thresholds |

No single metric is sufficient: the confusion matrix and positive-class error trade-off
are important, particularly when false negatives and false positives have different
costs.

## 3. Active AI-Origin Model: Fine-Tuned ViT v7

### Dataset and protocol

The saved evaluation metadata identifies the dataset as ArtiFact and uses the
`metadata.csv` target with `real = 0` and `fake = 1`. The evaluation is balanced, with
5,000 real and 5,000 AI-generated images in the held-out test set. The test-source
groups are disjoint from the training and validation source groups according to the
saved run metadata.

| Partition | Real | AI-generated | Total |
|---|---:|---:|---:|
| Train | 49,998 | 50,000 | 99,998 |
| Validation | 5,000 | 5,000 | 10,000 |
| Held-out test | 5,000 | 5,000 | 10,000 |

The decision threshold `0.984396...` was chosen on validation data. The application
operating threshold is 0.50. Both are evaluated against the same saved held-out test
scores below.

### Held-out test metrics

| Metric | App threshold 0.50 | Validation-selected threshold 0.9844 |
|---|---:|---:|
| Accuracy | 74.35% | 74.99% |
| Balanced accuracy | — | 74.99% |
| Precision (AI-generated) | 70.36% | 74.51% |
| Recall (AI-generated) | 84.16% | 75.96% |
| F1 (AI-generated) | 76.64% | 75.23% |
| ROC-AUC | 0.8182 | 0.8182 |
| Confusion matrix (TN / FP / FN / TP) | 3,227 / 1,773 / 792 / 4,208 | 3,701 / 1,299 / 1,202 / 3,798 |

The 0.50 threshold catches more AI-generated examples (higher recall) but flags more
real images (more false positives). The validation-selected threshold slightly improves
accuracy and precision while increasing false negatives. These are different operating
points, not independent test runs.

![ViT v7 held-out metrics in the app](assets/app-heldout-evaluation.png)

**Figure 1.** Streamlit's ViT v7 evaluation panel. Its ROC illustration is explicitly
marked schematic; measured ROC-AUC is reported from the saved evaluation JSON, not from
that illustration.

### Source-group variation

At the validation-selected threshold, the saved report gives 89.74% accuracy for the
held-out `coco` real-image group and 30.91% for the `metfaces` real-artwork group. For
held-out AI-generator groups, `star_gan` scores 99.68%, while `glide` scores 60.40%.
Performance varies materially with source/domain; this benchmark result does not
establish performance on arbitrary uploaded images.

### Evidence files

- [`vit_test_metrics.json`](../../artifacts/cifake/ai_vs_real_artifact_v7/metrics/vit_test_metrics.json)
- [`vit_test_labels.npy`](../../artifacts/cifake/ai_vs_real_artifact_v7/metrics/vit_test_labels.npy)
- [`vit_test_scores.npy`](../../artifacts/cifake/ai_vs_real_artifact_v7/metrics/vit_test_scores.npy)
- [`run_metadata.json`](../../artifacts/cifake/ai_vs_real_artifact_v7/run_metadata.json)

## 4. Active Manipulation Model: Custom CNN v3

### Saved confusion matrix and derived metrics

The saved CNN v3 confusion-matrix plot labels the classes Real and Fake, reports
**n = 13,219**, and shows these counts:

| Actual class | Predicted Real | Predicted Fake |
|---|---:|---:|
| Real | TN = 5,487 | FP = 1,156 |
| Fake | FN = 1,199 | TP = 5,377 |

The following threshold-dependent metrics are calculated from those displayed counts.
They are rounded and **derived from the image**, not read from a raw metrics JSON:

| Metric | Value derived from confusion matrix |
|---|---:|
| Test examples | 13,219 |
| Accuracy | 82.18% |
| Precision (Fake) | 82.31% |
| Recall (Fake) | 81.77% |
| F1 (Fake) | 82.04% |
| Specificity (Real) | 82.60% |
| Balanced accuracy | 82.18% |
| Confusion matrix (TN / FP / FN / TP) | 5,487 / 1,156 / 1,199 / 5,377 |

The saved ROC chart displays **AUC = 0.909**. It is the chart's rounded value; the
original full-precision AUC and probability scores are not available in a saved v3
metrics JSON in the repository.

![Custom CNN v3 confusion matrix](assets/cnn-v3-confusion-matrix.png)

**Figure 2.** Saved Custom CNN v3 confusion matrix. Counts provide evidence of a test
evaluation; the plot does not show the decision threshold or test-set provenance.

![Custom CNN v3 ROC curve](assets/cnn-v3-roc-curve.png)

**Figure 3.** Saved Custom CNN v3 ROC curve; the displayed AUC is rounded to three
decimal places.

![Custom CNN v3 training history](assets/cnn-v3-training-curves.png)

**Figure 4.** Saved 12-epoch CNN v3 training and validation curves. The increasing
training/validation gap is consistent with overfitting in later epochs.

### What is not established by the available CNN v3 artifacts

- The exact v3 probability threshold used to produce the plotted confusion matrix.
- The raw per-example predictions/probabilities or the complete original JSON metrics.
- The precise dataset composition and independent source/group makeup of the 13,219
  plotted examples.
- Whether the plotted checkpoint and test split are identical to the currently
  configured downloadable `casia_cnn_v3.zip` checkpoint.

`finetune_local.py` is designed to select a threshold on validation predictions, then
evaluate test predictions and write the full metric JSON. Its local dataset splitting
code deduplicates exact files by SHA-256 and stratifies labels, but uses random
image-level splits; it does not demonstrate source-group-disjoint splits. The missing
metrics JSON and split manifest prevent verifying that this intended protocol produced
the saved plots.

## 5. Historical Manipulation Baselines

These are previously reported checkpoints and test sets. They are **not** measurements
of the active CNN v3, and the varying datasets/splits mean they are not a controlled
same-test-set comparison.

| Model / checkpoint | Test split | n | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | TN / FP / FN / TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Earlier CASIA-only Custom CNN | CASIA v2 held-out | 1,832 | 0.5031 | 62.50% | 53.94% | 53.29% | 53.61% | 0.6501 | 748 / 339 / 348 / 397 |
| Earlier CASIA-only Custom CNN | CASIA v1 cross-dataset | 937 | 0.5031 | 46.96% | 98.40% | 46.80% | 63.43% | 0.4899 | 9 / 7 / 490 / 431 |
| Legacy MobileNetV2 | CASIA held-out | 2,154 | 0.5000 | 67.32% | 62.00% | 61.06% | 61.53% | 0.7217 | 887 / 345 / 359 / 563 |

The earlier CNN's CASIA v1 cross-dataset performance (46.96% accuracy, AUC 0.4899)
illustrates that results on a familiar benchmark split may not transfer to a different
dataset distribution.

## 6. Automated Software Test Evidence

The evaluation tests are part of the full pytest suite:

```text
199 passed
```

The evaluation-specific tests verify metric calculations and validation, confusion
matrix/ROC plot generation, and orchestration on synthetic images with deterministic
mock model outputs. A passing test suite is evidence that evaluation code behaves as
expected for tested cases; it does not replace evaluation on a real held-out dataset.

## 7. Conclusion and Follow-Up

Evaluation is implemented, and the repository contains measured held-out ViT v7
results as well as plotted CNN v3 evaluation evidence. The CNN v3 plots imply promising
performance on the plotted test set (about 82.18% accuracy and a charted ROC-AUC of
0.909), but the absent metric JSON, threshold, and test-set manifest limit
reproducibility and should be stated in submissions.

For complete, auditable CNN v3 evidence, retain the generated `cnn_v3_metrics.json`,
validation-selected threshold, test-set manifest/provenance, and the exact evaluated
checkpoint identifier alongside the plots. Until then, label the confusion-matrix
metrics as derived and do not claim that they demonstrate source-independent
generalization.

## 8. References and Related Project Files

- [Project Report 2](PROJECT_REPORT_2.md)
- [Evaluation report](../../EVALUATION_REPORT.md)
- [Evaluation methodology](../machine_learning/MODEL_EVALUATION.md)
- [Evaluation implementation](../../scripts/evaluate.py)
- [CNN/ViT fine-tuning and evaluation](../../scripts/finetune_local.py)
- [Metric helpers](../../src/evaluation/metrics.py)
- [Evaluation tests](../../tests/test_evaluation.py)
