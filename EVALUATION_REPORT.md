# Active Model Evaluation — VeritasLens Streamlit Application

**Prepared:** 6 December 2026
**Active checkpoints:** Fine-tuned ViT v9 and CASIA + IMD2020 Custom CNN v4

VeritasLens uses two classifiers for different tasks: ViT v9 predicts **real photo vs.
AI-generated**, while CNN v4 predicts **authentic vs. manipulated**. Their scores are
not directly comparable.

| Active model | Test examples | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| ViT v9, real vs. AI-generated | 8,993 | 0.65 | 94.26% | 95.27% | 93.15% | 94.20% | 0.9864 |
| CNN v4, authentic vs. manipulated | 1,399 | 0.31 | 61.90% | 31.81% | 62.90% | 42.25% | 0.6795 |

The ViT v9 confusion counts (TN / FP / FN / TP) are **4,290 / 208 / 308 / 4,187**.
CNN v4 counts are **671 / 418 / 115 / 195**. CNN v4's 31.81% positive precision
means many manipulated predictions were false positives in its saved test results.

## Archived evaluation plots

![ViT v9 confusion matrix](docs/reports/assets/vit-v9-confusion-matrix.png)

![ViT v9 ROC curve](docs/reports/assets/vit-v9-roc-curve.png)

![CNN v4 confusion matrix](docs/reports/assets/cnn-v4-confusion-matrix.png)

![CNN v4 ROC curve](docs/reports/assets/cnn-v4-roc-curve.png)

## Evidence limits

Metrics are transcribed from the JSON files packaged in
`artifacts/datasets/finetuned_vit_v9.zip` and
`artifacts/datasets/finetuned_cnn_v4.zip`. The archives do not include test manifests or
complete run metadata needed to independently verify dataset composition, source-group
separation, or checkpoint-to-test provenance. Treat the figures as the archived training
run results, not a performance guarantee for arbitrary uploaded images. The CNN result
in particular needs cautious interpretation because of its low positive precision.

For full per-model interpretation and limitations, see the [machine learning evaluation
report](docs/reports/ML_EVALUATION_REPORT.md).
