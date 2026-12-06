# Project Report: VeritasLens

## AI Origin and Image Manipulation Detection

**Course:** AI2002 — Artificial Intelligence
**Project path:** Path A — Software-Based AI Project
**Application:** Streamlit (`streamlit_app.py`)
**Report date:** 6 December 2026
**Project team:** VeritasLens student project team

## 1. Problem and scope

VeritasLens is an educational first-pass image-analysis application for JPEG and PNG
uploads. It provides two separate supervised classification tasks: identifying images
as real photos or AI-generated, and classifying images as authentic or manipulated.
The model output is a screening cue, not proof of origin or tampering. Provenance
metadata and Error Level Analysis (ELA) provide additional investigative context.

## 2. Application and model choices

The supported user interface is Streamlit, launched with
`streamlit run streamlit_app.py`. The app validates an image, stores it temporarily for
the session, runs the selected inference path, and presents the result with model
limitations. Users can also inspect metadata, view optional ELA, download a summary, and
clear session files.

| Active checkpoint | Task | Input/output summary |
|---|---|---|
| Fine-tuned ViT v9 | Real photo (0) vs. AI-generated (1) | RGB image; softmax class score; app threshold 0.65 |
| CASIA + IMD2020 Custom CNN v4 | Authentic (0) vs. manipulated (1) | RGB image scaled to [0, 1]; sigmoid score; app threshold 0.31 |

The classifiers solve different tasks; their scores are not a shared probability and
must not be compared directly. Combined mode displays the task-specific outputs
separately.

## 3. Method and architecture

The application separates the Streamlit interface from service orchestration,
preprocessing, model inference, and report generation. Upload validation checks the
file type, size, signature, and decodability. The image is passed through the selected
model's own preprocessing and inference path. ELA is an optional JPEG recompression
visualization, not a model input. Metadata can be absent or altered, and ELA patterns
are not definitive evidence.

```mermaid
flowchart TD
    U[Upload JPEG or PNG] --> V[Validate and store for session]
    V --> P[Inspect provenance metadata]
    P --> M{Choose task}
    M -->|AI origin| T[ViT v9]
    M -->|Manipulation| C[CNN v4]
    M -->|Both| B[Run both separately]
    T --> R[Show task result and limitations]
    C --> R
    B --> R
    P --> R
    V --> E[Optional ELA visualization]
    E --> R
    R --> D[Optional summary and session cleanup]
```

**Figure 1.** Streamlit upload, analysis, and result workflow.

## 4. Model evaluation

The current metrics are taken from JSON files included in the active checkpoint
archives. The archives do not include test manifests or complete run metadata; dataset
composition, source-group separation, and checkpoint-to-test provenance cannot be
independently verified from those files.

| Checkpoint | Test n | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| ViT v9, real vs. AI-generated | 8,993 | 0.65 | 94.26% | 95.27% | 93.15% | 94.20% | 0.9864 |
| CNN v4, authentic vs. manipulated | 1,399 | 0.31 | 61.90% | 31.81% | 62.90% | 42.25% | 0.6795 |

### ViT v9 evaluation plots

![ViT v9 confusion matrix](assets/vit-v9-confusion-matrix.png)

**Figure 2.** ViT v9 confusion matrix; TN / FP / FN / TP = 4,290 / 208 / 308 / 4,187.

![ViT v9 ROC curve](assets/vit-v9-roc-curve.png)

**Figure 3.** ViT v9 archived ROC curve (AUC 0.9864).

### CNN v4 evaluation plots

![CNN v4 confusion matrix](assets/cnn-v4-confusion-matrix.png)

**Figure 4.** CNN v4 confusion matrix; TN / FP / FN / TP = 671 / 418 / 115 / 195.

![CNN v4 ROC curve](assets/cnn-v4-roc-curve.png)

**Figure 5.** CNN v4 archived ROC curve (AUC 0.6795).

CNN v4's 31.81% positive precision means many manipulated predictions were false
positives in its saved test results. It should not be used by itself to establish that
an image was tampered with. ViT v9's metrics also do not prove performance on arbitrary
images; broader testing on documented independent data is needed.

For metric provenance, definitions, and full limitations, see the [machine learning
evaluation report](ML_EVALUATION_REPORT.md) and [active evaluation summary](../../EVALUATION_REPORT.md).

## 5. Dataset, privacy, and limitations

The project includes training and evaluation workflows for ArtiFact and CASIA/IMD2020
data. Dataset licensing and access terms must be followed; source datasets are not
redistributed by the application. The active archive metric files do not identify the
evaluated test examples, so this report does not infer dataset counts or claim that the
splits are source-disjoint.

Uploaded images are processed in memory and temporary session-scoped storage. No
persistent user database is used. The models output image-level classes and do not
produce manipulation localization masks. Model scores may not be calibrated; threshold
changes alter the false-positive/false-negative balance. ELA can highlight ordinary
edges and compression history. EXIF/XMP metadata may be missing or edited. The app is an
educational aid and is not certified forensic evidence.

## 6. Software testing and delivery status

The repository documents a prior run of 199 passing tests in
[`TEST_RUN_RESULTS.md`](../testing/TEST_RUN_RESULTS.md). That test record predates the
latest v9/v4 archive-loading changes and should not be treated as verification of those
changes. Model evaluation metrics are separate from software test results.

The project entry point is `streamlit run streamlit_app.py`. No verified public
Streamlit deployment URL is recorded in this repository. A deployment should be listed
only after it is live and checked.

## 7. Conclusion

VeritasLens provides a Streamlit image-analysis workflow with two distinct classifiers,
metadata inspection, optional ELA, and session cleanup. The archived ViT v9 result is
strong on its reported test set, while CNN v4 has low positive precision and needs
particularly cautious use. Missing test manifests and run metadata limit independent
reproduction and generalization claims. The app is best presented as an educational
screening tool that supports, but does not replace, human review.
