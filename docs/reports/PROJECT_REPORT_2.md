# Project Report 2: VeritasLens

## AI Origin and Image Manipulation Detection

**Course:** AI2002 - Artificial Intelligence
**Project path:** Path A - Software-Based AI Project
**Application:** Streamlit (`streamlit_app.py`)
**Report date:** 6 December 2026
**Team size:** 3 students

| Student | Registration ID | Primary responsibility |
|---|---|---|
| Salman | i243004 | ViT model integration, dataset adaptation, model deployment, and report coordination |
| Faisal | i243032 | CNN training pipeline, preprocessing, testing, and evaluation evidence |
| Hassan | i243011 | Streamlit interface, provenance/ELA integration, report assets, and user workflow |

## 1. Problem Statement

Digital images can be generated or altered by AI tools and image-editing software.
It is difficult for a typical user to determine whether an image is real or AI-generated,
or whether it has been digitally manipulated, because compression, filters, and normal
camera processing can change the visual and statistical properties of an image.

VeritasLens addresses this as an educational first-pass screening problem. The system
accepts a JPEG or PNG image and runs learning-based image classification. It presents a
task-specific result, a confidence score, provenance metadata, and optional Error Level
Analysis (ELA). It does not claim to prove whether an image is authentic or manipulated.

## 2. Real-World Justification

Journalists, investigators, students, educators, and social-media users may need to
quickly screen a suspicious image before further verification. A whole-image prediction
is useful as an initial indicator: a ViT can support AI-origin screening, while a CNN
can support manipulation screening. The resulting class and probability help a user decide
whether to seek original files, examine metadata, or use professional forensic tools.

The system uses ML rather than a rule-based website because AI-origin and manipulation
appearance cannot be represented reliably by fixed hand-written rules. The input to each
model is a decoded RGB image. The ViT output is an AI-generation probability, and the
CNN output is a manipulation probability. These outputs are separate because the two
models answer different questions and must not be combined as one shared certainty score.

## 3. Selected Path

The group selected **Path A: Software-Based AI Project**. The project includes a usable
Streamlit application whose core function depends on neural-network inference:

- **Fine-tuned Vision Transformer (ViT v9):** real photo versus AI-generated image.
- **Custom CNN v4:** authentic versus manipulated image.

The software flow is input entry, model execution, and understandable presentation of
the result. It is not a conventional CRUD application or a rule-only dashboard.

## 4. Objectives

1. Build a Streamlit interface for JPEG and PNG upload.
2. Implement model-specific preprocessing and inference.
3. Fine-tune a Hugging Face ViT for AI-origin classification.
4. Train or fine-tune a CNN for manipulation classification.
5. Provide metadata and ELA as supporting investigative context.
6. Evaluate both models with accuracy, precision, recall, F1, and ROC-AUC.
7. Display confidence, limitations, and an evidence disclaimer.
8. Generate a downloadable analysis summary and temporary-session cleanup.
9. Configure remote checkpoint loading for Streamlit Community Cloud.

## 5. Methodology

### 5.1 Overall pipeline

1. Accept and validate a JPEG or PNG upload.
2. Check file signature, size, extension, and decodability.
3. Save the image temporarily for the active analysis session.
4. Inspect C2PA claims and EXIF/XMP metadata when available.
5. Run ViT v9, CNN v4, or both according to the user's selected mode.
6. Preprocess the RGB image using the selected model's requirements.
7. Produce task-specific probabilities and class labels.
8. Optionally generate ELA and a downloadable PDF summary.
9. Display the result with limitations and clear temporary session files.

```mermaid
flowchart TD
    U[User uploads JPEG or PNG] --> V[Validate file type, size, signature and decoding]
    V --> S[Create session-scoped temporary file]
    S --> M{Select classifier}
    M -->|AI origin| A[Resize 224x224 and ViT preprocessing]
    M -->|Manipulation| C[Resize 224x224 and CNN preprocessing]
    M -->|Both| B[Run ViT and CNN independently]
    A --> V9[Fine-tuned ViT v9]
    C --> C4[CNN v4]
    B --> V9
    B --> C4
    V9 --> O1[Real versus AI-generated probability]
    C4 --> O2[Authentic versus manipulated probability]
    S --> P[Inspect C2PA and EXIF/XMP metadata]
    S --> E[Generate optional ELA visualization]
    P --> R[Combine task outputs and limitations]
    E --> R
    O1 --> R
    O2 --> R
    R --> D[Streamlit result and PDF summary]
```

**Figure 1.** End-to-end VeritasLens pipeline.

## 6. Algorithm Description

### 6.1 Vision Transformer

The ViT divides the resized RGB image into image patches and processes patch
representations with transformer encoder attention. A classification head produces
scores for real (class 0) and AI-generated (class 1). The app applies the archived
operating threshold to convert the probability into a class.

**Input:** RGB image resized to 224 by 224 pixels.
**Output:** Probability of AI-generated origin.
**Decision:** At the archived threshold of 0.65, a probability at or above 0.65 is
classified as AI-generated; otherwise it is classified as real.

### 6.2 Custom CNN

The CNN processes the image through convolutional feature-extraction layers and a
dense classification head. It predicts whether the whole image is authentic or
manipulated.

**Input:** RGB image resized to 224 by 224 pixels and normalized for the CNN.
**Output:** Manipulation probability.
**Decision:** At the archived threshold of 0.31, a probability at or above 0.31 is
classified as manipulated; otherwise it is classified as authentic.

The thresholds are application-specific operating thresholds. They are not the same
as model confidence and do not provide calibrated forensic certainty.

## 7. Dataset and Hardware Description

### 7.1 Dataset description

The system uses different datasets and test sets for the two classifiers:

| Model | Training/evaluation context | Features | Target |
|---|---|---|---|
| ViT v9 | AI-origin/real-versus-AI dataset package | RGB pixels and model-specific 224x224 preprocessing | Real = 0, AI-generated = 1 |
| CNN v4 | CASIA and IMD2020 manipulation data | RGB pixels normalized to [0, 1] | Authentic = 0, Manipulated = 1 |

Preprocessing includes decoding and RGB conversion, 224 by 224 resizing, dataset-specific
normalization, and stratified train/validation/test workflows. Pixel-level deduplication
and separate split manifests may be used during training, but the current packaged
archives do not include test manifests or source-group metadata. Therefore, dataset
composition and complete leakage controls cannot be independently audited from those
archives alone.

### 7.2 Hardware and deployment

Training and fine-tuning were performed using GPU-capable Kaggle or local CUDA
workstations. The exact training hardware is recorded in the notebook/export workflow
when available. Inference is CPU-compatible for the deployed Streamlit application.

The software is expected to run on Linux in Python 3.11. The project targets a
Streamlit Community Cloud deployment with model archives stored separately from Git.
The combined model package is `artifacts/datasets/veritaslens-models.zip` and contains
the ViT weights and CNN checkpoint.

## 8. Implementation Details

| Component | File | Responsibility |
|---|---|---|
| Streamlit interface | `streamlit_app.py`, `theme.html`, `styles.css` | Upload, progress, results, download, and session controls |
| Configuration | `config.py` | Paths, labels, thresholds, file limits, and model names |
| Orchestration | `src/services/detection_service.py` | Coordinate validation, provenance, ELA, inference, and reporting |
| Image processing | `src/preprocessing/` | Decode, resize, normalize, and generate ELA |
| Model loading | `src/models/model_loader.py` | Load local, archive, Kaggle, or Hub checkpoints |
| ViT inference | `src/models/huggingface_image_classifier.py` | Run Hugging Face ViT inference |
| Prediction | `src/services/detection_service.py` | Assemble task-specific verdicts |
| PDF report | `src/services/report_service.py` | Generate downloadable analysis summary |
| Testing | `tests/` | Unit and integration coverage |

The application caches model resources and loads only the selected model(s). Missing
weights are reported as unavailable instead of being replaced with fabricated
predictions. Kaggle credentials are read from Streamlit secrets and are not committed
to the repository.

## 9. Testing

Software testing is separate from model evaluation:

- Upload validation tests for missing files, MIME type, size, signature, and corruption.
- Model-loader tests for local checkpoints and Kaggle-hosted archives.
- Streamlit workflow tests for invalid uploads and combined-model behavior.
- Archive tests for extraction of the combined ViT and CNN package.
- Syntax and package-import checks for the deployed application.

A focused validation run covering the Streamlit workflow and Kaggle loader passed
**13 tests**. The full repository test suite was previously reported as 199 passing
tests, but that run predates the newest v9/v4 archive and UI changes. It is therefore
not used as proof that the latest deployment is fully verified.

## 10. Results

The active checkpoint metrics are transcribed from JSON files included in the v9 and v4
model archives.

| Active checkpoint | Task | Test n | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ViT v9 | Real vs. AI-generated | 8,993 | 0.65 | 94.26% | 95.27% | 93.15% | 94.20% | 0.9864 |
| CNN v4 | Authentic vs. manipulated | 1,399 | 0.31 | 61.90% | 31.81% | 62.90% | 42.25% | 0.6795 |

**Latest accuracy update:** ViT v9 achieved **94.26% accuracy** on 8,993 archived test
examples, while CNN v4 achieved **61.90% accuracy** on 1,399 archived test examples.
The figures are evaluation-results data and are not guaranteed for new or out-of-domain
user uploads.

### 10.1 ViT v9

The ViT v9 confusion matrix is TN / FP / FN / TP = 4,290 / 208 / 308 / 4,187.
Its accuracy is 94.26% and ROC-AUC is 0.9864. These results indicate strong ranking
performance on the archived test set. They do not establish performance on arbitrary
internet images or on previously unseen AI-generation tools.

![ViT v9 confusion matrix](assets/vit-v9-confusion-matrix.png)

**Figure 2.** Held-out ViT v9 confusion matrix.

![ViT v9 ROC curve](assets/vit-v9-roc-curve.png)

**Figure 3.** Held-out ViT v9 ROC curve.

### 10.2 CNN v4

The CNN v4 confusion matrix is TN / FP / FN / TP = 671 / 418 / 115 / 195.
Its accuracy is 61.90%, positive precision is 31.81%, recall is 62.90%, F1 is 42.25%,
and ROC-AUC is 0.6795.

The 31.81% precision means that many positive manipulated predictions in the saved test
evaluation were false positives. The CNN is therefore a cautious screening aid and must
not be used alone as proof of tampering.

![CNN v4 confusion matrix](assets/cnn-v4-confusion-matrix.png)

**Figure 4.** Held-out CNN v4 confusion matrix.

![CNN v4 ROC curve](assets/cnn-v4-roc-curve.png)

**Figure 5.** Held-out CNN v4 ROC curve.

## 11. User Interface Screenshots

The screenshots show the Streamlit interface and the updated model status. The homepage
shows the VeritasLens branding and live v9 checkpoint wording. Evaluation screenshots
use archived plots and recorded metrics; they must not be presented as newly retrained
results.

![Live deployed homepage](assets/app-live-deployed-homepage.png)

**Figure 6.** Current deployed homepage captured from the Streamlit application.

![Analysis workspace](assets/app-analysis-workspace.png)

**Figure 7.** Analysis workspace showing task selection, provenance stage, and result states.
Some labels in older workspace screenshots are historical and must be read with the
current v9/v4 metric table.

![Held-out evaluation workspace](assets/app-heldout-evaluation.png)

**Figure 8.** Archived evaluation workspace. It shows historical v7/v3 UI values and is
included only to document earlier project screenshots.

## 12. Limitations

1. A model result is an image-level label, not a manipulation-region mask.
2. ViT and CNN solve different tasks and cannot be merged into one probability.
3. The packaged archives do not provide test manifests or complete source metadata.
4. Test performance may not generalize to social-media recompression or unseen editing tools.
5. ELA highlights compression inconsistencies but does not prove manipulation.
6. EXIF/XMP metadata can be missing or edited.
7. C2PA trust verification depends on configured trust anchors.
8. Public deployment availability depends on Streamlit runtime, secrets, and checkpoint hosting.
9. The app does not store user images permanently; results are limited to the session.

The system is an educational investigative aid. Its output is not certified forensic evidence.

## 13. Work Division

| Member | Responsibilities |
|---|---|
| Salman (i243004) | ViT data adaptation, checkpoint fine-tuning, Hugging Face/Kaggle model packaging, deployment configuration, and report integration |
| Faisal (i243032) | CNN training and evaluation, preprocessing/normalization, model metrics, test artifacts, and accuracy analysis |
| Hassan (i243011) | Streamlit UI, upload workflow, provenance/ELA integration, PDF summary, screenshot capture, and final presentation |

All members reviewed the implementation, model limitations, and final report.

## 14. Conclusion

VeritasLens is a complete Path A software application that uses a fine-tuned ViT and a
custom CNN to provide two meaningful image-analysis predictions. It includes upload
validation, metadata inspection, optional ELA, downloadable reporting, and a Streamlit
interface.

The packaged v9 ViT reports 94.26% held-out accuracy and 0.9864 ROC-AUC on 8,993 test
examples. The v4 CNN reports 61.90% held-out accuracy, 31.81% positive precision, and
0.6795 ROC-AUC on 1,399 test examples. The CNN result requires more caution because of
its false-positive rate. The report is conservative about reproducibility because test
manifests and complete run metadata are not included in the checkpoint archives.

The project demonstrates the complete ML pipeline: dataset preparation, model training,
evaluation, deployment packaging, and interactive presentation. The required next step
is independent verification on documented, source-disjoint test data and a verified
public Streamlit deployment.
