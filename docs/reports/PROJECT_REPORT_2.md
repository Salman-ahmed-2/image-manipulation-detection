# Project Report 2: VeritasLens

## AI Origin and Image Manipulation Detection

**Course:** AI2002 - Artificial Intelligence  
**Project path:** Path A - Software-Based AI Project  
**Application:** Streamlit (`streamlit_app.py`)  
**Report date:** 6 December 2026  
**Project team:** VeritasLens student project team

> **Scope and evidence note:** VeritasLens implements two distinct image-classification
> tasks. The evaluated ViT predicts *real photo vs. AI-generated*; the active CNN predicts
> *authentic vs. manipulated*. Their outputs are not interchangeable. The repository
> contains held-out results for ViT v7 and a CNN v3 test confusion-matrix plot. CNN v3
> threshold-dependent metrics in this report are derived from that plot because the
> original CNN v3 metrics JSON and test manifest are not present. See the
> [ML evaluation report](ML_EVALUATION_REPORT.md) for all evidence and caveats.

## 1. Problem Statement

Digital images are routinely shared as evidence in news, public discussion, education,
and research. Editing tools make it easy to splice content from another image, copy and
move a region within an image, or generate a plausible image with a generative model.
Visual inspection alone can miss subtle edits, while metadata may be stripped or altered.

This project addresses the practical need for an accessible first-pass image screening
tool. Given a JPEG or PNG, the system validates the upload and can run a selected
supervised image classifier, inspect provenance metadata, and generate an Error Level
Analysis (ELA) visualization. The classifier returns a task-specific label and model
score; the result is an investigative cue, not proof of authenticity or manipulation.

## 2. Real-World Justification

For a newsroom, student researcher, or fact-checker, a rapid first-pass review can help
prioritize which submitted images need additional human investigation before publication
or citation. The system addresses two related but different questions:

1. **Synthetic origin:** Is this image more consistent with the model's real-photo or
   AI-generated training classes?
2. **Image tampering:** Is this image more consistent with the authentic or manipulated
   training classes?

The ViT is appropriate for the first question because its patch-based self-attention
processes relationships across an image and is trained for real-versus-AI classification.
The custom CNN is intended for the second question: learned convolutional filters can
identify local texture and image-residual patterns associated with the manipulation
examples in its training data. Each model takes an RGB image and returns a score for its
own positive class. The UI presents these tasks separately so users do not mistake an
AI-origin score for a manipulation probability.

Metadata inspection and ELA complement, rather than replace, learned classification.
Metadata can provide provenance clues, and ELA can make JPEG recompression differences
visible to a person reviewing an image. Either can be absent, misleading, or ambiguous.

## 3. Selected Path

**Path A - Software-Based AI Application** is selected. VeritasLens is an interactive
Streamlit application whose central functions include supervised neural-network
inference. It is not only a static dashboard: a user can upload an image, select a model,
run inference, and review a task-specific prediction and supporting analysis.

The project includes two active model choices:

| Model | Learning task | Input | Output |
|---|---|---|---|
| Fine-tuned Hugging Face ViT v7 | Real photo (0) vs. AI-generated (1) | RGB image, processed at 224 x 224 | Softmax score for AI-generated and a thresholded label |
| CASIA + IMD2020 Custom CNN v3 | Authentic (0) vs. manipulated (1) | RGB image resized to 224 x 224 and scaled to [0, 1] | Sigmoid score for manipulated and a thresholded label |

Combined mode runs both tasks and displays individual model results. It does not merge
their scores into one shared probability.

## 4. Objectives

- Deliver a usable Streamlit upload-to-result workflow for JPEG and PNG images.
- Apply input validation and model-specific image preprocessing before inference.
- Provide real-photo/AI-generated and authentic/manipulated classification options.
- Display provenance clues and optional ELA alongside clear interpretation warnings.
- Provide an understandable result with the model task, score, threshold, and limitations.
- Evaluate models on held-out data using appropriate classification metrics.
- Keep uploaded images in temporary, session-scoped storage rather than a persistent
  application database.
- Verify application components with automated tests using synthetic images and mocked
  inference where appropriate.

## 5. Methodology

1. **Define the tasks and labels.** Treat AI-origin classification and manipulation
   classification as separate supervised binary problems.
2. **Prepare labeled data.** Use dataset labels and documented class mappings. For
   ArtiFact, use the `metadata.csv` target (`real = 0`, `fake = 1`). For CASIA,
   filename prefixes map authentic `Au_` images to 0 and tampered `Tp_` images to 1.
3. **Separate data partitions.** Train on training data, use validation data for model
   selection and threshold decisions, and reserve the test split for final metrics.
   The documented ArtiFact evaluation uses source/generator-disjoint partitions.
4. **Preprocess images.** Decode uploads as RGB, resize to the chosen model's required
   dimensions, and apply that model's normalization/image processor.
5. **Train and run neural models.** Use a fine-tuned Vision Transformer for AI-origin
   classification and a custom convolutional network for manipulation classification.
6. **Evaluate.** Report accuracy, precision, recall, F1, ROC-AUC, and confusion-matrix
   counts where saved evaluation evidence is available. Keep results tied to their
   checkpoint, data split, and threshold.
7. **Integrate and present.** The Streamlit UI validates the input, invokes the selected
   service, and presents the result, metadata, optional ELA, limitations, and PDF summary.
8. **Test and clean up.** Run the pytest suite and provide session cleanup for temporary
   uploaded files and generated artifacts.

## 6. Algorithm Description

### 6.1 Fine-Tuned Vision Transformer (ViT v7)

The ViT image processor prepares the RGB input for the fine-tuned Hugging Face
image-classification checkpoint. The image is represented as patches; self-attention
learns relationships among patches before the classifier produces class logits. Softmax
converts the logits into class scores. The application uses the score for the `FAKE`
class as the AI-generated score and applies an app threshold of 0.50.

**Input:** RGB image, processed to the checkpoint's 224 x 224 input.  
**Output:** Real-photo or AI-generated label and an AI-generated score in [0, 1].  
**Use:** Flag an image for further review when the score meets the configured decision
threshold; do not treat the score as calibrated certainty.

### 6.2 Custom CNN (CASIA + IMD2020 v3)

The documented custom CNN uses four Conv2D blocks with batch normalization, max pooling,
and spatial dropout, followed by dense classification layers and a one-unit sigmoid
output. Convolution layers learn local visual features; pooling reduces spatial size;
normalization and dropout support training stability and regularization.

**Input:** RGB image resized to 224 x 224 and scaled to [0, 1].  
**Output:** Authentic or manipulated label and a sigmoid score for the manipulated class.  
**Use:** Support preliminary triage for suspected image edits. The saved v3 confusion
matrix covers 13,219 examples; its metrics can be derived from the plot, but the
threshold and test-set provenance are not recorded with the available artifact.

### 6.3 Supporting Analysis

The ELA service recompresses the image as JPEG, computes and enhances the pixel
difference, and displays the result separately from model inference. ELA is not a second
model input in the active app. C2PA/EXIF/XMP inspection presents provenance evidence or
clues; only appropriately trusted C2PA evidence can be treated as verified provenance.

## 7. System Architecture and Workflow

```mermaid
flowchart TD
    U[User selects JPEG or PNG] --> UI[Streamlit upload interface]
    UI --> V[Validate extension, size, signature, and decodability]
    V --> T[Save temporarily in session-scoped storage]
    T --> P[Inspect C2PA and EXIF/XMP provenance]
    P --> M{Selected classification task}
    M -->|AI origin| VP[ViT preprocessing: RGB 224 x 224]
    VP --> VI[Fine-tuned ViT v7: patch attention and softmax]
    M -->|Manipulation| CP[CNN preprocessing: RGB 224 x 224, scale to 0-1]
    CP --> CI[Custom CNN v3: convolution blocks and sigmoid]
    M -->|Both| BI[Run both task-specific paths independently]
    BI --> R[Show each task result separately]
    VI --> R
    CI --> R
    P --> R
    T --> E[Optional ELA recompression and difference image]
    E --> R
    R --> D[Streamlit result, limitations, and optional PDF summary]
    D --> C[Clear session and temporary files]
```

**Figure 1.** End-to-end upload, validation, provenance, model inference, result display,
and session cleanup pipeline. ELA is an optional parallel analysis, not a model input.

The supported entry point is `streamlit run streamlit_app.py`. The legacy Flask prototype
is not the user-facing application or launch path.

### Streamlit Application Screenshots

![VeritasLens landing page](assets/app-homepage.png)

**Figure 2.** Streamlit application landing page and project overview.

![Model selection and analysis workspace](assets/app-analysis-workspace.png)

**Figure 3.** Interactive model-selection and analysis workspace, including the
manipulation v3 evaluation-status notice. This UI status is stale: the repository
contains separate CNN v3 evaluation plots, described in the ML evaluation report.

![Held-out evaluation panel](assets/app-heldout-evaluation.png)

**Figure 4.** Application's ViT v7 held-out metrics panel. Its CNN v3 status is stale;
the schematic ViT ROC display is explicitly identified as not the measured test curve.

## 8. Dataset and Hardware

### 8.1 ArtiFact: Real vs. AI-Generated

The ViT v7 evaluation artifacts identify the source dataset as **ArtiFact: A Large-Scale
Dataset with Artificial and Factual Images**. The project uses a balanced subset rather
than claiming to have evaluated every image in the full published dataset.

| Split | Real | AI-generated | Total |
|---|---:|---:|---:|
| Train | 49,998 | 50,000 | 99,998 |
| Validation | 5,000 | 5,000 | 10,000 |
| Held-out test | 5,000 | 5,000 | 10,000 |

Labels come from the dataset's `metadata.csv` target. Test sources/generators are
`coco`, `glide`, `metfaces`, `projected_gan`, `star_gan`, and `vq_diffusion`; the recorded
protocol separates source groups across the train, validation, and test splits to reduce
source leakage.

### 8.2 CASIA and IMD2020: Authentic vs. Manipulated

The manipulation pipeline documents CASIA v1.0 (1,721 images: 800 authentic and 921
tampered) and CASIA v2.0 (12,614 images: 7,491 authentic and 5,123 tampered). CASIA v1.0
contains splicing examples; v2.0 includes splicing and copy-move examples. The active
CNN v3 is described as trained on CASIA and fine-tuned on IMD2020. Dataset counts and
the exact test-set provenance for the plotted v3 evaluation are not recorded alongside
the plot. The saved confusion matrix reports 13,219 examples; see the ML evaluation
report for plot-derived metrics and their limitations.

Both CASIA datasets are for academic/research use; original images must be obtained from
authorised sources and should not be redistributed with the project. Filename prefixes
map `Au_` to authentic and `Tp_` to manipulated.

### 8.3 Hardware and Runtime

The project documentation describes student development laptops with approximately
8-16 GB RAM and Google Colab GPU access (T4/V100 class where available) for training.
The exact hardware used to produce the saved ViT checkpoint is not recorded in its
evaluation metadata. The Streamlit app performs inference at runtime and does not
require the training dataset to be present, but the selected checkpoint must be
available. JPEG/PNG uploads are limited to 16 MB by configuration.

## 9. Implementation Details

- **UI and orchestration:** Streamlit in `streamlit_app.py`; model and service logic is
  separated under `src/models/`, `src/services/`, and `src/preprocessing/`.
- **Image ingestion:** JPEG/PNG upload validation, format/signature checks, decoding,
  size limits, and session-scoped temporary storage.
- **Inference:** Hugging Face Transformers/PyTorch for the ViT; TensorFlow/Keras for the
  custom CNN. Model-specific labels, thresholds, and preprocessing are configured
  separately.
- **Provenance and visualization:** C2PA and EXIF/XMP metadata are presented with
  verification caveats. ELA uses Pillow and remains an optional visual aid.
- **Results:** Task-specific prediction label, score, model/threshold details, notices,
  optional ELA view, and downloadable PDF summary.
- **Privacy:** No persistent user database is used. Users can clear the active session
  and its temporary files; uploaded images are not intended for permanent storage.
- **Deployment:** The repository documents Streamlit Community Cloud as the deployment
  target, but contains no verified public deployment URL. A live hosted URL remains to
  be added after deployment is completed and checked.

## 10. Testing

The complete project suite was run with pytest:

```text
199 passed in 44.85s
```

Coverage includes input validation and failure cases, image loading/resizing/normalizing,
ELA generation, metadata inspection, model prediction adapters, service orchestration,
PDF generation, and Streamlit upload/analysis workflow tests. The tests use synthetic
images and mock models where appropriate; passing these tests verifies software
behavior, not real-world model accuracy. The ViT metrics below come from the saved
held-out test evaluation, not from the unit tests.

## 11. Results and Interpretation

### 11.1 ViT v7 Held-Out ArtiFact Results

The evaluation covers 10,000 source-disjoint test images with an equal number of real
and AI-generated examples. The application currently uses threshold 0.50. The 0.9844
alternative was selected using validation data and is reported as a separate operating
point.

| Metric | App threshold 0.50 | Validation-selected threshold 0.9844 |
|---|---:|---:|
| Accuracy | 74.35% | 74.99% |
| Precision (AI-generated) | 70.36% | 74.51% |
| Recall (AI-generated) | 84.16% | 75.96% |
| F1 (AI-generated) | 76.64% | 75.23% |
| ROC-AUC | 0.8182 | 0.8182 |
| Confusion matrix (TN / FP / FN / TP) | 3,227 / 1,773 / 792 / 4,208 | 3,701 / 1,299 / 1,202 / 3,798 |

At the app threshold, recall is higher but there are more false positives. At the
validation-selected threshold, accuracy is slightly higher and the false-positive count
is lower, while more AI-generated examples are missed. ROC-AUC summarizes ranking
performance across thresholds; it does not identify a universally best operating point.

The held-out source results vary considerably: the documented accuracy is 89.74% on
the `coco` real-image group and 30.91% on the `metfaces` real-artwork group at threshold
0.9844. On the `glide` group, accuracy is 60.40%. These results show the importance of
domain and generator shift and do not support generalization claims for arbitrary
internet images.

### 11.2 Manipulation-Detection Results

The active Custom CNN v3 has a saved confusion-matrix and ROC plot. From the displayed
test confusion counts (TN / FP / FN / TP = 5,487 / 1,156 / 1,199 / 5,377; n = 13,219),
the derived accuracy is 82.18%, precision 82.31%, recall 81.77%, F1 82.04%, and
specificity 82.60%. Its saved ROC plot reports AUC = 0.909. These are plot-derived
figures: the exact threshold, raw metric JSON, test manifest, and evaluated checkpoint
identity are not available to independently verify. The detailed evidence assessment is
in the [ML evaluation report](ML_EVALUATION_REPORT.md).

Historical manipulation baselines are shown only as context:

| Historical checkpoint | Test split | Accuracy | F1 | ROC-AUC |
|---|---|---:|---:|---:|
| Earlier CASIA-only Custom CNN | CASIA v2, n = 1,832 | 62.50% | 53.61% | 0.6501 |
| Earlier CASIA-only Custom CNN | CASIA v1 cross-dataset, n = 937 | 46.96% | 63.43% | 0.4899 |
| Legacy MobileNetV2 | CASIA, n = 2,154 | 67.32% | 61.53% | 0.7217 |

These are older checkpoints and differing test splits; they do not establish the
performance of v3 and should not be compared as if measured on one common test set.

## 12. Limitations and Risks

- **Generalization:** The evaluated ViT has substantial source-group variation. Results
  on one balanced benchmark subset do not guarantee performance on new cameras, editing
  pipelines, image generators, art, or social-media recompression.
- **CNN v3 reproducibility gap:** Evaluation plots exist, but the raw v3 metrics JSON,
  decision threshold, test manifest, and checkpoint identity are not available with the
  plot. The confusion-matrix metrics are therefore derived rather than directly
  verified. Historical baseline scores must not be attributed to v3.
- **Whole-image labels:** The classifiers return image-level classes; they do not locate
  manipulated pixels or provide segmentation masks.
- **Threshold and score interpretation:** A model score is not a calibrated probability
  of truth. Changing a threshold changes false-positive and false-negative trade-offs.
- **ELA:** ELA is JPEG-oriented and can highlight normal edges or compression history.
  Re-saving, multiple compression generations, or PNG-to-JPEG conversion may weaken or
  distort evidence.
- **Provenance metadata:** EXIF/XMP strings can be edited, and metadata may be absent.
  A missing marker does not prove authenticity; only configured trusted C2PA validation
  can establish a trusted claim.
- **Deployment evidence:** The app is implemented for Streamlit, but this repository
  does not record a verified Streamlit Community Cloud deployment URL.
- **Forensic use:** The application is an educational screening aid, not certified
  forensic evidence. Independent expert review is required for consequential decisions.

## 13. Conclusion

VeritasLens satisfies the core Path A software-AI requirement by providing an
interactive Streamlit image-analysis application backed by supervised neural-network
classifiers. Its ViT v7 produces measurable real-versus-AI results on a documented,
source-disjoint ArtiFact test subset, while the separate CNN is intended for
authentic-versus-manipulated classification. The Streamlit workflow also presents
provenance clues and ELA without treating them as proof.

The evidence supports a useful educational first-pass screening tool, not a universal
forgery detector. The most important next steps are to publish and verify the Streamlit
deployment, and preserve the CNN v3 metrics JSON, threshold, checkpoint identity, and
test manifest so the existing evaluation plots can be reproduced and audited.

## 14. References

1. Dong, J., Wang, W., and Tan, T. (2013). *CASIA Image Tampering Detection Evaluation
   Database*. ChinaSIP, pp. 422-426. DOI:
   [10.1109/ChinaSIP.2013.6625374](https://doi.org/10.1109/ChinaSIP.2013.6625374).
2. *ArtiFact: A Large-Scale Dataset with Artificial and Factual Images*. Dataset record:
   [Kaggle: awsaf49/artifact-dataset](https://www.kaggle.com/datasets/awsaf49/artifact-dataset);
   paper: [arXiv:2302.11970](https://arxiv.org/abs/2302.11970).
3. VeritasLens project sources: [Project overview](../PROJECT_OVERVIEW.md),
   [system architecture](../architecture/SYSTEM_ARCHITECTURE.md),
   [dataset overview](../dataset/DATASET_OVERVIEW.md),
   [ML overview](../machine_learning/ML_OVERVIEW.md),
   [evaluation report](../../EVALUATION_REPORT.md), and
   [Viva and demo guide](../VIVA_AND_DEMO_GUIDE.md).
