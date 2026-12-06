# Project Scope: Streamlit Image Origin and Manipulation Analysis

**Document Type:** Project Scope Definition
**Version:** 1.0
**Last Updated:** November 2026

---

## 1. Scope Overview

This document formally defines the boundaries of the **Image Manipulation Detection System** semester project. It specifies which features will be built, which are explicitly excluded, the constraints the team operates under, and the assumptions that underpin planning decisions.

The supported user-facing application is a **Streamlit app** launched with `streamlit run streamlit_app.py`. It accepts JPEG and PNG uploads and offers two distinct classification tasks: an ArtiFact-trained ViT classifies real versus AI-generated images, and a CASIA + IMD2020 CNN classifies authentic versus manipulated images. Users can also view provenance metadata, an ELA visualization, and a downloadable PDF summary. The models address different tasks; their scores must not be combined or compared as if they measured the same outcome. Results are preliminary screening aids, not proof.

---

## 2. In-Scope Features

The following features are committed to for the final project submission. Priority levels are assigned to guide development ordering.

| ID | Feature | Description | Priority |
|---|---|---|---|
| F-01 | Streamlit Image Upload | Accept one JPEG or PNG image through the Streamlit-powered studio | High |
| F-02 | Input Validation | Enforce format, size, image signature, and decoding checks with clear errors | High |
| F-03 | Temporary Session Storage | Store uploads and generated artifacts temporarily under a session identifier | High |
| F-04 | Model Selection | Offer ViT, CASIA CNN, or both; show unavailable-model errors when weights are missing | High |
| F-05 | Model-Specific Preprocessing | Apply the matching image processor and label mapping for each classifier | High |
| F-06 | Prediction Results | Show task name, positive class, score type, threshold, and limitation notice | High |
| F-07 | Provenance Inspection | Inspect C2PA and EXIF/XMP data as clues; only configured trusted claims may short-circuit inference | High |
| F-08 | ELA Visualization | Generate and display ELA as an investigative visualization with its disclaimer | High |
| F-09 | PDF Summary | Allow download of a report for a completed analysis | High |
| F-10 | Progress and Recovery Feedback | Show upload, analysis, waiting, and error states without losing the page position | High |
| F-11 | Session Cleanup | Let users clear an upload and remove its temporary files | High |
| F-12 | Streamlit Community Cloud Delivery | Publish the Streamlit app and provide its URL as a course deliverable | High |

---

## 3. Out-of-Scope Features

The following features are **explicitly excluded** from this project. They will not be implemented, partially implemented, or stubbed out.

| Excluded Feature | Reason for Exclusion |
|---|---|
| **User authentication and login system** | Adds significant complexity (session management, password hashing, account recovery) disproportionate to a 4–6 week academic project |
| **Persistent user database** | No user data is stored; there is no need for a relational or document database beyond optional in-memory session history |
| **Payment or subscription system** | The system is free, open-source, and academic; no commercial functionality is required |
| **Non-Streamlit hosting infrastructure** | AWS/GCP/Azure provisioning and a general-purpose CI/CD pipeline are out of scope; the course deployment target is Streamlit Community Cloud |
| **Real-time video analysis** | Video forensics requires frame extraction, temporal analysis, and far greater computational resources than available within scope |
| **Audio or document forensics** | The system is image-only; audio deepfake detection and PDF forensics are separate research areas |
| **RAW, TIFF, BMP, WebP, HEIC format support** | CASIA dataset is JPEG-centric; ELA is most reliable on JPEG images; added format support increases complexity |
| **Pixel-level forgery mask output** | Region localisation (producing a segmentation mask of tampered pixels) is a significantly harder task beyond binary classification |
| **Admin dashboard** | No administrative interface, user management, or analytics dashboard will be built |
| **Multi-language / internationalisation (i18n)** | UI will be in English only |
| **Separate Flask user interface** | The legacy Flask routes and templates are not the supported application or launch path; the user interface is Streamlit |
| **Mobile app (iOS/Android)** | The responsive Streamlit page covers mobile browsers; a native app is not in scope |
| **Automated retraining pipeline** | Model retraining in response to new data or user feedback is not implemented |
| **Professional forensic certification output** | The system will not produce output suitable for legal, journalistic, or certified forensic use |

---

## 4. Constraints

### 4.1 Time Constraint

| Constraint | Detail |
|---|---|
| Total project duration | 4–6 weeks from project brief to submission |
| Weekly team meeting cadence | Minimum 2 meetings per week (planning + review) |
| Submission deadline | Fixed by course schedule; no extensions assumed |

### 4.2 Team Constraint

| Constraint | Detail |
|---|---|
| Team size | 4 members |
| All members are students | No prior professional experience in production ML deployment assumed |
| Part-time commitment | Team members balance coursework across multiple subjects simultaneously |

### 4.3 Hardware Constraint

| Constraint | Detail |
|---|---|
| Development hardware | Standard student laptops (8–16 GB RAM, CPU-only training is slow) |
| GPU access | Google Colab (free tier) used for model training; T4/V100 GPU available for limited hours |
| Local inference | Inference at request time must run on CPU within 10 seconds for a single image |
| Storage | CASIA v2.0 is ~5 GB; local SSD space required; dataset not stored in Git |

### 4.4 Software Constraint

| Constraint | Detail |
|---|---|
| Python version | 3.11+ (supported by the Streamlit app and dependencies) |
| TensorFlow version | 2.x; must be compatible with Python 3.11 and local CUDA version |
| Operating system | Linux primary; macOS and Windows supported via virtual environment |

---

## 5. Assumptions

1. **Dataset availability:** The ViT training and evaluation artifacts use the ArtiFact dataset and source-grouped splits. The manipulation classifier uses CASIA and IMD2020. Dataset access and redistribution terms vary; the model scores must remain tied to their documented data.
2. **Dataset metadata:** Training inputs use the documented source labels and split manifests. Do not infer labels from unverified metadata or mix groups across train, validation, and test partitions.
3. **Google Colab access:** Training may use Google Colab or another GPU environment; the interactive app does not require the training datasets.
4. **Model checkpoint availability:** The large ViT and CASIA CNN weights must be restored locally or made accessible through their configured model source before those classifiers are available.
5. **Streamlit is the application entry point:** Local demos use `streamlit run streamlit_app.py`; the course cloud demo uses Streamlit Community Cloud.
6. **Single-user concurrent access:** The application is assumed to serve one user at a time for academic demonstration. No load balancing or concurrency management is required.
7. **ELA interpretation:** ELA may highlight compression differences but can produce false positives and false negatives. It is shown as a visual aid, not proof of manipulation.

---

## 6. Dependencies

### 6.1 External Dependencies

| Dependency | Type | Risk | Mitigation |
|---|---|---|---|
| ArtiFact, CASIA, and IMD2020 data access | External data sources | Medium — access and licenses differ | Document provenance, use approved sources, and do not redistribute restricted data |
| Model checkpoint access | Local or Hugging Face storage | Medium — large weights are not all tracked in Git | Restore the exact checkpoint or configure the model repository secrets |
| Google Colab GPU quota | Cloud compute resource | Medium — free tier has session time limits | Train in batches; checkpoint models frequently; consider Kaggle Notebooks as fallback |
| PyPI package availability | Internet (pip) | Low | Pin all versions in `requirements.txt`; use `pip freeze` for exact reproducibility |

### 6.2 Internal Dependencies

| Component | Depends On |
|---|---|
| `detection_service.py` | `model_loader.py`, `predictor.py`, `image_normalizer.py` |
| `ela_service.py` | `ela_generator.py` |
| `report_service.py` | Prediction result dict + ELA image path |
| `train_cnn.py` / `train_mobilenet.py` | `dataset_loader.py`, `augmentation.py`, `cnn_model.py` / `mobilenet_model.py` |

---

## 7. Boundaries — What This System Will NOT Claim or Guarantee

> [!CAUTION]
> These boundaries must be communicated clearly in the user interface and in any project presentation.

| Boundary | Explanation |
|---|---|
| **Will NOT guarantee detection accuracy on arbitrary images** | Each model has task- and dataset-specific evidence only. Performance on images from other sources, cameras, or compression pipelines may differ significantly. |
| **Will NOT localise the tampered region** | The system outputs a binary image-level label. It does not produce bounding boxes, segmentation masks, or region-level forgery indicators. |
| **Will NOT detect all image origins or manipulations** | The ViT and manipulation CNN have different labels and training data. Neither is a general-purpose detector for every generator, edit, or image source. |
| **Will NOT serve as legal evidence** | Output is NOT admissible as forensic evidence in legal proceedings, journalism, or professional verification workflows. |
| **Will NOT protect against adversarial examples** | The system has not been hardened against adversarial attacks. A sophisticated actor can craft images that deliberately fool the model. |
| **Will NOT retain user images after session ends** | Uploaded images and intermediate files are deleted at session close. The system makes no guarantees about data retention or recovery. |
