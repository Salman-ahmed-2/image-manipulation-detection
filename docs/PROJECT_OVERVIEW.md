# Project Overview — VeritasLens

**Course:** AI2002, Artificial Intelligence (5th Semester)
**Project type:** Applied AI / computer vision
**User-facing application:** Streamlit (`streamlit_app.py`)
**Status:** Active academic project

## Problem and intended user

VeritasLens is an educational first-pass image analysis tool for students and people
checking the origin or integrity of an image. It accepts a JPEG or PNG and can run two
separate classification tasks:

1. The fine-tuned Hugging Face ViT predicts **Real photo** or **AI-generated**.
2. The CASIA + IMD2020 CNN predicts **Authentic** or **Manipulated**.

These models answer different questions. Their scores are not directly comparable, and
neither result proves an image's origin or integrity. The interface also shows provenance
metadata and ELA as investigative aids.

## Objectives

- Provide one supported user interface, built with Streamlit.
- Validate image uploads and provide clear upload, analysis, result, and error states.
- Reuse the model-specific preprocessing, labels, thresholds, and inference services.
- Present predictions with task-specific limitations and score explanations.
- Display provenance clues and an ELA visualization with appropriate disclaimers.
- Generate a downloadable analysis summary and clear session-scoped temporary files.
- Evaluate models on held-out data and state the checkpoint and dataset for every result.
- Publish the Streamlit app to Streamlit Community Cloud for the course demonstration;
  record the public URL after a real deployment.

## Architecture at a glance

`streamlit_app.py` renders the app and calls the service layer in `src/services/`.
Image loading and model-specific preprocessing live under `src/preprocessing/`; model
loading and inference live under `src/models/`. Dataset preparation, training, and
evaluation code are separate from the interactive app. The `app.py` and `web/` Flask
prototype is legacy code and is not the supported UI or launch path.

## Main components

| Component | Location | Role |
|---|---|---|
| Streamlit interface | `streamlit_app.py`, `theme.html`, `styles.css` | Upload, progress, results, provenance, ELA, report download |
| Configuration | `config.py` | Model paths, labels, thresholds, file limits, and notices |
| Inference services | `src/services/` | Validation, prediction orchestration, ELA and report generation |
| Models | `src/models/` | Fine-tuned ViT v9 and CASIA + IMD2020 CNN v4 loading and prediction |
| Data and training | `src/data/`, `src/training/`, `scripts/`, `notebooks/` | Dataset processing, training, and evaluation workflows |
| Tests | `tests/` | Unit and integration coverage for core services and the app |

## Run locally

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

See the [README](../README.md) for model checkpoint setup. The large model weights are
not all tracked in Git, so restore the required files or configure the documented model
repository secrets before analyzing images.

## Evaluation and delivery

Evaluation results must identify the exact model checkpoint and held-out test split.
The active v9 and v4 checkpoint metrics are summarized in
[`EVALUATION_REPORT.md`](../EVALUATION_REPORT.md). The archive metrics do not include
test manifests or full run metadata, so dataset composition and source-group separation
cannot be independently verified from those archives.

The course demo requires a working Streamlit app and a Streamlit Community Cloud URL.
The URL is intentionally omitted until deployment is completed and verified.
