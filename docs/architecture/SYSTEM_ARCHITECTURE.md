# System Architecture — VeritasLens Streamlit Application

## Supported application

The sole supported user-facing application is the Streamlit app launched with:

```bash
streamlit run streamlit_app.py
```

`app.py` and `web/` contain a legacy Flask prototype. They are not part of the supported
user interface, launch path, or Streamlit Cloud deployment.

## Runtime architecture

```mermaid
flowchart TD
    User[User] --> UI[Streamlit app: streamlit_app.py]
    UI --> Theme[Embedded interface: theme.html and styles.css]
    UI --> Validate[Upload validation and session storage]
    Validate --> Service[DetectionService]
    Service --> Provenance[C2PA and EXIF/XMP inspection]
    Service --> Preprocess[Model-specific image preprocessing]
    Preprocess --> ViT[Fine-tuned Hugging Face ViT]
    Preprocess --> CNN[CASIA + IMD2020 CNN v4]
    Service --> ELA[ELAService]
    Service --> Report[ReportService]
    ViT --> Result[Task-specific result and limitations]
    CNN --> Result
    Provenance --> Result
    ELA --> Result
    Report --> Result
    Result --> UI
```

The ViT and CNN perform different classification tasks. In combined mode, each produces
its own task-specific result; their scores do not represent a shared scale. Trusted C2PA
claims may short-circuit AI-origin inference only when trust anchors are configured.
EXIF/XMP markers are unverified clues. ELA is a visual investigative aid and does not
prove manipulation.

## Module responsibilities

| Layer | Location | Responsibility |
|---|---|---|
| User interface | `streamlit_app.py`, `theme.html`, `styles.css` | Upload, progress feedback, result display, model choice, session controls |
| Orchestration | `src/services/detection_service.py` | Validate image, inspect provenance, run selected model, assemble result |
| Preprocessing | `src/preprocessing/` | Decode, resize, normalize, and generate ELA |
| Inference | `src/models/` | Load selected checkpoints and map model outputs to task labels |
| Reporting | `src/services/report_service.py` | Build a downloadable PDF summary |
| Dataset and training | `src/data/`, `src/training/`, `scripts/`, `notebooks/` | Prepare datasets, train models, and produce evaluation results |
| Configuration | `config.py` | Checkpoint paths, labels, limits, thresholds, and disclaimers |

## Analysis flow

1. Streamlit accepts one JPEG or PNG upload.
2. The app validates file type, size, image signature, and decodability.
3. A session-scoped temporary copy is created.
4. Provenance metadata is inspected. The selected classifier uses its own preprocessing,
   checkpoint, labels, and threshold.
5. Optional ELA and PDF artifacts are generated.
6. The UI displays the task, result, score meaning, limitations, and analysis state.
7. The user can clear the session and its temporary artifacts.

## Model and deployment requirements

The active configured checkpoints are ViT v9 and CASIA + IMD2020 CNN v4. Local runs
load them from the fine-tuned archives under `artifacts/datasets/`; the archives must be
available before inference. Evaluation metrics and their evidence limits are documented
in the active [evaluation report](../../EVALUATION_REPORT.md). A missing or invalid checkpoint
must be reported as unavailable rather than replaced with fabricated predictions.

For Streamlit Community Cloud, configure the Streamlit app's main file as
`streamlit_app.py` and provide the fine-tuned model repository settings as Streamlit
secrets. The deployment URL belongs in the README only after an actual deployment has
been completed and checked.
