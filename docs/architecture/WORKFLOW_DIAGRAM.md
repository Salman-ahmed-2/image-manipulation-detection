# Streamlit Application Workflow

## User image analysis

```mermaid
flowchart TD
    Start[Open Streamlit app] --> Upload[Upload JPEG or PNG]
    Upload --> Validate{File valid?}
    Validate -->|No| Error[Show validation error]
    Validate -->|Yes| Save[Save to session-scoped temporary folder]
    Save --> Provenance[Inspect C2PA and EXIF/XMP clues]
    Provenance --> Select{Selected analysis}
    Select -->|ViT| ViT[Run fine-tuned ViT v9: real vs AI-generated]
    Select -->|CNN| CNN[Run CASIA + IMD2020 CNN v4: authentic vs manipulated]
    Select -->|Both| Both[Run both separate task classifiers]
    ViT --> ELA[Generate optional ELA visualization]
    CNN --> ELA
    Both --> ELA
    ELA --> Result[Show task-specific result and limitations]
    Result --> PDF[Optional PDF summary download]
    Result --> Clear[Clear session and temporary files]
```

## Local launch

```bash
streamlit run streamlit_app.py
```

The Streamlit app is the only supported user-facing entry point. The Flask files are a
legacy prototype and are excluded from this workflow.
