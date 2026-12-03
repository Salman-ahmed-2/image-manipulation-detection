"""Streamlit web application for AI-origin and image manipulation detection."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, Optional
from uuid import uuid4

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from config import Config
from src.models.model_loader import ModelLoader
from src.services.detection_service import DetectionService
from src.services.ela_service import ELAService
from src.services.report_service import ReportService
from src.utils.exceptions import (
    CorruptImageError,
    ModelInferenceError,
    ModelNotLoadedError,
    PayloadTooLargeError,
    ReportGenerationError,
    ValidationError,
)
from src.utils.file_validator import cleanup_session_directory
from src.utils.logger import get_logger

logger = get_logger(__name__)


class StreamlitUploadAdapter:
    """Adapt Streamlit's UploadedFile to the FileStorage-like interface."""

    def __init__(self, uploaded_file: Any) -> None:
        """Wrap an uploaded file object with seekable stream and save support.

        Args:
            uploaded_file: File object returned by ``st.file_uploader``.
        """
        raw_bytes = uploaded_file.getvalue()
        self.filename: str = str(getattr(uploaded_file, "name", "") or "")
        self.stream: io.BytesIO = io.BytesIO(raw_bytes)
        self.content_length: int = len(raw_bytes)

    def save(self, destination: str | Path) -> None:
        """Write the buffered upload bytes to disk.

        Args:
            destination: Target filesystem path for the saved upload.
        """
        self.stream.seek(0)
        Path(destination).write_bytes(self.stream.read())


@st.cache_resource(show_spinner="Loading classification models...")
def initialize_app_resources() -> bool:
    """Initialize runtime directories and load configured models once.

    Returns:
        True once directories and model weights have been initialized.
    """
    try:
        secrets = st.secrets
    except StreamlitSecretNotFoundError:
        secrets = {}

    for secret_name, config_name in (
        ("HUGGINGFACE_FINETUNED_MODEL_ID", "HUGGINGFACE_FINETUNED_MODEL_ID"),
        ("HUGGINGFACE_FINETUNED_MODEL_REVISION", "HUGGINGFACE_FINETUNED_MODEL_REVISION"),
        ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"),
    ):
        secret_value = secrets.get(secret_name)
        if secret_value:
            setattr(Config, config_name, str(secret_value))

    Config.init_app()
    ModelLoader.load_all_models()
    logger.info("Streamlit application resources initialized.")
    return True


def run_analysis(
    uploaded_file: Any,
    model_choice: str,
    session_id: str,
    include_ela: bool = True,
) -> Dict[str, Any]:
    """Execute validation, metadata inspection, ML inference, and optional ELA.

    Args:
        uploaded_file: File object returned by ``st.file_uploader``.
        model_choice: Selected model identifier from ``Config.APP_SUPPORTED_MODELS``.
        session_id: Session-scoped identifier for temporary artifacts.
        include_ela: Whether to generate an Error Level Analysis visualization.

    Returns:
        Dictionary containing ``DetectionService`` results, optional ``ela_image_path``,
        and compiled ``pdf_bytes`` when report generation succeeds.

    Raises:
        ValidationError: If no file is provided or validation fails.
        PayloadTooLargeError: If the uploaded image exceeds ``Config.MAX_CONTENT_LENGTH``.
        CorruptImageError: If the image file cannot be decoded.
        ModelNotLoadedError: If the selected model is unavailable.
        ModelInferenceError: If model inference fails.
    """
    if uploaded_file is None:
        raise ValidationError("Please upload a JPEG or PNG image before analyzing.")

    adapted_file = StreamlitUploadAdapter(uploaded_file)
    result = DetectionService(model_name=model_choice).analyze_image(
        adapted_file,
        session_id=session_id,
        model_choice=model_choice,
    )

    ela_path: Optional[Path] = None
    if include_ela:
        try:
            ela_path = ELAService().generate_and_save(
                Path(result["original_image_path"]),
                session_id=session_id,
                quality=Config.ELA_QUALITY,
            )
            result["ela_image_path"] = str(ela_path)
            result["ela_disclaimer"] = Config.ELA_DISCLAIMER
        except (OSError, TypeError, ValueError, ValidationError) as error:
            logger.warning("ELA generation skipped for session %s: %s", session_id, error)
            result["ela_image_path"] = None

    try:
        result["pdf_bytes"] = ReportService.generate_pdf_report(
            results_data=result,
            original_image_path=Path(result["original_image_path"]),
            ela_image_path=ela_path,
        )
    except ReportGenerationError as error:
        logger.warning("PDF report generation skipped for session %s: %s", session_id, error)
        result["pdf_bytes"] = None

    return result


def _render_sidebar() -> tuple[str, bool]:
    """Render model selection, task details, and session controls in the sidebar.

    Returns:
        Tuple of ``(selected_model, include_ela)``.
    """
    st.sidebar.header("Analysis Configuration")

    model_options = list(Config.APP_SUPPORTED_MODELS)
    default_index = (
        model_options.index(Config.ACTIVE_MODEL)
        if Config.ACTIVE_MODEL in model_options
        else 0
    )
    selected_model = st.sidebar.selectbox(
        "Classification Model",
        options=model_options,
        index=default_index,
        format_func=lambda key: Config.MODEL_DISPLAY_NAMES.get(key, key),
    )

    st.sidebar.markdown(
        f"**Task:** {Config.MODEL_TASK_NAMES.get(selected_model, 'Image classification')}"
    )
    st.sidebar.markdown(
        f"**Preprocessing:** {Config.MODEL_PREPROCESSING.get(selected_model, 'Standard')}"
    )
    threshold = Config.MODEL_THRESHOLDS.get(selected_model, Config.CLASSIFICATION_THRESHOLD)
    st.sidebar.markdown(f"**Decision Threshold:** `{threshold:.4f}`")

    include_ela = st.sidebar.checkbox(
        "Generate Error Level Analysis (ELA)",
        value=True,
        help="Computes JPEG recompression residue as an investigative visual aid.",
    )

    st.sidebar.divider()
    st.sidebar.caption(
        f"Max upload size: {Config.MAX_CONTENT_LENGTH // (1024 * 1024)} MB · "
        f"Formats: {', '.join(sorted(Config.ALLOWED_EXTENSIONS)).upper()}"
    )

    if st.sidebar.button("Clear Session & Temp Files", use_container_width=True):
        existing_session = st.session_state.get("session_id")
        if existing_session:
            cleanup_session_directory(existing_session)
        st.session_state["session_id"] = str(uuid4())
        st.session_state.pop("analysis_result", None)
        st.rerun()

    return selected_model, include_ela


def _render_results(result: Dict[str, Any]) -> None:
    """Display classification verdict, metrics, provenance, ELA, and PDF download.

    Args:
        result: Result dictionary returned by ``run_analysis``.
    """
    verdict_label = str(result["verdict_label"])
    verdict_code = int(result["verdict_code"])
    task_name = str(result.get("task_name", "Classification"))

    st.subheader("Classification Result")
    if verdict_code == 0:
        st.success(f"**Verdict:** {verdict_label} ({task_name})")
    else:
        st.error(f"**Verdict:** {verdict_label} ({task_name})")

    col1, col2, col3, col4 = st.columns(4)
    raw_prob = result.get("raw_probability")
    confidence = result.get("confidence")
    threshold = result.get("classification_threshold")
    latency_ms = result.get("latency_ms")

    col1.metric(
        "Model Score",
        f"{raw_prob:.4f}" if raw_prob is not None else "N/A (Provenance)",
    )
    col2.metric(
        "Confidence",
        f"{confidence:.1f}%" if confidence is not None else "Verified / Metadata",
    )
    col3.metric(
        "Threshold",
        f"{float(threshold):.4f}" if threshold is not None else "N/A",
    )
    col4.metric(
        "Latency",
        f"{float(latency_ms):.1f} ms" if latency_ms is not None else "N/A",
    )

    st.caption(
        f"Model: **{result.get('model_display_name')}** · "
        f"Source: `{result.get('classification_source')}` · "
        f"Dimensions: `{result.get('image_dimensions')}` ({result.get('input_colorspace')})"
    )

    individual = result.get("individual_predictions")
    if individual:
        st.markdown("#### Individual Model Breakdown")
        b_col1, b_col2 = st.columns(2)
        for col, key in ((b_col1, "vit"), (b_col2, "cnn")):
            item = individual.get(key, {})
            prob = item.get("raw_probability")
            score_text = f"{prob:.4f}" if prob is not None else f"N/A ({item.get('source')})"
            col.info(
                f"**{item.get('display_name', key.upper())}**\n\n"
                f"Verdict: **{item.get('verdict_label', 'Unknown')}** · Score: `{score_text}`"
            )

    ela_path = result.get("ela_image_path")
    original_path = result.get("original_image_path")
    if ela_path and Path(ela_path).exists():
        img_col1, img_col2 = st.columns(2)
        with img_col1:
            st.image(original_path, caption="Uploaded Image", use_container_width=True)
        with img_col2:
            st.image(
                ela_path,
                caption=f"Error Level Analysis (Quality={Config.ELA_QUALITY})",
                use_container_width=True,
            )
        st.info(result.get("ela_disclaimer", Config.ELA_DISCLAIMER))
    elif original_path and Path(original_path).exists():
        st.image(original_path, caption="Uploaded Image", use_container_width=False)

    metadata_assessment = result.get("metadata_assessment", {})
    clues = metadata_assessment.get("metadata_clues", [])
    with st.expander("Stage 1: Metadata & C2PA Provenance Details"):
        st.write(
            f"**C2PA Validation State:** "
            f"`{metadata_assessment.get('c2pa_validation_state', 'unknown')}`"
        )
        st.write(
            f"**Trusted AI Claim:** `{metadata_assessment.get('has_trusted_ai_claim', False)}`"
        )
        if clues:
            st.write("**Metadata Clues:**")
            for clue in clues:
                st.markdown(f"- {clue}")
        else:
            st.write("No AI-generator metadata clues detected.")

    st.warning(result.get("disclaimer", ""))

    pdf_bytes = result.get("pdf_bytes")
    if pdf_bytes:
        st.download_button(
            label="Download PDF Summary Report",
            data=pdf_bytes,
            file_name=f"forensic_report_{result['session_id'][:8]}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )


def main() -> None:
    """Render the main Streamlit application."""
    st.set_page_config(
        page_title="Image Analysis · AI Origin & Manipulation Detection",
        page_icon="🔎",
        layout="wide",
    )

    initialize_app_resources()

    if "session_id" not in st.session_state:
        st.session_state["session_id"] = str(uuid4())

    st.title("Image Analysis: AI Origin & Manipulation Detection")
    st.markdown(
        "Upload a **JPEG** or **PNG** image to inspect **AI-generated vs. real** "
        "(Fine-tuned Hugging Face ViT) or **Authentic vs. manipulated** (CASIA Custom CNN), "
        "alongside C2PA/EXIF metadata checks and Error Level Analysis."
    )

    selected_model, include_ela = _render_sidebar()

    uploaded_file = st.file_uploader(
        "Upload an image (JPG, JPEG, PNG — max 16 MB)",
        type=sorted(Config.ALLOWED_EXTENSIONS),
        accept_multiple_files=False,
    )

    if st.button("Analyze Image", type="primary", use_container_width=True):
        session_id = st.session_state["session_id"]
        try:
            with st.spinner("Running validation, provenance check, and model inference..."):
                result = run_analysis(
                    uploaded_file=uploaded_file,
                    model_choice=selected_model,
                    session_id=session_id,
                    include_ela=include_ela,
                )
            st.session_state["analysis_result"] = result
        except PayloadTooLargeError as error:
            st.error(f"File too large: {error}")
        except (ValidationError, CorruptImageError) as error:
            st.error(f"Invalid image upload: {error}")
        except ModelNotLoadedError as error:
            st.error(f"Model unavailable: {error}")
        except (ModelInferenceError, OSError) as error:
            st.error(f"Analysis failed: {error}")

    if "analysis_result" in st.session_state:
        _render_results(st.session_state["analysis_result"])


if __name__ == "__main__":
    main()
