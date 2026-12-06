"""Unit tests for the Streamlit application adapter and analysis workflow."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from config import Config
from src.models.model_loader import ModelLoader
from src.utils.exceptions import ModelNotLoadedError, ValidationError


class _FakeStreamlitUpload:
    """Minimal stand-in for Streamlit's UploadedFile object."""

    def __init__(self, name: str, payload: bytes) -> None:
        """Store filename and raw file bytes.

        Args:
            name: Original filename reported by the uploader.
            payload: Raw file bytes.
        """
        self.name = name
        self._payload = payload

    def getvalue(self) -> bytes:
        """Return the buffered upload bytes.

        Returns:
            Raw upload payload bytes.
        """
        return self._payload


def _make_jpeg_bytes(size: tuple[int, int] = (64, 64)) -> bytes:
    """Create a synthetic in-memory JPEG image for testing.

    Args:
        size: Width and height in pixels.

    Returns:
        Encoded JPEG bytes.
    """
    buffer = io.BytesIO()
    Image.new("RGB", size, color=(120, 150, 200)).save(buffer, format="JPEG")
    return buffer.getvalue()


def test_streamlit_upload_adapter_saves_bytes(tmp_path: Path) -> None:
    """StreamlitUploadAdapter exposes filename, stream, length, and save()."""
    from streamlit_app import StreamlitUploadAdapter

    payload = _make_jpeg_bytes()
    adapted = StreamlitUploadAdapter(_FakeStreamlitUpload("sample.jpg", payload))

    assert adapted.filename == "sample.jpg"
    assert adapted.content_length == len(payload)
    assert adapted.stream.read() == payload

    dest = tmp_path / "saved.jpg"
    adapted.save(dest)
    assert dest.read_bytes() == payload


def test_run_analysis_rejects_missing_file() -> None:
    """run_analysis raises ValidationError when no file is uploaded."""
    from streamlit_app import run_analysis

    with pytest.raises(ValidationError, match="upload"):
        run_analysis(
            uploaded_file=None,
            model_choice=Config.MANIPULATION_MODEL_NAME,
            session_id="test-session-missing",
        )


def test_model_load_error_shows_generic_message_in_streamlit_ui(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep local model paths and loader details out of the user-facing error."""
    import streamlit_app

    session_state: dict[str, Any] = {"session_id": "test-model-unavailable"}
    monkeypatch.setattr(streamlit_app.st, "session_state", session_state)

    def fail_model_load(model_choice: str) -> bool:
        del model_choice
        raise ModelNotLoadedError(
            "Failed to load model from '/private/model/path': No weights found."
        )

    monkeypatch.setattr(streamlit_app, "initialize_app_resources", fail_model_load)

    streamlit_app._run_analyze(
        uploaded_file=object(),
        selected_model=Config.HUGGINGFACE_MODEL_NAME,
        include_ela=False,
    )

    assert session_state["analysis_error"] == (
        "The selected model is temporarily unavailable. Please try again later."
    )
    assert "/private/model/path" not in session_state["analysis_error"]
    assert session_state["analysis_running"] is False


def test_run_analysis_rejects_invalid_extension(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """run_analysis rejects non-image uploads via file_validator."""
    from streamlit_app import run_analysis

    monkeypatch.setattr(Config, "UPLOAD_FOLDER", tmp_path / "uploads")
    fake_file = _FakeStreamlitUpload("notes.txt", b"not an image")

    with pytest.raises(ValidationError):
        run_analysis(
            uploaded_file=fake_file,
            model_choice=Config.MANIPULATION_MODEL_NAME,
            session_id="test-session-invalid",
        )


def test_run_analysis_happy_path_with_ela_and_pdf(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """run_analysis returns prediction, ELA path with disclaimer, and PDF bytes."""
    from streamlit_app import run_analysis

    monkeypatch.setattr(Config, "UPLOAD_FOLDER", tmp_path / "uploads")

    class _StubCasiaModel:
        """Deterministic Keras-like model stub."""

        def predict(self, tensor: Any, verbose: int = 0) -> np.ndarray:
            """Return a fixed manipulation probability."""
            del verbose
            batch_size = tensor.shape[0]
            return np.full((batch_size, 1), 0.85, dtype=np.float32)

    monkeypatch.setitem(
        ModelLoader._registry,
        Config.MANIPULATION_MODEL_NAME,
        _StubCasiaModel(),
    )
    monkeypatch.delitem(ModelLoader._load_errors, Config.MANIPULATION_MODEL_NAME, raising=False)

    fake_file = _FakeStreamlitUpload("photo.jpg", _make_jpeg_bytes())
    result = run_analysis(
        uploaded_file=fake_file,
        model_choice=Config.MANIPULATION_MODEL_NAME,
        session_id="test-session-happy",
        include_ela=True,
    )

    assert result["verdict_label"] == Config.MANIPULATION_CLASS_LABELS[1]
    assert result["verdict_code"] == 1
    assert result["raw_probability"] == pytest.approx(0.85)
    assert result["ela_disclaimer"] == Config.ELA_DISCLAIMER
    assert result["ela_image_path"] is not None
    assert Path(result["ela_image_path"]).exists()
    assert isinstance(result["pdf_bytes"], bytes)
    assert result["pdf_bytes"].startswith(b"%PDF")


@pytest.mark.parametrize(
    "vit_prob,cnn_prob,expected_code,expected_label",
    [
        (0.10, 0.20, 0, "Real"),
        (0.80, 0.20, 1, "Fake"),
        (0.10, 0.85, 1, "Fake"),
    ],
)
def test_run_analysis_both_models_predicts_real_or_fake(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    vit_prob: float,
    cnn_prob: float,
    expected_code: int,
    expected_label: str,
) -> None:
    """both_models runs ViT and CNN and outputs Real (0) or Fake (1)."""
    from streamlit_app import run_analysis

    monkeypatch.setattr(Config, "UPLOAD_FOLDER", tmp_path / "uploads")

    class _StubViT:
        """Deterministic ViT stub."""

        def predict_image(self, image: Any) -> float:
            """Return fixed AI probability."""
            del image
            return vit_prob

    class _StubCNN:
        """Deterministic CNN stub."""

        def predict(self, tensor: Any, verbose: int = 0) -> np.ndarray:
            """Return fixed manipulation probability."""
            del verbose
            return np.full((tensor.shape[0], 1), cnn_prob, dtype=np.float32)

    monkeypatch.setitem(ModelLoader._registry, Config.HUGGINGFACE_MODEL_NAME, _StubViT())
    monkeypatch.setitem(ModelLoader._registry, Config.MANIPULATION_MODEL_NAME, _StubCNN())
    monkeypatch.delitem(ModelLoader._load_errors, Config.HUGGINGFACE_MODEL_NAME, raising=False)
    monkeypatch.delitem(ModelLoader._load_errors, Config.MANIPULATION_MODEL_NAME, raising=False)

    fake_file = _FakeStreamlitUpload("combined.jpg", _make_jpeg_bytes())
    result = run_analysis(
        uploaded_file=fake_file,
        model_choice=Config.BOTH_MODELS_NAME,
        session_id=f"test-both-{expected_label.lower()}",
        include_ela=False,
    )

    assert result["verdict_code"] == expected_code
    assert result["verdict_label"] == expected_label
    assert result["model_used"] == Config.BOTH_MODELS_NAME
    assert "vit" in result["individual_predictions"]
    assert "cnn" in result["individual_predictions"]
    assert isinstance(result["pdf_bytes"], bytes)
    assert result["pdf_bytes"].startswith(b"%PDF")
