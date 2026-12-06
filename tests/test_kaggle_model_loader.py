"""Tests for loading app checkpoints from the configured Kaggle dataset."""

from __future__ import annotations

from collections.abc import Iterator
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from config import Config
from src.models.model_loader import ModelLoader


@pytest.fixture(autouse=True)
def reset_model_loader(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Clear model state and the cached Kaggle directory for each test."""
    ModelLoader.clear_cache()
    monkeypatch.setattr(ModelLoader, "_kaggle_dataset_dir", None)
    yield
    ModelLoader.clear_cache()


def test_kaggle_dataset_resolver_returns_none_when_not_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Skip remote model downloads when no Kaggle dataset is configured."""
    monkeypatch.setattr(Config, "KAGGLE_MODELS_DATASET", None)

    assert ModelLoader._resolve_kaggle_dataset_dir() is None


def test_kaggle_dataset_resolver_downloads_and_caches(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Download the configured dataset once and pass Kaggle credentials to the SDK."""
    downloads: list[str] = []
    fake_kagglehub = ModuleType("kagglehub")

    def dataset_download(dataset_ref: str) -> str:
        downloads.append(dataset_ref)
        return str(tmp_path)

    fake_kagglehub.dataset_download = dataset_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kagglehub", fake_kagglehub)
    monkeypatch.setattr(Config, "KAGGLE_MODELS_DATASET", "student/veritaslens-models")
    monkeypatch.setattr(Config, "KAGGLE_USERNAME", "student")
    monkeypatch.setattr(Config, "KAGGLE_KEY", "test-api-key")
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)

    first_path = ModelLoader._resolve_kaggle_dataset_dir()
    second_path = ModelLoader._resolve_kaggle_dataset_dir()

    assert first_path == tmp_path
    assert second_path == tmp_path
    assert downloads == ["student/veritaslens-models"]
    assert os.environ["KAGGLE_USERNAME"] == "student"
    assert os.environ["KAGGLE_KEY"] == "test-api-key"


def test_manipulation_loader_finds_cnn_inside_kaggle_dataset(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Load the CNN checkpoint from a nested Kaggle dataset directory."""
    dataset_dir = tmp_path / "dataset"
    checkpoint = dataset_dir / "casia_cnn_v4" / "casia_manipulation_cnn_v4.keras"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"synthetic checkpoint placeholder")
    loaded_paths: list[str] = []

    class StubModel:
        """Keras-like model used to verify checkpoint loading and warmup."""

        def __call__(self, tensor: np.ndarray, training: bool = False) -> np.ndarray:
            del training
            return np.zeros((tensor.shape[0], 1), dtype=np.float32)

    def load_model(path: str, compile: bool = True) -> StubModel:
        del compile
        loaded_paths.append(path)
        return StubModel()

    tensorflow = ModuleType("tensorflow")
    tensorflow.keras = SimpleNamespace(models=SimpleNamespace(load_model=load_model))  # type: ignore[attr-defined]
    tensorflow.float32 = np.float32  # type: ignore[attr-defined]
    tensorflow.zeros = lambda shape, dtype=None: np.zeros(shape, dtype=dtype)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tensorflow", tensorflow)
    monkeypatch.setattr(
        Config,
        "MODEL_PATH_MANIPULATION_CNN",
        tmp_path / "local-model-is-not-present.keras",
    )
    monkeypatch.setattr(
        Config,
        "MANIPULATION_MODEL_ARCHIVE",
        tmp_path / "local-archive-is-not-present.zip",
    )
    monkeypatch.setattr(Config, "KAGGLE_CNN_FILENAME", checkpoint.name)
    monkeypatch.setattr(
        ModelLoader,
        "_resolve_kaggle_dataset_dir",
        classmethod(lambda cls: dataset_dir),
    )

    ModelLoader._load_manipulation_model()

    assert loaded_paths == [str(checkpoint)]
    assert ModelLoader.get_model(Config.MANIPULATION_MODEL_NAME) is not None
    assert ModelLoader.get_load_error(Config.MANIPULATION_MODEL_NAME) is None


def test_vit_loader_finds_weights_in_kaggle_subdirectory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Load the ViT and processor from the configured Kaggle dataset subdirectory."""
    model_dir = tmp_path / "huggingface_vit"
    model_dir.mkdir()
    for filename in ("config.json", "preprocessor_config.json", "model.safetensors"):
        (model_dir / filename).write_text("{}", encoding="utf-8")

    calls: list[tuple[str, str, dict[str, Any]]] = []

    class FakeProcessor:
        @staticmethod
        def from_pretrained(source: str, **kwargs: Any) -> object:
            calls.append(("processor", source, kwargs))
            return object()

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(source: str, **kwargs: Any) -> object:
            calls.append(("model", source, kwargs))
            return object()

    class FakeClassifier:
        def __init__(self, model: object, processor: object) -> None:
            self.model = model
            self.processor = processor

        def predict_image(self, image: Image.Image) -> float:
            return 0.5

    torch = ModuleType("torch")
    torch.inference_mode = lambda: None  # type: ignore[attr-defined]
    transformers = ModuleType("transformers")
    transformers.AutoImageProcessor = FakeProcessor  # type: ignore[attr-defined]
    transformers.AutoModelForImageClassification = FakeAutoModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    from src.models import model_loader

    monkeypatch.setattr(model_loader, "HuggingFaceImageClassifier", FakeClassifier)
    monkeypatch.setattr(Config, "HUGGINGFACE_FINETUNED_MODEL_ID", None)
    monkeypatch.setattr(Config, "HUGGINGFACE_FINETUNED_MODEL_DIR", tmp_path / "missing-local")
    monkeypatch.setattr(
        Config,
        "HUGGINGFACE_FINETUNED_MODEL_ARCHIVE",
        tmp_path / "local-archive-is-not-present.zip",
    )
    monkeypatch.setattr(Config, "KAGGLE_VIT_SUBDIR", "huggingface_vit")
    monkeypatch.setattr(
        ModelLoader,
        "_resolve_kaggle_dataset_dir",
        classmethod(lambda cls: tmp_path),
    )

    ModelLoader._load_huggingface_model()

    assert [kind for kind, _, _ in calls] == ["processor", "model"]
    assert all(source == str(model_dir) for _, source, _ in calls)
    assert calls[0][2] == {"local_files_only": True}
    assert calls[1][2] == {"use_safetensors": True, "local_files_only": True}
    assert ModelLoader.get_model(Config.HUGGINGFACE_MODEL_NAME) is not None
    assert ModelLoader.get_load_error(Config.HUGGINGFACE_MODEL_NAME) is None
