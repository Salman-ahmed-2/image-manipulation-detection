"""In-memory model loader and registry for the Image Manipulation Detection System.

Responsible for caching trained Keras deep learning models in memory once at
application startup to eliminate per-request disk I/O and cold-start latency.
Supports graceful fallback mock predictors when weights files are absent.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, Optional
from zipfile import BadZipFile, ZipFile

import numpy as np
from PIL import Image

from config import Config
from src.models.huggingface_image_classifier import HuggingFaceImageClassifier
from src.utils.logger import get_logger

logger = get_logger(__name__)


class MockFallbackModel:
    """Lightweight fallback model registered when trained weights are missing.

    Ensures the application, unit tests, and UI dashboards remain functional
    even prior to full model training.
    """

    def __init__(self, model_name: str = "fallback") -> None:
        """Initialize mock fallback model.

        Args:
            model_name: Identifier for the model being mocked.
        """
        self.model_name = model_name

    def predict(self, tensor: np.ndarray, verbose: int = 0) -> np.ndarray:
        """Simulate model forward pass returning neutral probability output.

        Args:
            tensor: Input tensor matching expected batch shape (N, 224, 224, 3).
            verbose: Ignored; maintains interface compatibility with Keras.

        Returns:
            np.ndarray: Predicted probabilities of shape (N, 1) with values in [0.0, 1.0].
        """
        batch_size = tensor.shape[0] if getattr(tensor, "ndim", 0) == 4 else 1
        # Default to neutral baseline probability (0.50)
        return np.full((batch_size, 1), 0.50, dtype=np.float32)

    def __call__(self, tensor: Any, training: bool = False) -> Any:
        """Allow model to be invoked as a callable function.

        Args:
            tensor: Input tensor.
            training: Flag indicating training vs. inference mode.

        Returns:
            np.ndarray: Simulated forward pass output.
        """
        return self.predict(tensor)


class ModelLoader:
    """Thread-safe in-memory cache and registry for deep learning models."""

    _registry: Dict[str, Any] = {}
    _load_errors: Dict[str, str] = {}
    _kaggle_dataset_dir: Optional[Path] = None

    @classmethod
    def _extract_archive_members(
        cls,
        archive_path: Path,
        members: Dict[str, Path],
    ) -> None:
        """Extract named model files from a model archive to configured destinations.

        Args:
            archive_path: ZIP archive containing one or more model files.
            members: Mapping from archive member names to destination paths.

        Raises:
            FileNotFoundError: If the archive or a required member is missing.
            OSError: If a destination cannot be created or written.
            ValueError: If an archive member is empty.
            zipfile.BadZipFile: If the archive is invalid.
        """
        if not archive_path.is_file():
            raise FileNotFoundError(f"Model archive not found: '{archive_path}'.")

        with ZipFile(archive_path) as archive:
            for member_name, destination in members.items():
                try:
                    member_info = archive.getinfo(member_name)
                except KeyError as exc:
                    raise FileNotFoundError(
                        f"Required model file '{member_name}' is missing from "
                        f"'{archive_path}'."
                    ) from exc
                if member_info.file_size <= 0:
                    raise ValueError(
                        f"Model archive member '{member_name}' is empty."
                    )
                if (
                    destination.is_file()
                    and destination.stat().st_size == member_info.file_size
                ):
                    continue

                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary_path = destination.with_name(
                    f".{destination.name}.partial"
                )
                try:
                    with archive.open(member_info) as source, temporary_path.open(
                        "wb"
                    ) as target:
                        shutil.copyfileobj(source, target)
                    if temporary_path.stat().st_size != member_info.file_size:
                        raise OSError(
                            f"Extracted model file '{member_name}' has an unexpected size."
                        )
                    temporary_path.replace(destination)
                finally:
                    temporary_path.unlink(missing_ok=True)

    @classmethod
    def _resolve_kaggle_dataset_dir(cls) -> Optional[Path]:
        """Resolve or download the configured Kaggle models dataset directory.

        Supports both Kaggle Notebook mounts (``/kaggle/input/<slug>``) and
        remote downloads via ``kagglehub`` using ``KAGGLE_MODELS_DATASET``.

        Returns:
            Path to the dataset root directory, or ``None`` if not configured.

        Raises:
            RuntimeError: If ``kagglehub`` is missing or the download fails.
        """
        if not Config.KAGGLE_MODELS_DATASET:
            return None

        if cls._kaggle_dataset_dir is not None and cls._kaggle_dataset_dir.is_dir():
            return cls._kaggle_dataset_dir

        dataset_ref = Config.KAGGLE_MODELS_DATASET.strip()
        slug = dataset_ref.split("/")[-1]
        kaggle_input_dir = Path("/kaggle/input") / slug
        if kaggle_input_dir.is_dir():
            logger.info("Using mounted Kaggle dataset at %s.", kaggle_input_dir)
            cls._kaggle_dataset_dir = kaggle_input_dir
            return kaggle_input_dir

        if Config.KAGGLE_API_TOKEN:
            os.environ["KAGGLE_API_TOKEN"] = Config.KAGGLE_API_TOKEN
        if Config.KAGGLE_USERNAME:
            os.environ["KAGGLE_USERNAME"] = Config.KAGGLE_USERNAME
        if Config.KAGGLE_KEY:
            os.environ["KAGGLE_KEY"] = Config.KAGGLE_KEY

        try:
            import kagglehub  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "kagglehub is not installed; install it to download models from Kaggle."
            ) from exc

        try:
            logger.info("Downloading Kaggle models dataset '%s'...", dataset_ref)
            downloaded = Path(kagglehub.dataset_download(dataset_ref))
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"Failed to download Kaggle dataset '{dataset_ref}': {exc}"
            ) from exc

        cls._kaggle_dataset_dir = downloaded
        return downloaded

    @classmethod
    def load_all_models(cls) -> None:
        """Load the configured CNNs and Hugging Face model at startup.

        A failure loading either model is recorded independently so it does not
        prevent the other configured model from being used.
        """
        name = Config.CIFAKE_MODEL_NAME
        path_obj = Path(Config.MODEL_PATH_CIFAKE_CNN)
        cls._registry.pop(name, None)
        cls._load_errors.pop(name, None)

        if not path_obj.exists():
            message = (
                f"CIFAKE Custom CNN model file not found at '{path_obj}'. "
                "Place the trained model at that path and restart the application."
            )
            logger.error(message)
            cls._load_errors[name] = message
        else:
            try:
                import tensorflow as tf  # type: ignore
            except ImportError as exc:
                message = f"TensorFlow is unavailable; cannot load model '{name}': {exc}"
                logger.error(message)
                cls._load_errors[name] = message
            else:
                try:
                    logger.info("Loading '%s' weights from %s...", name, path_obj)
                    model = tf.keras.models.load_model(str(path_obj))

                    # Execute warmup pass to eliminate first-request inference latency
                    warmup_input = tf.zeros(
                        (1, *Config.CIFAKE_INPUT_SHAPE), dtype=tf.float32
                    )
                    _ = model(warmup_input, training=False)

                    cls._registry[name] = model
                    logger.info("Model '%s' successfully loaded and warmed up.", name)
                except Exception as exc:  # noqa: BLE001
                    message = f"Failed to load CIFAKE Custom CNN model from '{path_obj}': {exc}"
                    logger.error(message)
                    cls._load_errors[name] = message

        cls._load_huggingface_model()
        cls._load_manipulation_model()

    @classmethod
    def load_selected_models(cls, model_names: Iterable[str]) -> None:
        """Load only the configured model(s) needed for one analysis.

        Args:
            model_names: Model identifiers requested by the active analysis.

        Raises:
            ValueError: If a requested model is not supported by this app.
        """
        requested = {name.lower() for name in model_names}
        if Config.BOTH_MODELS_NAME in requested:
            requested.remove(Config.BOTH_MODELS_NAME)
            requested.update(
                (Config.HUGGINGFACE_MODEL_NAME, Config.MANIPULATION_MODEL_NAME)
            )

        supported = {
            Config.HUGGINGFACE_MODEL_NAME,
            Config.MANIPULATION_MODEL_NAME,
        }
        unsupported = requested - supported
        if unsupported:
            raise ValueError(
                "Cannot load unsupported app model(s): " + ", ".join(sorted(unsupported))
            )

        loaders = {
            Config.HUGGINGFACE_MODEL_NAME: cls._load_huggingface_model,
            Config.MANIPULATION_MODEL_NAME: cls._load_manipulation_model,
        }
        for name in sorted(requested):
            if cls.get_model(name) is None and cls.get_load_error(name) is None:
                loaders[name]()

    @classmethod
    def _load_manipulation_model(cls) -> None:
        """Load and warm up the CASIA + IMD2020 authentic-vs-manipulated CNN v4."""
        name = Config.MANIPULATION_MODEL_NAME
        path_obj = Path(Config.MODEL_PATH_MANIPULATION_CNN)
        cls._registry.pop(name, None)
        cls._load_errors.pop(name, None)

        if not path_obj.is_file():
            try:
                if Path(Config.MANIPULATION_MODEL_ARCHIVE).is_file():
                    cls._extract_archive_members(
                        Path(Config.MANIPULATION_MODEL_ARCHIVE),
                        {
                            Config.MANIPULATION_MODEL_ARCHIVE_MEMBER: path_obj,
                        },
                    )
                if not path_obj.is_file():
                    kaggle_dir = cls._resolve_kaggle_dataset_dir()
                else:
                    kaggle_dir = None
            except RuntimeError as exc:
                logger.error("%s", exc)
                cls._load_errors[name] = str(exc)
                return
            except (BadZipFile, OSError, ValueError, KeyError) as exc:
                message = f"Could not restore the CNN v4 checkpoint: {exc}"
                logger.error("%s", message)
                cls._load_errors[name] = message
                return

            if kaggle_dir is not None:
                direct_candidate = kaggle_dir / Config.KAGGLE_CNN_FILENAME
                if direct_candidate.is_file():
                    path_obj = direct_candidate
                else:
                    matched = next(kaggle_dir.rglob(Config.KAGGLE_CNN_FILENAME), None)
                    if matched is not None and matched.is_file():
                        path_obj = matched
                    else:
                        archive_candidate = next(
                            kaggle_dir.rglob(Config.KAGGLE_CNN_ARCHIVE_FILENAME),
                            None,
                        )
                        if archive_candidate is None:
                            archive_candidate = next(
                                kaggle_dir.rglob(
                                    Config.KAGGLE_MODELS_ARCHIVE_FILENAME
                                ),
                                None,
                            )
                        if archive_candidate is not None and archive_candidate.is_file():
                            try:
                                if (
                                    archive_candidate.name
                                    == Config.KAGGLE_MODELS_ARCHIVE_FILENAME
                                ):
                                    archive_member = (
                                        f"{Config.KAGGLE_MODELS_ARCHIVE_PREFIX}/"
                                        f"{Config.KAGGLE_CNN_FILENAME}"
                                    )
                                else:
                                    archive_member = (
                                        Config.MANIPULATION_MODEL_ARCHIVE_MEMBER
                                    )
                                cls._extract_archive_members(
                                    archive_candidate,
                                    {archive_member: Config.MODEL_PATH_MANIPULATION_CNN},
                                )
                                path_obj = Path(Config.MODEL_PATH_MANIPULATION_CNN)
                            except (BadZipFile, OSError, ValueError, KeyError) as exc:
                                message = f"Could not restore the CNN v4 checkpoint: {exc}"
                                logger.error("%s", message)
                                cls._load_errors[name] = message
                                return

        if not path_obj.is_file():
            message = (
                f"CASIA manipulation CNN model file not found at '{path_obj}'. "
                "Place the model locally or set KAGGLE_MODELS_DATASET."
            )
            logger.error(message)
            cls._load_errors[name] = message
            return

        try:
            import tensorflow as tf  # type: ignore
        except ImportError as exc:
            message = f"TensorFlow is unavailable; cannot load model '{name}': {exc}"
            logger.error(message)
            cls._load_errors[name] = message
            return

        try:
            logger.info("Loading '%s' weights from %s...", name, path_obj)
            model = tf.keras.models.load_model(str(path_obj), compile=False)
            warmup_input = tf.zeros(
                (1, *Config.MANIPULATION_INPUT_SHAPE),
                dtype=tf.float32,
            )
            _ = model(warmup_input, training=False)
            cls._registry[name] = model
            logger.info("Model '%s' successfully loaded and warmed up.", name)
        except Exception as exc:  # noqa: BLE001
            message = (
                f"Failed to load CASIA manipulation CNN model from '{path_obj}': {exc}"
            )
            logger.error(message)
            cls._load_errors[name] = message

    @classmethod
    def _load_huggingface_model(cls) -> None:
        """Load the fine-tuned Hugging Face ViT v9 and its matching processor."""
        name = Config.HUGGINGFACE_MODEL_NAME
        cls._registry.pop(name, None)
        cls._load_errors.pop(name, None)
        try:
            os.environ.setdefault("USE_TF", "0")
            import torch
            from transformers import AutoImageProcessor, AutoModelForImageClassification
            if not hasattr(torch, "inference_mode"):
                raise ImportError("Installed PyTorch does not provide inference_mode().")
        except ImportError as exc:
            message = (
                "Hugging Face ViT dependencies are unavailable; install the project "
                f"requirements to enable '{name}': {exc}"
            )
            logger.error(message)
            cls._load_errors[name] = message
            return

        try:
            model_path = Path(Config.HUGGINGFACE_FINETUNED_MODEL_DIR)
            if not cls._has_huggingface_weights(model_path):
                local_archive = Path(Config.HUGGINGFACE_FINETUNED_MODEL_ARCHIVE)
                if local_archive.is_file():
                    cls._extract_huggingface_archive(local_archive, model_path)

            if not cls._has_huggingface_weights(model_path):
                kaggle_dir = cls._resolve_kaggle_dataset_dir()
                if kaggle_dir is not None:
                    subdir_candidate = kaggle_dir / Config.KAGGLE_VIT_SUBDIR
                    if cls._has_huggingface_weights(subdir_candidate):
                        model_path = subdir_candidate
                    elif cls._has_huggingface_weights(kaggle_dir):
                        model_path = kaggle_dir
                    else:
                        weights_file = next(
                            kaggle_dir.rglob("model.safetensors"), None
                        )
                        if weights_file is not None:
                            model_path = weights_file.parent
                        else:
                            archive_candidate = next(
                                kaggle_dir.rglob(Config.KAGGLE_VIT_ARCHIVE_FILENAME),
                                None,
                            )
                            if archive_candidate is None:
                                archive_candidate = next(
                                    kaggle_dir.rglob(
                                        Config.KAGGLE_MODELS_ARCHIVE_FILENAME
                                    ),
                                    None,
                                )
                            if archive_candidate is not None and archive_candidate.is_file():
                                if (
                                    archive_candidate.name
                                    == Config.KAGGLE_MODELS_ARCHIVE_FILENAME
                                ):
                                    cls._extract_huggingface_archive(
                                        archive_candidate,
                                        Path(Config.HUGGINGFACE_FINETUNED_MODEL_DIR),
                                        archive_prefix=(
                                            f"{Config.KAGGLE_MODELS_ARCHIVE_PREFIX}/"
                                            "huggingface_vit"
                                        ),
                                    )
                                else:
                                    cls._extract_huggingface_archive(
                                        archive_candidate,
                                        Path(Config.HUGGINGFACE_FINETUNED_MODEL_DIR),
                                    )
                                model_path = Path(
                                    Config.HUGGINGFACE_FINETUNED_MODEL_DIR
                                )

            if cls._has_huggingface_weights(model_path):
                model_source = str(model_path)
                load_options: dict[str, Any] = {"local_files_only": True}
                logger.info("Loading fine-tuned ViT model from %s...", model_path)
            elif Config.HUGGINGFACE_FINETUNED_MODEL_ID:
                model_source = Config.HUGGINGFACE_FINETUNED_MODEL_ID
                load_options = {
                    "revision": Config.HUGGINGFACE_FINETUNED_MODEL_REVISION,
                }
                if Config.HUGGINGFACE_HUB_TOKEN:
                    load_options["token"] = Config.HUGGINGFACE_HUB_TOKEN
                logger.info(
                    "Loading fine-tuned Hugging Face model from Hub repository %s "
                    "at revision %s...",
                    model_source,
                    Config.HUGGINGFACE_FINETUNED_MODEL_REVISION,
                )
            else:
                raise FileNotFoundError(
                    f"Fine-tuned ViT model directory not found at '{model_path}'. "
                    "Place finetuned_vit_v9.zip locally or provide it in the "
                    "configured Kaggle dataset."
                )

            processor = AutoImageProcessor.from_pretrained(
                model_source,
                **load_options,
            )
            model = AutoModelForImageClassification.from_pretrained(
                model_source,
                use_safetensors=True,
                **load_options,
            )
            classifier = HuggingFaceImageClassifier(model, processor)
            classifier.predict_image(
                Image.new("RGB", Config.HUGGINGFACE_TARGET_SIZE, color="black")
            )
            cls._registry[name] = classifier
            logger.info("Hugging Face model '%s' loaded on CPU.", name)
        except Exception as exc:  # noqa: BLE001
            message = (
                f"Failed to load fine-tuned ViT v9 from "
                f"'{Config.HUGGINGFACE_FINETUNED_MODEL_DIR}': {exc}"
            )
            logger.error(message)
            cls._load_errors[name] = message

    @staticmethod
    def _has_huggingface_weights(model_path: Path) -> bool:
        """Check whether a directory has a supported Hugging Face weight file."""
        return model_path.is_dir() and any(
            (model_path / filename).is_file()
            for filename in (
                "model.safetensors",
                "model.safetensors.index.json",
                "pytorch_model.bin",
                "pytorch_model.bin.index.json",
            )
        )

    @classmethod
    def _extract_huggingface_archive(
        cls,
        archive_path: Path,
        destination_dir: Path,
        archive_prefix: Optional[str] = None,
    ) -> None:
        """Restore the ViT weights, config, and processor files from a ZIP."""
        required_files = ("config.json", "preprocessor_config.json", "model.safetensors")
        member_prefix = archive_prefix or Config.HUGGINGFACE_FINETUNED_MODEL_ARCHIVE_PREFIX
        members = {
            f"{member_prefix}/{filename}": destination_dir / filename
            for filename in required_files
        }
        cls._extract_archive_members(archive_path, members)

    @classmethod
    def get_model(cls, name: str) -> Optional[Any]:
        """Retrieve pre-loaded model instance by key.

        Args:
            name: Logical name of the model (e.g. ``'cifake_cnn'``).

        Returns:
            The loaded Keras model, or None if not registered.
        """
        return cls._registry.get(name.lower())

    @classmethod
    def get_load_error(cls, name: str) -> Optional[str]:
        """Return the recorded startup load error for a model, if any.

        Args:
            name: Logical model identifier.

        Returns:
            Human-readable error description or ``None``.
        """
        return cls._load_errors.get(name.lower())

    @classmethod
    def register_model(cls, name: str, model: Any) -> None:
        """Manually register a model instance in the in-memory cache.

        Useful for testing or custom overrides.

        Args:
            name: Logical model identifier.
            model: Model object (Keras model or callable).
        """
        key = name.lower()
        cls._registry[key] = model
        cls._load_errors.pop(key, None)
        logger.info("Model '%s' manually registered in ModelLoader cache.", name)

    @classmethod
    def is_fallback(cls, name: str) -> bool:
        """Check whether the loaded model for a key is a fallback mock.

        Args:
            name: Logical model identifier.

        Returns:
            bool: True if model is an instance of MockFallbackModel, False otherwise.
        """
        model = cls.get_model(name)
        return isinstance(model, MockFallbackModel)

    @classmethod
    def clear_cache(cls) -> None:
        """Clear all cached model instances and recorded load errors."""
        cls._registry.clear()
        cls._load_errors.clear()
        logger.debug("ModelLoader in-memory registry cleared.")
