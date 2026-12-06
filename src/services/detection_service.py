"""Orchestrate upload validation, Stage 1 metadata filter, and model inference."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Optional

from PIL import Image

from config import Config
from src.models.predictor import Predictor
from src.preprocessing.image_loader import load_image
from src.preprocessing.image_normalizer import prepare_tensor
from src.utils.exceptions import CorruptImageError, ModelInferenceError, ValidationError
from src.utils.file_validator import save_upload_securely
from src.utils.image_metadata import (
    Stage1Result,
    analyze_metadata,
    inspect_image_metadata,
    metadata_assessment_from_stage1,
)

_DEFAULT_INSPECT_IMAGE_METADATA = inspect_image_metadata
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DetectionService:
    """Coordinate secure image ingestion and task-specific image classification."""

    def __init__(self, model_name: Optional[str] = None) -> None:
        """Initialize the service with the configured default predictor.

        Args:
            model_name: Model identifier to use by default. Defaults to
                ``Config.ACTIVE_MODEL``.
        """
        self.model_name = (model_name or Config.ACTIVE_MODEL).lower()
        self.predictor = Predictor(model_name=self.model_name)

    def analyze_image(
        self,
        file_storage: Any,
        session_id: str,
        model_choice: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Classify an uploaded image using the selected task-specific model.

        Flow:
        1. Validate and save the upload securely.
        2. Inspect metadata and provenance.
        3. Allow Stage 1 to short-circuit only AI-vs-real models.
        4. Run the selected model with its task-specific preprocessing and labels.

        Args:
            file_storage: Uploaded image payload, such as Werkzeug ``FileStorage``.
            session_id: Session identifier used to isolate temporary artifacts.
            model_choice: Optional inference model override (must be supported).

        Returns:
            A dictionary containing the verdict, optional model score, paths,
            metadata assessment, Stage 1 evidence, and limitation notice.

        Raises:
            ValidationError: If the upload or selected model is invalid.
            ModelInferenceError: If the model is missing or inference fails.
            OSError: If an image artifact cannot be saved.
        """
        started_at = perf_counter()
        selected_model = (model_choice or self.model_name).lower()
        if selected_model not in Config.SUPPORTED_MODELS:
            raise ValidationError(f"Unsupported model choice: {selected_model}.")

        original_filename = getattr(file_storage, "filename", None)
        individual_predictions: Optional[Dict[str, Dict[str, Any]]] = None
        try:
            saved_path = save_upload_securely(file_storage, session_id)
            original_path = self._rename_original(saved_path)
            image = load_image(original_path)

            # --- Stage 1: Metadata & Provenance Filter -----------------------
            stage1 = analyze_metadata(original_path)
            if inspect_image_metadata is _DEFAULT_INSPECT_IMAGE_METADATA:
                metadata = metadata_assessment_from_stage1(stage1)
            else:
                metadata = inspect_image_metadata(original_path)

            if selected_model == Config.BOTH_MODELS_NAME:
                prediction, classification_source, individual_predictions = (
                    self._run_combined_models(image, stage1, metadata)
                )
            else:
                prediction, classification_source = self._run_single_model(
                    selected_model, image, stage1, metadata
                )

        except (CorruptImageError, ModelInferenceError, ValidationError) as error:
            logger.error("Image analysis failed for session %s: %s", session_id, error)
            raise
        except OSError as error:
            logger.error("Image analysis I/O failed for session %s: %s", session_id, error)
            raise

        provenance_verified = classification_source == "verified_c2pa"
        metadata_shortcircuit = classification_source == "metadata"

        if provenance_verified:
            disclaimer = Config.C2PA_PROVENANCE_NOTICE
        elif metadata_shortcircuit:
            disclaimer = Config.STAGE1_METADATA_NOTICE
        elif selected_model == Config.BOTH_MODELS_NAME:
            disclaimer = Config.BOTH_LIMITATION_NOTICE
        elif selected_model == Config.HUGGINGFACE_MODEL_NAME:
            disclaimer = Config.HUGGINGFACE_LIMITATION_NOTICE
        elif selected_model == Config.MANIPULATION_MODEL_NAME:
            disclaimer = Config.MANIPULATION_LIMITATION_NOTICE
        else:
            disclaimer = Config.CIFAKE_LIMITATION_NOTICE

        if provenance_verified:
            display_name = "Trusted C2PA Content Credentials"
            preprocessing_desc = (
                "Classification based on a trusted C2PA AI-origin assertion; "
                "ML inference skipped"
            )
        elif metadata_shortcircuit:
            display_name = f"Stage 1 Metadata ({stage1.generator or 'detected'})"
            preprocessing_desc = (
                "AI signature found in file metadata; ML inference skipped"
            )
        else:
            display_name = Config.MODEL_DISPLAY_NAMES[selected_model]
            preprocessing_desc = Config.MODEL_PREPROCESSING[selected_model]

        result_payload: Dict[str, Any] = {
            "session_id": session_id,
            "verdict_label": prediction["verdict_label"],
            "verdict_code": prediction["verdict_code"],
            "confidence": prediction["confidence"],
            "raw_probability": prediction["raw_probability"],
            "model_used": prediction["model_used"],
            "model_display_name": display_name,
            "preprocessing_description": preprocessing_desc,
            "model_task": (
                "manipulation"
                if selected_model == Config.MANIPULATION_MODEL_NAME
                else (
                    "both"
                    if selected_model == Config.BOTH_MODELS_NAME
                    else "ai_vs_real"
                )
            ),
            "task_name": Config.MODEL_TASK_NAMES[selected_model],
            "positive_class_label": Config.MODEL_POSITIVE_LABELS[selected_model],
            "classification_threshold": Config.MODEL_THRESHOLDS[selected_model],
            "score_type": (
                None
                if provenance_verified or metadata_shortcircuit
                else Config.MODEL_SCORE_TYPES[selected_model]
            ),
            "classification_source": classification_source,
            "metadata_assessment": {
                "c2pa_validation_state": metadata.c2pa_validation_state,
                "has_trusted_ai_claim": metadata.has_trusted_ai_claim,
                "metadata_clues": list(metadata.metadata_clues),
            },
            "stage1_result": stage1.to_dict(),
            "image_dimensions": image.size,
            "input_colorspace": image.mode,
            "latency_ms": (perf_counter() - started_at) * 1000,
            "original_image_path": str(original_path),
            "original_filename": original_filename,
            "disclaimer": disclaimer,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if individual_predictions is not None:
            result_payload["individual_predictions"] = individual_predictions
        return result_payload

    def _run_single_model(
        self,
        selected_model: str,
        image: Image.Image,
        stage1: Stage1Result,
        metadata: Any,
    ) -> tuple[Dict[str, Any], str]:
        """Run Stage 1 short-circuit (if AI-vs-real) and a single ML model.

        Args:
            selected_model: Single model identifier.
            image: Loaded RGB PIL image.
            stage1: Stage 1 metadata analysis result.
            metadata: Detailed provenance metadata inspection result.

        Returns:
            Tuple of ``(prediction_dict, classification_source)``.
        """
        is_ai_detection = selected_model in Config.CIFAKE_SUPPORTED_MODELS
        if is_ai_detection and metadata.has_trusted_ai_claim:
            return (
                {
                    "raw_probability": None,
                    "verdict_code": 1,
                    "verdict_label": Config.CIFAKE_CLASS_LABELS[1],
                    "confidence": None,
                    "model_used": None,
                },
                "verified_c2pa",
            )
        if (
            is_ai_detection
            and not stage1.route_to_stage2
            and stage1.status == "ai_detected"
        ):
            return (
                {
                    "raw_probability": None,
                    "verdict_code": 1,
                    "verdict_label": Config.CIFAKE_CLASS_LABELS[1],
                    "confidence": None,
                    "model_used": None,
                },
                "metadata",
            )

        predictor = (
            self.predictor
            if selected_model == self.model_name
            else Predictor(model_name=selected_model)
        )
        if selected_model == Config.HUGGINGFACE_MODEL_NAME:
            return predictor.predict_image(image), "model"

        is_manipulation = selected_model == Config.MANIPULATION_MODEL_NAME
        tensor = prepare_tensor(
            image,
            target_size=(
                Config.MANIPULATION_TARGET_SIZE
                if is_manipulation
                else Config.CIFAKE_TARGET_SIZE
            ),
            mode=(
                Config.MANIPULATION_NORMALIZATION_MODE
                if is_manipulation
                else Config.CIFAKE_NORMALIZATION_MODE
            ),
            resample=Image.Resampling.BILINEAR,
        )
        return predictor.predict(tensor), "model"

    def _run_combined_models(
        self,
        image: Image.Image,
        stage1: Stage1Result,
        metadata: Any,
    ) -> tuple[Dict[str, Any], str, Dict[str, Dict[str, Any]]]:
        """Run both ViT and CASIA CNN and combine into a Real/Fake verdict.

        Args:
            image: Loaded RGB PIL image.
            stage1: Stage 1 metadata analysis result.
            metadata: Detailed provenance metadata inspection result.

        Returns:
            Tuple of ``(combined_prediction, classification_source, breakdown)``.
        """
        vit_pred, vit_source = self._run_single_model(
            Config.HUGGINGFACE_MODEL_NAME, image, stage1, metadata
        )
        cnn_pred, _ = self._run_single_model(
            Config.MANIPULATION_MODEL_NAME, image, stage1, metadata
        )

        is_fake = int(vit_pred["verdict_code"]) == 1 or int(cnn_pred["verdict_code"]) == 1
        verdict_code = 1 if is_fake else 0
        verdict_label = Config.BOTH_CLASS_LABELS[verdict_code]

        probs = [
            float(p)
            for p in (vit_pred.get("raw_probability"), cnn_pred.get("raw_probability"))
            if p is not None
        ]
        raw_probability = max(probs) if probs else None

        if is_fake:
            flagged_confs = [
                float(pred["confidence"])
                for pred in (vit_pred, cnn_pred)
                if int(pred["verdict_code"]) == 1 and pred.get("confidence") is not None
            ]
            confidence: Optional[float] = max(flagged_confs) if flagged_confs else None
            classification_source = vit_source if int(vit_pred["verdict_code"]) == 1 else "model"
        else:
            real_confs = [
                float(pred["confidence"])
                for pred in (vit_pred, cnn_pred)
                if pred.get("confidence") is not None
            ]
            confidence = min(real_confs) if real_confs else None
            classification_source = "model"

        combined_prediction = {
            "raw_probability": raw_probability,
            "verdict_code": verdict_code,
            "verdict_label": verdict_label,
            "confidence": confidence,
            "model_used": Config.BOTH_MODELS_NAME,
        }
        breakdown = {
            "vit": {
                "display_name": Config.MODEL_DISPLAY_NAMES[Config.HUGGINGFACE_MODEL_NAME],
                "task_name": Config.MODEL_TASK_NAMES[Config.HUGGINGFACE_MODEL_NAME],
                "verdict_label": vit_pred["verdict_label"],
                "verdict_code": vit_pred["verdict_code"],
                "raw_probability": vit_pred.get("raw_probability"),
                "confidence": vit_pred.get("confidence"),
                "source": vit_source,
            },
            "cnn": {
                "display_name": Config.MODEL_DISPLAY_NAMES[Config.MANIPULATION_MODEL_NAME],
                "task_name": Config.MODEL_TASK_NAMES[Config.MANIPULATION_MODEL_NAME],
                "verdict_label": cnn_pred["verdict_label"],
                "verdict_code": cnn_pred["verdict_code"],
                "raw_probability": cnn_pred.get("raw_probability"),
                "confidence": cnn_pred.get("confidence"),
                "source": "model",
            },
        }
        return combined_prediction, classification_source, breakdown

    @staticmethod
    def _rename_original(saved_path: Path) -> Path:
        """Rename a securely saved upload to the session artifact naming format.

        Args:
            saved_path: Path returned by ``save_upload_securely``.

        Returns:
            The original image path ending in ``_orig`` and its validated extension.
        """
        unique_id = saved_path.name.partition("_")[0]
        original_path = saved_path.with_name(
            f"{unique_id}_orig{saved_path.suffix.lower()}"
        )
        saved_path.rename(original_path)
        return original_path
