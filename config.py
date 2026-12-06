"""Centralized Configuration Module for Image Manipulation Detection System.

All application constants, directories, limits, hyperparameters, and forensic
defaults are defined exclusively in this module. Hardcoded paths or constants
in other modules are strictly prohibited.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional, Set, Tuple
from dotenv import load_dotenv



# Ingest environment variables from .env file if python-dotenv is available
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


class Config:
    """Master configuration class managing paths, hyperparameters, and limits."""

    # -------------------------------------------------------------------------
    # Base Directories & Filesystem Hierarchy
    # -------------------------------------------------------------------------
    BASE_DIR: Path = Path(__file__).resolve().parent
    DATA_DIR: Path = BASE_DIR / "data"
    RAW_DATA_DIR: Path = DATA_DIR / "raw"
    CASIA_V1_DIR: Path = RAW_DATA_DIR / "casia_v1"
    CASIA_V2_DIR: Path = RAW_DATA_DIR / "casia_v2"
    DATASET_IMAGE_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png", ".tif"}
    ANNOTATIONS_DIR: Path = DATA_DIR / "annotations"
    PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
    METADATA_DIR: Path = DATA_DIR / "metadata"
    DATASET_INVENTORY_PATH: Path = METADATA_DIR / "dataset_inventory.csv"
    DATASET_LABELS_PATH: Path = METADATA_DIR / "dataset_labels.csv"
    DATASET_SPLIT_PATH: Path = METADATA_DIR / "dataset_split.csv"
    CORRUPT_FILES_LOG: Path = METADATA_DIR / "corrupt_files.log"
    SPLITS_DIR: Path = DATA_DIR / "splits"

    CASIA_V1_VERSION: str = "CASIA_v1"
    CASIA_V2_VERSION: str = "CASIA_v2"
    AUTHENTIC_LABEL: int = 0
    MANIPULATED_LABEL: int = 1
    AUTHENTIC_LABEL_NAME: str = "Authentic"
    MANIPULATED_LABEL_NAME: str = "Manipulated"
    AUTHENTIC_PREFIX: str = "Au_"
    TAMPERED_PREFIX: str = "Tp_"
    COPY_MOVE_PREFIX: str = "Tp_S_"
    SPLICING_PREFIXES: tuple[str, ...] = ("Tp_D_", "Sp_")
    PRISTINE_MANIPULATION_TYPE: str = "Pristine"
    COPY_MOVE_MANIPULATION_TYPE: str = "Copy-Move"
    SPLICING_MANIPULATION_TYPE: str = "Splicing"
    GENERAL_MANIPULATION_TYPE: str = "General"
    DATASET_INVENTORY_COLUMNS: tuple[str, ...] = (
        "image_id",
        "filepath",
        "filename",
        "dataset_version",
        "format",
        "width",
        "height",
        "channels",
        "filesize_bytes",
        "is_valid",
    )
    DATASET_LABEL_COLUMNS: tuple[str, ...] = (
        "image_id",
        "filename",
        "label",
        "label_name",
        "manipulation_type",
        "group_id",
        "dataset_version",
    )
    DATASET_SPLIT_COLUMNS: tuple[str, ...] = (
        "image_id",
        "filename",
        "label",
        "label_name",
        "group_id",
        "split",
        "dataset_version",
    )
    DATASET_SPLIT_NAMES: tuple[str, ...] = ("train", "validation", "test")
    DATASET_TRAIN_RATIO: float = 0.70
    DATASET_VALIDATION_RATIO: float = 0.15
    DATASET_TEST_RATIO: float = 0.15
    DATASET_MINIMUM_GROUPS: int = 4
    EVALUATION_MODEL_CHOICES: tuple[str, ...] = ("cnn", "mobilenet", "both")
    RESULTS_TEMPLATE_PATH: Path = BASE_DIR / "docs" / "reports" / "RESULTS_TEMPLATE.md"
    PLOT_DPI: int = 150

    ARTIFACTS_DIR: Path = BASE_DIR / "artifacts"
    MODEL_DIR: Path = ARTIFACTS_DIR / "models"
    PLOTS_DIR: Path = ARTIFACTS_DIR / "plots"
    REPORTS_DIR: Path = ARTIFACTS_DIR / "reports"
    PREDICTIONS_DIR: Path = ARTIFACTS_DIR / "predictions"

    TEMP_DIR: Path = BASE_DIR / "temp"
    UPLOAD_FOLDER: Path = TEMP_DIR / "uploads"

    # -------------------------------------------------------------------------
    # File Ingestion & Security Bounds
    # -------------------------------------------------------------------------
    MAX_CONTENT_LENGTH: int = 16 * 1024 * 1024  # 16 MB maximum upload payload
    ALLOWED_EXTENSIONS: Set[str] = {"jpg", "jpeg", "png"}
    MAX_IMAGE_PIXELS: int = 50_000_000  # Pillow decompression bomb protection
    TEMP_FILE_EXPIRY: int = 1800  # 30 minutes in seconds
    PIXEL_VALUE_MAX: float = 255.0
    METADATA_VALUE_SCAN_LIMIT: int = 16_384
    C2PA_TRUST_ANCHORS_PATH: Optional[Path] = (
        Path(os.environ["C2PA_TRUST_ANCHORS_PATH"]).expanduser()
        if os.getenv("C2PA_TRUST_ANCHORS_PATH")
        else None
    )
    MAX_ANALYSIS_LATENCY_SECONDS: float = 5.0
    PERFORMANCE_TEST_ITERATIONS: int = 10

    # -------------------------------------------------------------------------
    # Stage 1 — Metadata & Provenance Filter
    # -------------------------------------------------------------------------
    STAGE1_MAX_METADATA_BYTES: int = 2 * 1024 * 1024  # stop raw chunk scan at 2 MB

    # IPTC digital source type vocabulary values recognized as AI-origin.
    STAGE1_AI_SOURCE_TYPES: frozenset[str] = frozenset({
        "trainedalgorithmicmedia",
        "compositewithtrainedalgorithmicmedia",
        "algorithmicmedia",
        "compositesynthetic",
    })

    # (lowercase marker, display name) — add new generators in one line.
    STAGE1_AI_GENERATOR_MARKERS: tuple[tuple[str, str], ...] = (
        ("midjourney", "Midjourney"),
        ("dall-e", "DALL-E"),
        ("dalle", "DALL-E"),
        ("openai", "OpenAI"),
        ("chatgpt", "ChatGPT / DALL-E"),
        ("gemini", "Google Gemini"),
        ("imagen", "Google Imagen"),
        ("firefly", "Adobe Firefly"),
        ("stable diffusion", "Stable Diffusion"),
        ("sdxl", "Stable Diffusion XL"),
        ("stability.ai", "Stability AI"),
        ("stability ai", "Stability AI"),
        ("automatic1111", "AUTOMATIC1111"),
        ("comfyui", "ComfyUI"),
        ("invokeai", "InvokeAI"),
        ("fooocus", "Fooocus"),
        ("novelai", "NovelAI"),
        ("leonardo", "Leonardo AI"),
        ("ideogram", "Ideogram"),
        ("flux", "Flux"),
        ("bing image creator", "Microsoft Bing Image Creator"),
        ("microsoft designer", "Microsoft Designer"),
        ("canva ai", "Canva AI"),
        ("meta ai", "Meta AI"),
        ("generative ai", "Generative AI"),
        ("ai generated", "AI Generated"),
        ("made with ai", "Made with AI"),
    )

    # Markers for Stable Diffusion AUTOMATIC1111/Forge-style parameter chunks.
    STAGE1_SD_PARAMETER_MARKERS: tuple[str, ...] = (
        "steps:",
        "sampler:",
        "cfg scale:",
        "seed:",
        "model hash:",
    )

    # EXIF tag names (lowercase) for source-classification in evidence items.
    STAGE1_EXIF_FIELDS: frozenset[str] = frozenset({
        "software",
        "imagedescription",
        "usercomment",
        "artist",
        "make",
        "model",
        "copyright",
    })

    # Magic byte signatures for verification
    MAGIC_BYTES: dict[str, bytes] = {
        "jpeg": b"\xff\xd8\xff",
        "png": b"\x89PNG\r\n\x1a\n",
    }

    # -------------------------------------------------------------------------
    # Deep Learning Hyperparameters & Model Paths
    # -------------------------------------------------------------------------
    INPUT_SHAPE: Tuple[int, int, int] = (224, 224, 3)
    TARGET_SIZE: Tuple[int, int] = (224, 224)
    BATCH_SIZE: int = 32
    DEFAULT_EPOCHS: int = 50
    RANDOM_SEED: int = 42
    MOBILENET_WEIGHTS: str = "imagenet"
    MOBILENET_BASE_MODEL_NAME: str = "mobilenetv2_base"
    MOBILENET_MODEL_NAME: str = "mobilenet_classifier"
    MOBILENET_NORMALIZATION_MODE: str = "mobilenet"
    MOBILENET_HEAD_UNITS: tuple[int, int] = (256, 128)
    MOBILENET_HEAD_DROPOUT_RATES: tuple[float, float] = (0.4, 0.3)
    MOBILENET_OUTPUT_UNITS: int = 1
    MOBILENET_INITIAL_LEARNING_RATE: float = 1e-3
    MOBILENET_FINE_TUNE_LEARNING_RATE: float = 1e-5
    MOBILENET_LAYERS_TO_UNFREEZE: int = 30
    MOBILENET_WARMUP_EPOCHS: int = 15
    MOBILENET_FINE_TUNE_EPOCHS: int = 25
    MOBILENET_EARLY_STOPPING_PATIENCE: int = 5

    ACTIVE_MODEL: str = os.getenv("ACTIVE_MODEL", "huggingface_vit").lower()
    MODEL_PATH_CNN: Path = MODEL_DIR / "cnn_model.keras"
    MODEL_PATH_MOBILENET: Path = MODEL_DIR / "mobilenet_model.keras"
    # Preferred export filename from Colab training (takes precedence over MODEL_PATH_MOBILENET)
    MODEL_PATH_MOBILENET_V2: Path = MODEL_DIR / "mobilenetv2.keras"

    # CIFAKE Real-vs-AI-Generated classification configuration
    CIFAKE_MODEL_DIR: Path = (
        ARTIFACTS_DIR / "cifake" / "ai_vs_real_genimage_outputs_v3" / "cnn"
    )
    MODEL_PATH_CIFAKE_CNN: Path = (
        CIFAKE_MODEL_DIR / "cifake_custom_cnn_ai_vs_real_genimage_v3.keras"
    )
    CIFAKE_MODEL_NAME: str = "cifake_cnn"
    HUGGINGFACE_MODEL_NAME: str = "huggingface_vit"
    HUGGINGFACE_MODEL_ID: str = "dima806/ai_vs_real_image_detection"
    HUGGINGFACE_MODEL_REVISION: str = "5d647683672ffd0080441f4e8b4345934c44cc61"
    HUGGINGFACE_FINETUNED_MODEL_ID: Optional[str] = (
        os.getenv("HUGGINGFACE_FINETUNED_MODEL_ID") or None
    )
    HUGGINGFACE_FINETUNED_MODEL_REVISION: str = os.getenv(
        "HUGGINGFACE_FINETUNED_MODEL_REVISION", "main"
    )
    HUGGINGFACE_HUB_TOKEN: Optional[str] = os.getenv("HF_TOKEN") or None
    HUGGINGFACE_FINETUNED_MODEL_DIR: Path = (
        ARTIFACTS_DIR / "cifake" / "ai_vs_real_artifact_v9" / "huggingface_vit"
    )
    HUGGINGFACE_FINETUNED_MODEL_ARCHIVE: Path = (
        ARTIFACTS_DIR / "datasets" / "finetuned_vit_v9.zip"
    )
    HUGGINGFACE_FINETUNED_MODEL_ARCHIVE_PREFIX: str = (
        "ai_vs_real_artifact_v9/huggingface_vit"
    )
    # Kaggle Model Dataset configuration (hosts both ViT and CASIA CNN)
    KAGGLE_MODELS_DATASET: Optional[str] = (
        os.getenv("KAGGLE_MODELS_DATASET") or None
    )
    KAGGLE_MODELS_ARCHIVE_FILENAME: str = os.getenv(
        "KAGGLE_MODELS_ARCHIVE_FILENAME", "veritaslens-models.zip"
    )
    KAGGLE_MODELS_ARCHIVE_PREFIX: str = os.getenv(
        "KAGGLE_MODELS_ARCHIVE_PREFIX", "veritaslens-models"
    )
    KAGGLE_API_TOKEN: Optional[str] = os.getenv("KAGGLE_API_TOKEN") or None
    KAGGLE_USERNAME: Optional[str] = os.getenv("KAGGLE_USERNAME") or None
    KAGGLE_KEY: Optional[str] = os.getenv("KAGGLE_KEY") or None
    KAGGLE_VIT_SUBDIR: str = os.getenv(
        "KAGGLE_VIT_SUBDIR", "ai_vs_real_artifact_v9/huggingface_vit"
    )
    KAGGLE_VIT_ARCHIVE_FILENAME: str = os.getenv(
        "KAGGLE_VIT_ARCHIVE_FILENAME", "finetuned_vit_v9.zip"
    )
    KAGGLE_CNN_FILENAME: str = os.getenv(
        "KAGGLE_CNN_FILENAME", "casia_manipulation_cnn_v4.keras"
    )
    KAGGLE_CNN_ARCHIVE_FILENAME: str = os.getenv(
        "KAGGLE_CNN_ARCHIVE_FILENAME", "finetuned_cnn_v4.zip"
    )
    CIFAKE_SUPPORTED_MODELS: tuple[str, ...] = (
        CIFAKE_MODEL_NAME,
        HUGGINGFACE_MODEL_NAME,
    )
    CIFAKE_MODEL_DISPLAY_NAMES: dict[str, str] = {
        CIFAKE_MODEL_NAME: "CIFAKE Custom CNN",
        HUGGINGFACE_MODEL_NAME: "Fine-tuned Hugging Face ViT",
    }
    CIFAKE_MODEL_PREPROCESSING: dict[str, str] = {
        CIFAKE_MODEL_NAME: "32x32 RGB, bilinear resize, pixel values scaled to [0, 1]",
        HUGGINGFACE_MODEL_NAME: (
            "224x224 RGB, resized and normalized by the Hugging Face image processor"
        ),
    }
    CIFAKE_MODEL_SCORE_TYPES: dict[str, str] = {
        CIFAKE_MODEL_NAME: "sigmoid",
        HUGGINGFACE_MODEL_NAME: "softmax",
    }
    CIFAKE_INPUT_SHAPE: Tuple[int, int, int] = (32, 32, 3)
    CIFAKE_TARGET_SIZE: Tuple[int, int] = (32, 32)
    CIFAKE_NORMALIZATION_MODE: str = "standard"
    HUGGINGFACE_INPUT_SHAPE: Tuple[int, int, int] = (224, 224, 3)
    HUGGINGFACE_TARGET_SIZE: Tuple[int, int] = (224, 224)
    HUGGINGFACE_CLASSIFICATION_THRESHOLD: float = 0.65
    HUGGINGFACE_LIMITATION_NOTICE: str = (
        "The ViT v9 scored 94.26% accuracy and 0.9864 ROC-AUC at its 0.65 threshold on "
        "8,993 test images. Its archive does not include a test manifest, so the split "
        "composition cannot be independently verified. These results do not establish "
        "performance on arbitrary images or unseen sources."
    )
    CIFAKE_CLASS_LABELS: dict[int, str] = {
        0: "Real photo",
        1: "AI-generated",
    }
    CLASSIFICATION_THRESHOLD: float = 0.5
    MANIPULATION_MODEL_NAME: str = "casia_cnn"
    MANIPULATION_MODEL_DIR: Path = ARTIFACTS_DIR / "manipulation" / "casia_cnn_v4"
    MANIPULATION_MODEL_ARCHIVE: Path = (
        ARTIFACTS_DIR / "datasets" / "finetuned_cnn_v4.zip"
    )
    MANIPULATION_MODEL_ARCHIVE_MEMBER: str = (
        "finetuned_vit_v9_and_cnn_v4/casia_cnn_v4/"
        "casia_manipulation_cnn_v4.keras"
    )
    MODEL_PATH_MANIPULATION_CNN: Path = (
        MANIPULATION_MODEL_DIR / "casia_manipulation_cnn_v4.keras"
    )
    MODEL_PATH_MANIPULATION_CNN_V2: Path = (
        MANIPULATION_MODEL_DIR.parent
        / "casia_cnn_v2"
        / "casia_manipulation_cnn_imd2020_finetuned_best.keras"
    )
    MANIPULATION_INPUT_SHAPE: Tuple[int, int, int] = (224, 224, 3)
    MANIPULATION_TARGET_SIZE: Tuple[int, int] = (224, 224)
    MANIPULATION_NORMALIZATION_MODE: str = "standard"
    MANIPULATION_CLASSIFICATION_THRESHOLD: float = 0.31
    MANIPULATION_CLASS_LABELS: dict[int, str] = {
        0: "Authentic",
        1: "Manipulated",
    }
    MANIPULATION_LIMITATION_NOTICE: str = (
        "The CASIA + IMD2020 CNN v4 scored 61.90% accuracy and 0.6795 ROC-AUC at "
        "its 0.31 threshold on a saved 1,399-image test split. Its precision was "
        "31.81%, so positive predictions require caution. Performance on arbitrary "
        "real-world images is unknown, and the archive does not include a test manifest. "
        "Its output "
        "is an investigative aid, not definitive proof of manipulation."
    )
    BOTH_MODELS_NAME: str = "both_models"
    BOTH_CLASS_LABELS: dict[int, str] = {
        0: "Real",
        1: "Fake",
    }
    BOTH_LIMITATION_NOTICE: str = (
        "Combined mode runs both the Fine-tuned Hugging Face ViT (AI-generated vs. real) "
        "and the CASIA + IMD2020 Custom CNN (authentic vs. manipulated), plus Stage 1 "
        "metadata/C2PA checks. An image is marked Fake if either model or verified AI "
        "provenance flags it above its threshold. This is an investigative screening aid, "
        "not definitive proof."
    )
    SUPPORTED_MODELS: tuple[str, ...] = CIFAKE_SUPPORTED_MODELS + (
        MANIPULATION_MODEL_NAME,
        BOTH_MODELS_NAME,
    )
    APP_SUPPORTED_MODELS: tuple[str, ...] = (
        HUGGINGFACE_MODEL_NAME,
        MANIPULATION_MODEL_NAME,
        BOTH_MODELS_NAME,
    )
    MODEL_CLASS_LABELS: dict[str, dict[int, str]] = {
        CIFAKE_MODEL_NAME: CIFAKE_CLASS_LABELS,
        HUGGINGFACE_MODEL_NAME: CIFAKE_CLASS_LABELS,
        MANIPULATION_MODEL_NAME: MANIPULATION_CLASS_LABELS,
        BOTH_MODELS_NAME: BOTH_CLASS_LABELS,
    }
    MODEL_DISPLAY_NAMES: dict[str, str] = {
        **CIFAKE_MODEL_DISPLAY_NAMES,
        HUGGINGFACE_MODEL_NAME: "Fine-tuned Hugging Face ViT (v9)",
        MANIPULATION_MODEL_NAME: "CASIA + IMD2020 Custom CNN (v4)",
        BOTH_MODELS_NAME: "Both Models (ViT + CNN)",
    }
    MODEL_PREPROCESSING: dict[str, str] = {
        **CIFAKE_MODEL_PREPROCESSING,
        MANIPULATION_MODEL_NAME: (
            "224x224 RGB, bilinear resize, pixel values scaled to [0, 1]"
        ),
        BOTH_MODELS_NAME: (
            "224x224 RGB; HF image processor for ViT and [0, 1] scaling for CNN"
        ),
    }
    MODEL_SCORE_TYPES: dict[str, str] = {
        **CIFAKE_MODEL_SCORE_TYPES,
        MANIPULATION_MODEL_NAME: "sigmoid",
        BOTH_MODELS_NAME: "combined_max",
    }
    MODEL_TASK_NAMES: dict[str, str] = {
        CIFAKE_MODEL_NAME: "AI-generated vs. real",
        HUGGINGFACE_MODEL_NAME: "AI-generated vs. real",
        MANIPULATION_MODEL_NAME: "Authentic vs. manipulated",
        BOTH_MODELS_NAME: "Real vs. fake (combined ViT + CNN)",
    }
    MODEL_POSITIVE_LABELS: dict[str, str] = {
        CIFAKE_MODEL_NAME: CIFAKE_CLASS_LABELS[1],
        HUGGINGFACE_MODEL_NAME: CIFAKE_CLASS_LABELS[1],
        MANIPULATION_MODEL_NAME: MANIPULATION_CLASS_LABELS[1],
        BOTH_MODELS_NAME: BOTH_CLASS_LABELS[1],
    }
    MODEL_THRESHOLDS: dict[str, float] = {
        CIFAKE_MODEL_NAME: CLASSIFICATION_THRESHOLD,
        HUGGINGFACE_MODEL_NAME: HUGGINGFACE_CLASSIFICATION_THRESHOLD,
        MANIPULATION_MODEL_NAME: MANIPULATION_CLASSIFICATION_THRESHOLD,
        BOTH_MODELS_NAME: CLASSIFICATION_THRESHOLD,
    }
    CIFAKE_LIMITATION_NOTICE: str = (
        "Limitation notice: This CNN was further fine-tuned on GenImage and scored "
        "50.93% accuracy on 10,000 images from the held-out Midjourney generator. "
        "This is a generator-specific result, not a universal real-world accuracy estimate. "
        "Its performance on other unseen generators or arbitrary real-world images has "
        "not been established; do not treat it as a reliable universal AI-image detector."
    )
    C2PA_PROVENANCE_NOTICE: str = (
        "A trusted C2PA manifest contains an explicit AI-origin assertion. This verifies "
        "the signed provenance claim, not the truth of every statement about the image."
    )
    STAGE1_METADATA_NOTICE: str = (
        "AI-generation metadata was found embedded in this file (e.g. generation parameters "
        "or a known AI tool name). Unsigned metadata can be forged; this finding is a strong "
        "signal but not cryptographic proof."
    )
    CIFAKE_REPORT_TITLE: str = "CIFAKE AI-GENERATED VS. REAL IMAGE CLASSIFIER"
    REPORT_TITLE: str = "IMAGE CLASSIFICATION REPORT"
    CIFAKE_REPORT_SUBTITLE: str = "Automated Classification Summary Report"

    # Class definitions (retained for CASIA dataset/training scripts)
    CLASS_LABELS: dict[int, str] = {
        0: "Authentic",
        1: "Potentially Manipulated",
    }

    # -------------------------------------------------------------------------
    # Image Forensics & Error Level Analysis (ELA)
    # -------------------------------------------------------------------------
    ELA_MIN_QUALITY: int = 1
    ELA_MAX_QUALITY: int = 95
    ELA_QUALITY: int = 90
    ELA_ENHANCEMENT_FACTOR: float = 10.0
    ELA_DISCLAIMER: str = (
        "ELA visualization is an investigative aid. Bright regions in the ELA image indicate "
        "potential compression inconsistencies and do not constitute definitive "
        "proof of digital manipulation."
    )
    FORENSIC_REPORT_TITLE: str = "IMAGE MANIPULATION DETECTION SYSTEM"
    FORENSIC_REPORT_SUBTITLE: str = "Automated Preliminary Forensic Screening Report"
    FORENSIC_REPORT_DISCLAIMER: str = (
        "This report is generated by an automated deep-learning system for PRELIMINARY "
        "SCREENING purposes only. The prediction does not constitute professional forensic "
        "analysis or legal evidence. ELA visualization is an investigative aid and does "
        "not definitively prove or disprove image manipulation."
    )

    # -------------------------------------------------------------------------
    # Flask Web Application & Security
    # -------------------------------------------------------------------------
    SECRET_KEY: str = os.getenv(
        "SECRET_KEY", "replace-with-a-secure-random-32-char-key-in-production"
    )
    FLASK_APP: str = os.getenv("FLASK_APP", "app.py")
    FLASK_ENV: str = os.getenv("FLASK_ENV", "development")
    DEBUG: bool = os.getenv("FLASK_DEBUG", "1") == "1"
    HOST: str = os.getenv("HOST", "127.0.0.1")
    PORT: int = int(os.getenv("PORT", "5000"))
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").upper()
    LOG_FILE: Optional[Path] = ARTIFACTS_DIR / "app.log"
    ENABLE_FILE_LOGGING: bool = os.getenv("ENABLE_FILE_LOGGING", "0") == "1"

    @classmethod
    def init_app(cls, app: Optional[Any] = None) -> None:
        """Initialize and verify application filesystem hierarchy.

        Ensures all runtime directories exist before execution commences.

        Args:
            app: Optional Flask application instance whose configured upload
                directory should also be created.
        """
        directories = [
            cls.DATA_DIR,
            cls.RAW_DATA_DIR,
            cls.CASIA_V1_DIR,
            cls.CASIA_V2_DIR,
            cls.ANNOTATIONS_DIR,
            cls.PROCESSED_DATA_DIR,
            cls.METADATA_DIR,
            cls.SPLITS_DIR,
            cls.ARTIFACTS_DIR,
            cls.MODEL_DIR,
            cls.PLOTS_DIR,
            cls.REPORTS_DIR,
            cls.PREDICTIONS_DIR,
            cls.TEMP_DIR,
            Path(app.config.get("UPLOAD_FOLDER") or cls.UPLOAD_FOLDER)
            if app is not None
            else cls.UPLOAD_FOLDER,
        ]

        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
