"""Local fine-tuning script for ViT v7 and CNN v2 on local face datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path
from typing import Any, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
import torch
from PIL import Image, UnidentifiedImageError
from sklearn.metrics import (
    accuracy_score,
    auc,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    get_cosine_schedule_with_warmup,
)

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Config
from src.utils.logger import get_logger

logger = get_logger(__name__)

_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp"})
_CLASS_FOLDER_MAP: dict[str, tuple[int, str]] = {
    "real faces": (0, "Real"),
    "face_real": (0, "Real"),
    "fake faces": (1, "Fake"),
    "face_fake": (1, "Fake"),
}


class _LocalImageDataset(Dataset):
    """PyTorch Dataset for loading RGB images from disk."""

    def __init__(self, frame: pd.DataFrame, augment: bool = False) -> None:
        """Initialize dataset paths and labels.

        Args:
            frame: DataFrame containing ``filepath`` and ``label`` columns.
            augment: Whether to apply random horizontal flips.
        """
        self.paths: list[str] = frame["filepath"].tolist()
        self.labels: list[int] = frame["label"].astype(int).tolist()
        self.augment = augment

    def __len__(self) -> int:
        """Return total number of samples."""
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[Image.Image, int]:
        """Load and optionally flip an RGB image.

        Args:
            idx: Sample index.

        Returns:
            Tuple of ``(PIL.Image.Image, label)``.
        """
        with Image.open(self.paths[idx]) as opened:
            image = opened.convert("RGB")
        if self.augment and np.random.rand() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        return image, self.labels[idx]


def collect_and_split_dataset(
    dataset_roots: list[Path],
    max_per_class: Optional[int],
    seed: int = Config.RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Scan local dataset folders, deduplicate by SHA-256, and split 70/15/15.

    Args:
        dataset_roots: List of root directories to scan.
        max_per_class: Optional cap on samples per class for faster CPU runs.
        seed: Random seed for reproducible splitting.

    Returns:
        Tuple of ``(train_df, val_df, test_df)``.

    Raises:
        FileNotFoundError: If no valid images are discovered.
    """
    candidates: list[dict[str, Any]] = []
    for root in dataset_roots:
        if not root.exists():
            logger.warning("Dataset root does not exist, skipping: %s", root)
            continue
        for folder in root.rglob("*"):
            key = folder.name.lower()
            if folder.is_dir() and key in _CLASS_FOLDER_MAP:
                label, label_name = _CLASS_FOLDER_MAP[key]
                for img_path in folder.rglob("*"):
                    if img_path.is_file() and img_path.suffix.lower() in _IMAGE_EXTENSIONS:
                        candidates.append(
                            {
                                "filepath": str(img_path),
                                "label": label,
                                "label_name": label_name,
                            }
                        )

    if not candidates:
        raise FileNotFoundError("No valid dataset images found under the configured roots.")

    if max_per_class is not None:
        if max_per_class < 1:
            raise ValueError("max_per_class must be a positive integer.")
        rng = np.random.default_rng(seed)
        candidates_by_label: dict[int, list[dict[str, Any]]] = {}
        for row in candidates:
            candidates_by_label.setdefault(row["label"], []).append(row)
        sampled_candidates: list[dict[str, Any]] = []
        for label in sorted(candidates_by_label):
            rows = candidates_by_label[label]
            indices = rng.choice(
                len(rows), size=min(len(rows), max_per_class), replace=False
            )
            sampled_candidates.extend(rows[int(index)] for index in indices)
        candidates = sampled_candidates

    logger.info("Found %d candidate images. Validating and deduplicating...", len(candidates))
    clean_rows: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    for row in candidates:
        path = Path(row["filepath"])
        try:
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            if sha in seen_hashes:
                continue
            with Image.open(path) as img:
                img.verify()
        except (OSError, UnidentifiedImageError, ValueError):
            continue
        seen_hashes.add(sha)
        row["sha256"] = sha
        clean_rows.append(row)

    frame = pd.DataFrame(clean_rows)

    train_df, temp_df = train_test_split(
        frame, test_size=0.30, stratify=frame["label"], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"], random_state=seed
    )

    assert set(train_df["sha256"]).isdisjoint(set(val_df["sha256"]))
    assert set(train_df["sha256"]).isdisjoint(set(test_df["sha256"]))
    assert set(val_df["sha256"]).isdisjoint(set(test_df["sha256"]))

    logger.info(
        "Split sizes -> train: %d, val: %d, test: %d",
        len(train_df),
        len(val_df),
        len(test_df),
    )
    return train_df, val_df, test_df


def _configure_tensorflow_gpu(require_gpu: bool) -> None:
    """Enable TensorFlow GPU memory growth and optionally require GPU availability.

    Args:
        require_gpu: Whether to raise an error when TensorFlow cannot see a GPU.

    Raises:
        RuntimeError: If require_gpu is true and TensorFlow has no visible GPU.
    """
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        if require_gpu:
            raise RuntimeError(
                "TensorFlow cannot see a GPU. Install the tensorflow[and-cuda] dependencies "
                "and verify CUDA runtime compatibility before training the CNN."
            )
        logger.warning("TensorFlow GPU not found; CNN training will use the CPU.")
        return

    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    logger.info("TensorFlow GPU devices: %s", [gpu.name for gpu in gpus])


def _save_eval_plots(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    title_prefix: str,
    file_prefix: str,
) -> None:
    """Save confusion matrix and ROC curve plots into ``Config.PLOTS_DIR``."""
    Config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=("Real", "Fake"),
        yticklabels=("Real", "Fake"),
        ax=ax,
    )
    ax.set(title=f"{title_prefix} Confusion Matrix", xlabel="Predicted", ylabel="Actual")
    fig.savefig(
        Config.PLOTS_DIR / f"{file_prefix}_confusion_matrix.png",
        dpi=Config.PLOT_DPI,
        bbox_inches="tight",
    )
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot(fpr, tpr, label=f"AUC = {auc(fpr, tpr):.3f}")
    ax.plot((0.0, 1.0), (0.0, 1.0), linestyle="--", color="gray")
    ax.set(title=f"{title_prefix} ROC Curve", xlabel="FPR", ylabel="TPR")
    ax.legend(loc="lower right")
    fig.savefig(
        Config.PLOTS_DIR / f"{file_prefix}_roc_curve.png",
        dpi=Config.PLOT_DPI,
        bbox_inches="tight",
    )
    plt.close(fig)


def _select_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Select the threshold maximizing balanced accuracy on validation data."""
    best_thr = 0.5
    best_bal = -1.0
    for thr in np.linspace(0.1, 0.9, 81):
        bal = balanced_accuracy_score(y_true, (y_prob >= thr).astype(int))
        if bal > best_bal:
            best_bal = bal
            best_thr = float(thr)
    return best_thr


def _compute_metrics(
    model_label: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute binary classification metrics on held-out test predictions."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "model": model_label,
        "n_test": int(len(y_true)),
        "threshold": threshold,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def finetune_vit(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    epochs: int,
    batch_size: int,
    lr: float,
) -> dict[str, Any]:
    """Fine-tune Hugging Face ViT v7 locally and export v8."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Fine-tuning ViT on device: %s", device)

    base_dir = Config.HUGGINGFACE_FINETUNED_MODEL_DIR
    out_dir = Config.ARTIFACTS_DIR / "cifake" / "ai_vs_real_artifact_v8" / "huggingface_vit"
    out_dir.mkdir(parents=True, exist_ok=True)

    processor = AutoImageProcessor.from_pretrained(str(base_dir))
    model = AutoModelForImageClassification.from_pretrained(str(base_dir)).to(device)

    def _collate(batch: list[tuple[Image.Image, int]]) -> dict[str, torch.Tensor]:
        images, labels = zip(*batch)
        inputs = processor(images=list(images), return_tensors="pt")
        inputs["labels"] = torch.tensor(labels, dtype=torch.long)
        return inputs

    use_cuda = device.type == "cuda"
    loader_kwargs: dict[str, Any] = (
        {"num_workers": 4, "pin_memory": True} if use_cuda else {}
    )
    train_loader = DataLoader(
        _LocalImageDataset(train_df, augment=True),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=_collate,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        _LocalImageDataset(val_df),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_collate,
        **loader_kwargs,
    )
    test_loader = DataLoader(
        _LocalImageDataset(test_df),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_collate,
        **loader_kwargs,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(1, len(train_loader) * epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    def _eval(loader: DataLoader) -> tuple[np.ndarray, np.ndarray, float]:
        model.eval()
        probs: list[float] = []
        labels: list[int] = []
        total_loss = 0.0
        with torch.no_grad():
            for batch in loader:
                lbl = batch.pop("labels").to(device, non_blocking=use_cuda)
                batch = {k: v.to(device, non_blocking=use_cuda) for k, v in batch.items()}
                with torch.amp.autocast("cuda", enabled=use_cuda):
                    out = model(**batch)
                    loss = criterion(out.logits, lbl)
                total_loss += float(loss.item()) * lbl.size(0)
                probs.extend(torch.softmax(out.logits, dim=-1)[:, 1].cpu().numpy().tolist())
                labels.extend(lbl.cpu().numpy().tolist())
        return np.array(labels), np.array(probs), total_loss / max(1, len(labels))

    best_val_acc = -1.0
    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            lbl = batch.pop("labels").to(device, non_blocking=use_cuda)
            batch = {k: v.to(device, non_blocking=use_cuda) for k, v in batch.items()}
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_cuda):
                out = model(**batch)
                loss = criterion(out.logits, lbl)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += float(loss.item()) * lbl.size(0)

        train_loss = running_loss / max(1, len(train_df))
        val_y, val_p, val_loss = _eval(val_loader)
        val_acc = float(accuracy_score(val_y, (val_p >= 0.5).astype(int)))
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
            }
        )
        logger.info(
            "ViT Epoch %d/%d: train_loss=%.4f val_loss=%.4f val_acc=%.4f",
            epoch,
            epochs,
            train_loss,
            val_loss,
            val_acc,
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            model.save_pretrained(str(out_dir))
            processor.save_pretrained(str(out_dir))

    model = AutoModelForImageClassification.from_pretrained(str(out_dir)).to(device)
    val_y, val_p, _ = _eval(val_loader)
    best_thr = _select_best_threshold(val_y, val_p)
    test_y, test_p, _ = _eval(test_loader)

    metrics = _compute_metrics("Fine-tuned Hugging Face ViT (v8)", test_y, test_p, best_thr)
    _save_eval_plots(test_y, test_p, best_thr, "ViT v8", "vit_v8")
    Config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (Config.REPORTS_DIR / "vit_v8_metrics.json").write_text(
        json.dumps({"metrics": metrics, "history": history}, indent=2),
        encoding="utf-8",
    )
    logger.info("ViT v8 test accuracy: %.4f (threshold=%.4f)", metrics["accuracy"], best_thr)
    return metrics


def finetune_cnn(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    epochs: int,
    batch_size: int,
    lr: float,
) -> dict[str, Any]:
    """Fine-tune CASIA + IMD2020 Custom CNN v2 locally and export v3."""
    tf.keras.backend.clear_session()
    base_model_path = Config.MODEL_PATH_MANIPULATION_CNN
    if not base_model_path.exists():
        base_model_path = Config.MODEL_PATH_MANIPULATION_CNN_V2
    if not base_model_path.exists():
        raise FileNotFoundError(
            "CNN checkpoint not found at either configured path: "
            f"{Config.MODEL_PATH_MANIPULATION_CNN} or "
            f"{Config.MODEL_PATH_MANIPULATION_CNN_V2}"
        )
    model = tf.keras.models.load_model(str(base_model_path))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    def _make_ds(
        frame: pd.DataFrame,
        shuffle: bool = False,
        augment: bool = False,
    ) -> tf.data.Dataset:
        paths = frame["filepath"].tolist()
        labels = frame["label"].astype(np.float32).tolist()
        ds = tf.data.Dataset.from_tensor_slices((paths, labels))
        if shuffle:
            ds = ds.shuffle(len(paths), seed=Config.RANDOM_SEED)

        def _load(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
            raw = tf.io.read_file(path)
            img = tf.image.decode_image(raw, channels=3, expand_animations=False)
            img = tf.image.resize(img, list(Config.MANIPULATION_TARGET_SIZE), method="bilinear")
            img = tf.cast(img, tf.float32) / Config.PIXEL_VALUE_MAX
            if augment:
                img = tf.image.random_flip_left_right(img, seed=Config.RANDOM_SEED)
                img = tf.image.random_contrast(img, 0.9, 1.1, seed=Config.RANDOM_SEED)
            return img, label

        return ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(
            tf.data.AUTOTUNE
        )

    train_ds = _make_ds(train_df, shuffle=True, augment=True)
    val_ds = _make_ds(val_df)
    test_ds = _make_ds(test_df)

    out_dir = Config.ARTIFACTS_DIR / "manipulation" / "casia_cnn_v3"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "casia_manipulation_cnn_v3.keras"

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(out_path), monitor="val_accuracy", save_best_only=True, mode="max"
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6
        ),
    ]

    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)

    best_model = tf.keras.models.load_model(str(out_path))
    val_p = best_model.predict(val_ds).reshape(-1)
    val_y = val_df["label"].to_numpy()
    best_thr = _select_best_threshold(val_y, val_p)

    test_p = best_model.predict(test_ds).reshape(-1)
    test_y = test_df["label"].to_numpy()
    metrics = _compute_metrics("CASIA + IMD2020 Custom CNN (v3)", test_y, test_p, best_thr)
    _save_eval_plots(test_y, test_p, best_thr, "CNN v3", "cnn_v3")
    Config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (Config.REPORTS_DIR / "cnn_v3_metrics.json").write_text(
        json.dumps({"metrics": metrics, "history": history.history}, indent=2),
        encoding="utf-8",
    )
    logger.info("CNN v3 test accuracy: %.4f (threshold=%.4f)", metrics["accuracy"], best_thr)
    return metrics


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for local fine-tuning."""
    parser = argparse.ArgumentParser(description="Fine-tune ViT v7 and CNN v2 locally.")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("vit", "cnn"),
        default=["cnn", "vit"],
        help="Which models to fine-tune (default: cnn vit).",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=None,
        help="Optional cap per class for faster runs (e.g. 2000).",
    )
    parser.add_argument(
        "--require-gpu",
        action="store_true",
        help="Fail before training if either selected model cannot use a GPU.",
    )
    parser.add_argument("--vit-epochs", type=int, default=3, help="ViT epochs (default: 3).")
    parser.add_argument("--cnn-epochs", type=int, default=10, help="CNN epochs (default: 10).")
    parser.add_argument("--batch-size", type=int, default=Config.BATCH_SIZE, help="Batch size.")
    parser.add_argument("--vit-lr", type=float, default=2e-5, help="ViT learning rate.")
    parser.add_argument("--cnn-lr", type=float, default=5e-5, help="CNN learning rate.")
    return parser.parse_args()


def _resolve_datasets_dir() -> Path:
    """Resolve the directory holding local dataset and base-model ZIPs."""
    singular = Config.ARTIFACTS_DIR / "dataset"
    plural = Config.ARTIFACTS_DIR / "datasets"
    expected = (
        "archive (4).zip",
        "archive (5).zip",
        "archive (4)",
        "archive (5)",
        "ai_vs_real_vit_artifact_v7.zip",
        "casia_cnn_v2.zip",
    )
    if singular.exists() and any((singular / name).exists() for name in expected):
        return singular
    if plural.exists():
        return plural
    return singular


def prepare_inputs_from_zips(datasets_dir: Optional[Path] = None) -> Path:
    """Extract dataset and base-model ZIPs from ``artifacts/datasets/`` or ``dataset/``."""
    resolved_dir = datasets_dir or _resolve_datasets_dir()
    extractions = (
        (resolved_dir / "archive (4).zip", resolved_dir / "archive (4)"),
        (resolved_dir / "archive (5).zip", resolved_dir / "archive (5)"),
    )
    for zip_path, dest_dir in extractions:
        if zip_path.exists() and not dest_dir.exists():
            logger.info("Extracting %s -> %s", zip_path.name, dest_dir)
            dest_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(dest_dir)

    vit_zip = resolved_dir / "ai_vs_real_vit_artifact_v7.zip"
    vit_has_weights = (
        (Config.HUGGINGFACE_FINETUNED_MODEL_DIR / "model.safetensors").exists()
        or (Config.HUGGINGFACE_FINETUNED_MODEL_DIR / "pytorch_model.bin").exists()
    )
    if vit_zip.exists() and (
        not Config.HUGGINGFACE_FINETUNED_MODEL_DIR.exists() or not vit_has_weights
    ):
        logger.info("Extracting ViT v7 weights from ZIP...")
        Config.HUGGINGFACE_FINETUNED_MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(vit_zip, "r") as zf:
            zf.extractall(Config.HUGGINGFACE_FINETUNED_MODEL_DIR.parent)

    cnn_zip = resolved_dir / "casia_cnn_v2.zip"
    if cnn_zip.exists() and not Config.MODEL_PATH_MANIPULATION_CNN_V2.exists():
        logger.info("Extracting CNN v2 weights from ZIP...")
        Config.MANIPULATION_MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(cnn_zip, "r") as zf:
            zf.extractall(Config.MANIPULATION_MODEL_DIR.parent)
    return resolved_dir


def main() -> None:
    """Run local dataset preparation and selected model fine-tuning."""
    args = parse_args()
    if args.require_gpu and "vit" in args.models and not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot see a CUDA GPU; ViT training cannot use the GPU.")
    if "cnn" in args.models:
        _configure_tensorflow_gpu(require_gpu=args.require_gpu)
    Config.init_app()
    datasets_dir = prepare_inputs_from_zips()
    roots = [
        datasets_dir / "archive (4)",
        datasets_dir / "archive (5)",
    ]
    train_df, val_df, test_df = collect_and_split_dataset(
        roots, max_per_class=args.max_per_class, seed=Config.RANDOM_SEED
    )

    if "cnn" in args.models:
        finetune_cnn(
            train_df,
            val_df,
            test_df,
            epochs=args.cnn_epochs,
            batch_size=args.batch_size,
            lr=args.cnn_lr,
        )
    if "vit" in args.models:
        finetune_vit(
            train_df,
            val_df,
            test_df,
            epochs=args.vit_epochs,
            batch_size=args.batch_size,
            lr=args.vit_lr,
        )


if __name__ == "__main__":
    main()
