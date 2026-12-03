"""Forensic-safe data augmentation utilities for training image classifiers."""

from __future__ import annotations

from typing import Optional

import numpy as np
import tensorflow as tf

from config import Config
from src.utils.logger import get_logger

logger = get_logger(__name__)

_DEFAULT_ROTATION_FACTOR: float = 0.05
_DEFAULT_ZOOM_FACTOR: float = 0.05
_DEFAULT_CONTRAST_FACTOR: float = 0.1


def build_augmentation_pipeline(
    rotation_factor: float = _DEFAULT_ROTATION_FACTOR,
    zoom_factor: float = _DEFAULT_ZOOM_FACTOR,
    contrast_factor: float = _DEFAULT_CONTRAST_FACTOR,
    seed: Optional[int] = Config.RANDOM_SEED,
) -> tf.keras.Sequential:
    """Build a forensic-safe Keras data augmentation pipeline for training.

    Uses mild geometric and photometric transforms so low-level manipulation
    traces (edge discontinuities, compression boundaries) are not destroyed.

    Args:
        rotation_factor: Maximum rotation fraction of ``2 * pi``. Must be in ``[0, 1]``.
        zoom_factor: Maximum random zoom fraction. Must be in ``[0, 1]``.
        contrast_factor: Maximum random contrast adjustment fraction. Must be in ``[0, 1]``.
        seed: Random seed for reproducible augmentation layers.

    Returns:
        A ``tf.keras.Sequential`` model containing the augmentation layers.

    Raises:
        ValueError: If any augmentation factor is outside ``[0.0, 1.0]``.
    """
    for name, value in (
        ("rotation_factor", rotation_factor),
        ("zoom_factor", zoom_factor),
        ("contrast_factor", contrast_factor),
    ):
        if not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"{name} must be between 0.0 and 1.0, got {value}.")

    layers: list[tf.keras.layers.Layer] = [
        tf.keras.layers.RandomFlip("horizontal", seed=seed),
    ]
    if rotation_factor > 0.0:
        layers.append(
            tf.keras.layers.RandomRotation(
                rotation_factor,
                fill_mode="reflect",
                seed=seed,
            )
        )
    if zoom_factor > 0.0:
        layers.append(
            tf.keras.layers.RandomZoom(
                zoom_factor,
                fill_mode="reflect",
                seed=seed,
            )
        )
    if contrast_factor > 0.0:
        layers.append(tf.keras.layers.RandomContrast(contrast_factor, seed=seed))

    logger.debug("Built augmentation pipeline with %d layers.", len(layers))
    return tf.keras.Sequential(layers, name="forensic_augmentation")


def augment_image_tensor(
    tensor: np.ndarray,
    pipeline: Optional[tf.keras.Sequential] = None,
    seed: Optional[int] = Config.RANDOM_SEED,
) -> np.ndarray:
    """Apply training augmentation to a 3D image or 4D image batch tensor.

    Args:
        tensor: Input array of shape ``(H, W, C)`` or ``(N, H, W, C)``.
        pipeline: Optional pre-built augmentation pipeline. When omitted,
            ``build_augmentation_pipeline(seed=seed)`` is used.
        seed: Seed passed when building a default pipeline.

    Returns:
        Augmented ``np.float32`` array matching the input shape.

    Raises:
        ValueError: If ``tensor`` is empty or does not have 3 or 4 dimensions.
    """
    array = np.asarray(tensor, dtype=np.float32)
    if array.size == 0 or array.ndim not in (3, 4):
        raise ValueError(
            f"Expected a non-empty 3D or 4D image tensor, got shape {array.shape}."
        )

    active_pipeline = pipeline or build_augmentation_pipeline(seed=seed)
    was_single = array.ndim == 3
    batched = np.expand_dims(array, axis=0) if was_single else array
    augmented = active_pipeline(batched, training=True).numpy().astype(np.float32)
    return augmented[0] if was_single else augmented
