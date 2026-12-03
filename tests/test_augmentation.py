"""Unit tests for forensic-safe data augmentation utilities."""

from __future__ import annotations

import numpy as np
import pytest

from config import Config
from src.data.augmentation import augment_image_tensor, build_augmentation_pipeline


def test_build_augmentation_pipeline_validates_factors() -> None:
    """Reject out-of-range augmentation factors."""
    with pytest.raises(ValueError, match="rotation_factor"):
        build_augmentation_pipeline(rotation_factor=1.5)

    with pytest.raises(ValueError, match="contrast_factor"):
        build_augmentation_pipeline(contrast_factor=-0.1)


def test_augment_image_tensor_preserves_3d_and_4d_shapes() -> None:
    """Augmenting 3D and 4D tensors preserves shape and returns float32."""
    pipeline = build_augmentation_pipeline(seed=Config.RANDOM_SEED)

    single = np.full((64, 64, 3), 0.5, dtype=np.float32)
    out_single = augment_image_tensor(single, pipeline=pipeline)
    assert out_single.shape == single.shape
    assert out_single.dtype == np.float32
    assert np.isfinite(out_single).all()

    batch = np.full((4, 64, 64, 3), 0.25, dtype=np.float32)
    out_batch = augment_image_tensor(batch, pipeline=pipeline)
    assert out_batch.shape == batch.shape
    assert out_batch.dtype == np.float32
    assert np.isfinite(out_batch).all()


def test_augment_image_tensor_rejects_invalid_rank() -> None:
    """Reject 2D or empty arrays."""
    with pytest.raises(ValueError, match="3D or 4D"):
        augment_image_tensor(np.zeros((64, 64), dtype=np.float32))

    with pytest.raises(ValueError, match="3D or 4D"):
        augment_image_tensor(np.zeros((0, 64, 64, 3), dtype=np.float32))
