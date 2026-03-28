"""Shared preprocessing utilities for CIFAR-10 training and inference."""

from __future__ import annotations

import numpy as np


def preprocess_images(images: np.ndarray) -> np.ndarray:
    """Flatten image batches and normalize pixel values to [0, 1].

    Expected shape: (batch_size, height, width, channels).
    For CIFAR-10, that is usually (N, 32, 32, 3).
    """
    if images.ndim != 4:
        raise ValueError(
            "Expected a 4D image batch with shape (N, H, W, C). "
            f"Got shape: {images.shape}"
        )

    # CIFAR-10 images are 32x32x3. This creates 3072 features per image.
    flattened = images.reshape(images.shape[0], -1).astype(np.float32)
    # Scale from [0, 255] to [0, 1].
    normalized = flattened / 255.0
    return normalized
