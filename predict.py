"""Inference utilities for CIFAR-10 logistic regression model."""

from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from PIL import Image, UnidentifiedImageError

from preprocessing import preprocess_images


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "cifar10_logreg.joblib"
LABELS_PATH = MODELS_DIR / "label_names.json"


def load_artifacts() -> tuple[Any, list[str]]:
    """Load trained model and label names saved by train.py."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    if not LABELS_PATH.exists():
        raise FileNotFoundError(f"Label names file not found: {LABELS_PATH}")

    model = joblib.load(MODEL_PATH)
    with LABELS_PATH.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    label_names = payload.get("label_names")
    if not isinstance(label_names, list) or len(label_names) != 10:
        raise ValueError("Label names file is invalid. Expected 10 class names.")
    if not hasattr(model, "predict_proba"):
        raise ValueError("Loaded model does not support probability prediction.")

    return model, label_names


def preprocess_uploaded_image(file_bytes: bytes) -> np.ndarray:
    """Read uploaded bytes, convert to RGB, resize to 32x32, flatten and normalize."""
    if not file_bytes:
        raise ValueError("Uploaded file is empty.")

    try:
        image = Image.open(BytesIO(file_bytes))
    except UnidentifiedImageError as exc:
        raise ValueError("Uploaded file is not a valid image.") from exc
    except Exception as exc:
        raise ValueError("Could not read uploaded file as an image.") from exc

    # Ensure RGB channels, then match CIFAR-10 size.
    image_rgb = image.convert("RGB")
    resized_image = image_rgb.resize((32, 32))

    # Convert to float array with shape (1, 32, 32, 3), then apply shared preprocessing.
    image_batch = np.asarray(resized_image, dtype=np.float32)[None, ...]
    return preprocess_images(image_batch)


def predict_from_bytes(file_bytes: bytes) -> dict[str, Any]:
    """Run inference and return predicted class, full probabilities, and top-3 classes."""
    model, label_names = load_artifacts()
    features = preprocess_uploaded_image(file_bytes)

    # LogisticRegression outputs class probabilities with predict_proba.
    class_probabilities = model.predict_proba(features)[0]
    class_ids = model.classes_

    # Build a stable label -> probability mapping (for all 10 classes).
    probabilities: dict[str, float] = {name: 0.0 for name in label_names}
    for class_id, probability in zip(class_ids, class_probabilities):
        class_index = int(class_id)
        if class_index < 0 or class_index >= len(label_names):
            raise ValueError(f"Unexpected class index from model: {class_index}")
        class_name = label_names[class_index]
        probabilities[class_name] = float(probability)

    # Predicted class is the one with highest probability.
    top_index = int(np.argmax(class_probabilities))
    predicted_class = label_names[int(class_ids[top_index])]

    # Top-3 classes sorted by probability.
    ranked = sorted(
        probabilities.items(),
        key=lambda item: item[1],
        reverse=True,
    )
    top_3 = [
        {"class": class_name, "probability": probability}
        for class_name, probability in ranked[:3]
    ]

    return {
        "predicted_class": predicted_class,
        "probabilities": probabilities,
        "top_3": top_3,
    }
