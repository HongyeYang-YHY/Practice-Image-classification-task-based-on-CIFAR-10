"""Train a CIFAR-10 linear classifier (multinomial logistic regression).

This script:
1. Downloads/loads CIFAR-10.
2. Flattens images to 1D vectors.
3. Normalizes pixel values to [0, 1].
4. Trains multinomial logistic regression (true linear classifier).
5. Evaluates on the CIFAR-10 test set.
6. Saves model and label names for inference.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from preprocessing import preprocess_images
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from torchvision.datasets import CIFAR10


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "cifar10_logreg.joblib"
LABELS_PATH = MODELS_DIR / "label_names.json"


def load_cifar10() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Load CIFAR-10 train/test splits and class names."""
    # Download and load CIFAR-10 training split.
    train_dataset = CIFAR10(root=str(DATA_DIR), train=True, download=True)
    # Download and load CIFAR-10 test split.
    test_dataset = CIFAR10(root=str(DATA_DIR), train=False, download=True)

    # Convert image lists to NumPy arrays.
    train_images = np.asarray(train_dataset.data, dtype=np.float32)
    test_images = np.asarray(test_dataset.data, dtype=np.float32)
    train_labels = np.asarray(train_dataset.targets, dtype=np.int64)
    test_labels = np.asarray(test_dataset.targets, dtype=np.int64)
    class_names = list(train_dataset.classes)

    return train_images, train_labels, test_images, test_labels, class_names


def save_artifacts(model: LogisticRegression, class_names: list[str]) -> None:
    """Save the trained model and label names for inference."""
    if len(class_names) != 10:
        raise ValueError(f"Expected 10 CIFAR-10 class names, got {len(class_names)}.")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    with LABELS_PATH.open("w", encoding="utf-8") as f:
        json.dump({"label_names": class_names}, f, indent=2)

    print(f"Saved model to: {MODEL_PATH}")
    print(f"Saved labels to: {LABELS_PATH}")


def main() -> None:
    # Step 1: Load CIFAR-10.
    print("Loading CIFAR-10 dataset...")
    train_images, train_labels, test_images, test_labels, class_names = load_cifar10()

    # Step 2: Preprocess (flatten + normalize).
    print("Preprocessing images (flatten + normalize)...")
    train_features = preprocess_images(train_images)
    test_features = preprocess_images(test_images)

    # Step 3: Train multinomial logistic regression.
    print("Training multinomial logistic regression...")
    model = LogisticRegression(
        multi_class="multinomial",
        solver="saga",
        max_iter=200,
        verbose=1,
    )
    model.fit(train_features, train_labels)

    # Step 4: Evaluate on the official CIFAR-10 test set.
    print("Evaluating on CIFAR-10 test set...")
    predicted_labels = model.predict(test_features)
    test_accuracy = accuracy_score(test_labels, predicted_labels)
    print(f"Test accuracy: {test_accuracy:.4f}")

    # Step 5: Save model and labels for inference.
    save_artifacts(model, class_names)


if __name__ == "__main__":
    main()
