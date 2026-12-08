"""Inference using the saved validation-selected EfficientNetB0 checkpoint."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image, UnidentifiedImageError

from src.data.transforms import build_image_transform
from src.models.efficientnet_b0 import build_efficientnet_b0


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = REPOSITORY_ROOT / "artifacts" / "runs" / "experiment-20261024T105610.748882Z"
CHECKPOINT_PATH = RUN_DIR / "checkpoints" / "run-20261024T105716.166601Z" / "efficientnet_b0_best_validation.pt"
MODEL_CONFIG_PATH = REPOSITORY_ROOT / "configs" / "model.json"
TRAINING_CONFIG_PATH = REPOSITORY_ROOT / "configs" / "training.json"


def load_demo_model(device: torch.device | None = None) -> tuple[torch.nn.Module, torch.device]:
    """Load the existing fine-tuned checkpoint without downloading weights."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Saved model checkpoint was not found: {CHECKPOINT_PATH}")
    model_config = json.loads(MODEL_CONFIG_PATH.read_text(encoding="utf-8"))
    training_config = json.loads(TRAINING_CONFIG_PATH.read_text(encoding="utf-8"))
    expected_mapping = {"Myopia_images": 0, "Normal_images": 1}
    if training_config.get("class_mapping") != expected_mapping:
        raise ValueError("Saved training class mapping does not match the demo's Myopia/Normal convention")
    if int(training_config.get("positive_class_index", -1)) != 1:
        raise ValueError("Saved training configuration does not define Normal as class 1")
    model_config["pretrained"] = False  # Saved checkpoint supplies all model parameters.
    model = build_efficientnet_b0(model_config, allow_weight_download=False)
    payload = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    state = payload.get("model_state_dict") if isinstance(payload, dict) else None
    if not isinstance(state, dict):
        raise ValueError("Checkpoint does not contain a model_state_dict")
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, device


def load_evaluation_transform() -> Any:
    """Return the deterministic transform recorded for validation/test inference."""
    config = json.loads(TRAINING_CONFIG_PATH.read_text(encoding="utf-8"))
    return build_image_transform(config["validation_transforms"])


def predict_image(image: Image.Image, model: torch.nn.Module, device: torch.device) -> dict[str, float | int | str]:
    """Predict from an image using the saved evaluation transform and threshold."""
    if not isinstance(image, Image.Image):
        raise TypeError("Expected a PIL image")
    rgb = image.convert("RGB")
    tensor = load_evaluation_transform()(rgb).unsqueeze(0).to(device)
    with torch.inference_mode():
        probability_normal = float(model(tensor).reshape(-1)[0].detach().cpu())
    training = json.loads(TRAINING_CONFIG_PATH.read_text(encoding="utf-8"))
    threshold = float(training["probability_threshold"])
    predicted_index = 1 if probability_normal >= threshold else 0
    return {
        "class_index": predicted_index,
        "class_name": "Normal" if predicted_index == 1 else "Myopia",
        "confidence": probability_normal if predicted_index == 1 else 1.0 - probability_normal,
        "probability_normal": probability_normal,
    }


def open_uploaded_image(
    data: bytes,
    *,
    max_pixels: int = 25_000_000,
    expected_mime: str | None = None,
) -> Image.Image:
    """Safely decode supported fundus-image bytes without persisting the upload."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in {"JPEG", "PNG"}:
                raise ValueError("Only JPEG and PNG image content is supported.")
            expected_format = {"image/jpeg": "JPEG", "image/png": "PNG"}.get(expected_mime or "")
            if expected_format is not None and image.format != expected_format:
                raise ValueError("Image MIME type does not match the file content.")
            width, height = image.size
            if width <= 0 or height <= 0 or width * height > max_pixels:
                raise ValueError(f"Image dimensions exceed the supported limit ({max_pixels:,} pixels).")
            image.load()
            return image.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        if isinstance(exc, ValueError) and str(exc).startswith(("Only JPEG", "Image MIME", "Image dimensions")):
            raise
        raise ValueError("This file could not be decoded as a valid JPG, JPEG, or PNG image.") from exc


def confusion_matrix_table(matrix: list[list[int]]) -> list[dict[str, int | str]]:
    """Format [[TN, FP], [FN, TP]] as rows by actual and columns by predicted class."""
    if len(matrix) != 2 or any(len(row) != 2 for row in matrix):
        raise ValueError("Binary confusion matrix must be 2×2")
    return [
        {"Actual category": "Myopia (0)", "Predicted Myopia (0)": int(matrix[0][0]),
         "Predicted Normal (1)": int(matrix[0][1])},
        {"Actual category": "Normal (1)", "Predicted Myopia (0)": int(matrix[1][0]),
         "Predicted Normal (1)": int(matrix[1][1])},
    ]

