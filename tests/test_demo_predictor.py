from __future__ import annotations

import io

import pytest
import torch
from PIL import Image

from src.demo.predictor import (
    confusion_matrix_table,
    load_evaluation_transform,
    open_uploaded_image,
    predict_image,
)


class FixedProbabilityModel(torch.nn.Module):
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        assert tuple(images.shape) == (1, 3, 224, 224)
        return torch.tensor([0.8], device=images.device)


def test_evaluation_transform_matches_configured_size_and_normalization() -> None:
    image = Image.new("RGB", (48, 32), (128, 128, 128))
    tensor = load_evaluation_transform()(image)
    assert tuple(tensor.shape) == (3, 224, 224)
    expected_red = (128 / 255 - 0.485) / 0.229
    assert tensor[0, 112, 112].item() == pytest.approx(expected_red, abs=1e-5)


def test_prediction_maps_saved_class_convention_and_confidence() -> None:
    result = predict_image(Image.new("RGB", (224, 224)), FixedProbabilityModel(), torch.device("cpu"))
    assert result["class_name"] == "Normal"
    assert result["class_index"] == 1
    assert result["confidence"] == pytest.approx(0.8)


def test_upload_decoder_accepts_image_and_rejects_invalid_bytes() -> None:
    stream = io.BytesIO()
    Image.new("RGB", (10, 10), "green").save(stream, format="PNG")
    decoded = open_uploaded_image(stream.getvalue())
    assert decoded.mode == "RGB"
    assert decoded.size == (10, 10)
    with pytest.raises(ValueError, match="could not be decoded"):
        open_uploaded_image(b"not an image")

    with pytest.raises(ValueError, match="MIME type does not match"):
        open_uploaded_image(stream.getvalue(), expected_mime="image/jpeg")


def test_confusion_matrix_is_rendered_with_actual_rows_and_predicted_columns() -> None:
    assert confusion_matrix_table([[6327, 2], [4, 6146]]) == [
        {"Actual category": "Myopia (0)", "Predicted Myopia (0)": 6327,
         "Predicted Normal (1)": 2},
        {"Actual category": "Normal (1)", "Predicted Myopia (0)": 4,
         "Predicted Normal (1)": 6146},
    ]
