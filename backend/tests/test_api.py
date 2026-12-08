from __future__ import annotations

import io
from pathlib import Path

import pytest
import torch
from fastapi import HTTPException
from PIL import Image

from backend import main
from src.demo.predictor import open_uploaded_image, predict_image


ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "archive" / "IMAGES" / "Myopia_images" / "myopia1.png"


class FixedProbabilityModel(torch.nn.Module):
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return torch.full((images.shape[0],), 0.1, dtype=torch.float32, device=images.device)


@pytest.fixture(scope="module", autouse=True)
def loaded_model():
    model, device = FixedProbabilityModel(), torch.device("cpu")
    main.app.state.model = model
    main.app.state.device = device
    yield model, device
    main.app.state.model = None
    main.app.state.device = None


def png_bytes() -> bytes:
    stream = io.BytesIO()
    Image.new("RGB", (224, 224), (82, 124, 151)).save(stream, format="PNG")
    return stream.getvalue()


def post_image(name: str, payload: bytes, mime: str):
    del name  # Filename is intentionally not sent to or stored by the backend.
    return main.predict_payload(payload, mime, main.app.state.model, main.app.state.device)


def test_startup_model_loader_is_called_once_and_health_is_ready(monkeypatch, loaded_model) -> None:
    model, device = loaded_model
    calls = []

    def fake_loader():
        calls.append(True)
        return model, device

    monkeypatch.setattr(main, "load_demo_model", fake_loader)
    main.app.state.model = None
    main.app.state.device = None
    main.initialize_model()
    assert len(calls) == 1
    assert main.app.state.model is model
    response = main.health()
    assert response["model_loaded"] is True
    assert response["device"] == "cpu"


def test_model_info_uses_saved_metrics_without_local_paths() -> None:
    payload = main.model_info()
    assert payload["model_name"] == "EfficientNetB0"
    assert payload["test_metrics"]["confusion_matrix"] == [[6327, 2], [4, 6146]]
    assert payload["test_metrics"]["accuracy"] == pytest.approx(0.9995191922429681)
    assert payload["labels_status"] == "provisional_unverified_folder_derived_labels"
    assert "C:\\" not in str(payload)
    assert "C:\\Users\\" not in str(payload)


def test_predict_endpoint_matches_existing_python_prediction(loaded_model) -> None:
    image_bytes = SAMPLE.read_bytes()
    reference_image = open_uploaded_image(image_bytes)
    reference = predict_image(reference_image, loaded_model[0], loaded_model[1])
    reference_image.close()

    payload = post_image(SAMPLE.name, image_bytes, "image/png")
    assert payload["class_name"] == reference["class_name"] == "Myopia"
    assert payload["class_index"] == reference["class_index"] == 0
    assert payload["confidence"] == pytest.approx(reference["confidence"], abs=1e-8)
    assert payload["probability_normal"] == pytest.approx(reference["probability_normal"], abs=1e-8)


def test_predict_rejects_unsupported_extension_and_mime() -> None:
    with pytest.raises(HTTPException) as unsupported:
        post_image("retina.gif", b"data", "image/gif")
    assert unsupported.value.status_code == 415

    with pytest.raises(HTTPException) as bad_mime:
        post_image("retina.png", png_bytes(), "application/octet-stream")
    assert bad_mime.value.status_code == 415


def test_predict_rejects_invalid_image_and_oversized_dimensions(monkeypatch) -> None:
    with pytest.raises(HTTPException) as unreadable:
        post_image("retina.png", b"not an image", "image/png")
    assert unreadable.value.status_code == 422

    monkeypatch.setattr(main, "MAX_IMAGE_PIXELS", 10)
    with pytest.raises(HTTPException) as too_large:
        post_image("retina.png", png_bytes(), "image/png")
    assert too_large.value.status_code == 422


def test_predict_enforces_upload_limit(monkeypatch) -> None:
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 12)
    with pytest.raises(HTTPException) as too_large:
        post_image("retina.png", png_bytes(), "image/png")
    assert too_large.value.status_code == 413


def test_cors_only_allows_configured_frontend_origin() -> None:
    middleware = next(item for item in main.app.user_middleware
                      if item.cls.__name__ == "CORSMiddleware")
    assert middleware.kwargs["allow_origins"] == ["http://localhost:5173"]
