"""Local FastAPI service for the saved MYOVISION AI research classifier."""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from src.demo.predictor import (
    RUN_DIR,
    load_demo_model,
    open_uploaded_image,
    predict_image,
)


logger = logging.getLogger("myovision.api")
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
ALLOWED_MIME_TYPES = {"image/jpeg", "image/png"}
ROOT = Path(__file__).resolve().parents[1]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model_error = None
    if getattr(app.state, "model", None) is None or getattr(app.state, "device", None) is None:
        initialize_model(app)
    yield
    app.state.model = None
    app.state.device = None


app = FastAPI(
    title="MYOVISION AI API",
    description="Local research demonstration API for exploratory retinal image classification.",
    version="1.0.0",
    lifespan=lifespan,
)
frontend_origin = os.environ.get("MYOVISION_FRONTEND_ORIGIN", "http://localhost:5173")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[frontend_origin],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


def initialize_model(target_app: FastAPI = app) -> None:
    """Load the saved model once and expose a path-free failure status."""
    try:
        model, device = load_demo_model()
        target_app.state.model = model
        target_app.state.device = device
        target_app.state.model_error = None
        logger.info("MYOVISION inference model ready on %s", device.type)
    except Exception as exc:  # Keep health/API available to report a clear readiness state.
        target_app.state.model_error = type(exc).__name__
        logger.exception("MYOVISION model initialization failed (%s)", type(exc).__name__)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_content_type(content_type: str) -> str:
    """Accept only JPEG/PNG request content types and return the normalized MIME."""
    normalized = content_type.split(";", maxsplit=1)[0].strip().lower()
    if normalized not in ALLOWED_MIME_TYPES:
        raise HTTPException(status_code=415, detail="Send a JPG, JPEG, or PNG image with its image MIME type.")
    return normalized


def validate_payload_size(payload: bytes, content_length: str | None = None) -> None:
    if content_length:
        try:
            if int(content_length) > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="Image exceeds the 10 MB upload limit.")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid Content-Length header.") from exc
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 10 MB upload limit.")
    if not payload:
        raise HTTPException(status_code=422, detail="The uploaded image is empty.")


def predict_payload(payload: bytes, content_type: str, model: torch.nn.Module,
                    device: torch.device) -> dict[str, Any]:
    mime = validate_content_type(content_type)
    validate_payload_size(payload)
    try:
        image = open_uploaded_image(payload, max_pixels=MAX_IMAGE_PIXELS, expected_mime=mime)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    try:
        return predict_image(image, model, device)
    finally:
        image.close()


@app.get("/api/health")
def health() -> dict[str, str | bool | None]:
    model_ready = getattr(app.state, "model", None) is not None
    device = getattr(app.state, "device", None)
    return {
        "status": "ready" if model_ready else "degraded",
        "model_loaded": model_ready,
        "device": device.type if device is not None else None,
        "model_error": getattr(app.state, "model_error", None),
    }


@app.get("/api/model-info")
def model_info() -> dict[str, Any]:
    try:
        run = _read_json(RUN_DIR / "run_configuration.json")
        metrics = _read_json(RUN_DIR / "test_metrics.json")
        training_record = _read_json(ROOT / Path(run["training_run"]) / "configuration.json")
        training = training_record["training_config"]
        split = run["split"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.error("Saved experiment metadata is unavailable (%s)", type(exc).__name__)
        raise HTTPException(status_code=503, detail="Saved experiment information is unavailable.") from exc

    return {
        "model_name": "EfficientNetB0",
        "model_status": "ready" if getattr(app.state, "model", None) is not None else "unavailable",
        "architecture": {
            "backbone": "EfficientNetB0",
            "weights": run["model_config"].get("pretrained_weights"),
            "input": "224×224 RGB",
            "head": "128-unit ReLU; dropout 0.5 and 0.3; sigmoid output",
        },
        "evaluation_preprocessing": training["validation_transforms"],
        "class_mapping": {"0": "Myopia", "1": "Normal"},
        "labels_status": "provisional_unverified_folder_derived_labels",
        "patient_independence": "unknown_patient_ids_unavailable",
        "training": {
            "initial_stage": training["initial_stage"],
            "fine_tune_stage": training["fine_tune_stage"],
            "optimizer": training["optimizer"]["name"],
            "loss": training["loss"],
            "best_validation_stage": training_record["best_validation_stage"],
            "best_validation_epoch": training_record["best_validation_epoch"],
            "best_validation_value": training_record["best_validation_value"],
        },
        "dataset": {
            "image_count": split["source_rows"],
            "class_counts": {
                class_name: sum(
                    int(details["class_rows"][str(class_index)])
                    for details in split["partitions"].values()
                )
                for class_index, class_name in ((0, "Myopia"), (1, "Normal"))
            },
            "exact_duplicate_groups": 8795,
            "split_counts": {
                name: details["rows"] for name, details in split["partitions"].items()
            },
        },
        "test_metrics": metrics,
        "results_status": "exploratory_not_clinically_validated",
    }


@app.post(
    "/api/predict",
    summary="Classify one JPEG or PNG image",
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "image/jpeg": {"schema": {"type": "string", "format": "binary"}},
                "image/png": {"schema": {"type": "string", "format": "binary"}},
            },
        },
    },
)
async def predict(request: Request) -> dict[str, Any]:
    model = getattr(app.state, "model", None)
    device = getattr(app.state, "device", None)
    if model is None or device is None:
        raise HTTPException(status_code=503, detail="The saved model is not ready. Check /api/health.")
    content_type = validate_content_type(request.headers.get("content-type", ""))
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="Image exceeds the 10 MB upload limit.")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid Content-Length header.") from exc

    # Stream in bounded chunks into memory; no upload file is created on disk.
    chunks: list[bytes] = []
    total_bytes = 0
    async for chunk in request.stream():
        total_bytes += len(chunk)
        if total_bytes > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Image exceeds the 10 MB upload limit.")
        chunks.append(chunk)
    payload = b"".join(chunks)
    prediction = predict_payload(payload, content_type, model, device)
    return {
        "predicted_class": prediction["class_name"],
        "class_index": prediction["class_index"],
        "confidence": prediction["confidence"],
        "probability_normal": prediction["probability_normal"],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": "EfficientNetB0",
        "device": device.type,
        "label_status": "provisional_unverified_folder_derived_label",
        "disclaimer": "Experimental AI research demonstration; not a medical diagnosis.",
    }
