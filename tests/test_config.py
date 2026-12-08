import json
from pathlib import Path

import pytest

from src.config import load_config

def test_data_config_points_to_dataset() -> None:
    config = load_config(Path("configs/data.json"))
    assert config == {
        "dataset_root": "archive/IMAGES",
        "image_extensions": [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"],
        "metadata_extensions": [".csv", ".tsv", ".xlsx", ".xls", ".json", ".xml"],
        "reports_dir": "reports",
        "progress_every": 1000,
        "hash_duplicates": True,
    }

def test_future_configs_preserve_values() -> None:
    assert load_config(Path("configs/model.json")) == {
        "model_name": "efficientnet_b0",
        "input_channels": 3,
        "num_classes": 1,
        "pretrained": True,
        "pretrained_weights": "IMAGENET1K_V1",
        "head_hidden_units": 128,
        "head_dropout_before_dense": 0.5,
        "head_dropout_after_dense": 0.3,
        "output_activation": "sigmoid",
    }
    training = load_config(Path("configs/training.json"))
    assert training["seed"] == 42
    assert training["allow_unverified_folder_labels"] is False
    assert training["class_mapping"] == {"Myopia_images": 0, "Normal_images": 1}
    assert training["initial_stage"] == {"learning_rate": 0.001, "max_epochs": 20, "freeze_backbone": True}
    assert training["fine_tune_stage"] == {
        "learning_rate": 0.00001, "max_epochs": 10, "unfreeze_last_blocks": 2,
    }

def test_invalid_json_is_reported(tmp_path: Path) -> None:
    config_path = tmp_path / "invalid.json"
    config_path.write_text('{"dataset_root": ', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        load_config(config_path)

def test_missing_config_is_reported(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.json")

def test_report_generation_on_temporary_dataset(tmp_path: Path) -> None:
    from PIL import Image
    from src.audit.runner import run_audit
    data = tmp_path / "data"; data.mkdir()
    Image.new("RGB", (4, 3), "red").save(data / "one.png")
    report = run_audit(data, tmp_path / "reports", hash_duplicates=True)
    assert report["images"]["images_checked"] == 1
    assert (tmp_path / "reports" / "dataset_audit.json").is_file()
    assert (tmp_path / "reports" / "image_manifest.csv").is_file()
    assert (tmp_path / "reports" / "duplicate_analysis.md").is_file()
