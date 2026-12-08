from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from src.audit.manifest import build_manifest
from src.data.classification import FolderLabelDataset
from src.data.dataset import ManifestImageDataset
from src.models.efficientnet_b0 import EfficientNetB0Classifier
from src.training.engine import (
    assert_three_manifest_hashes_disjoint,
    assert_manifest_hashes_disjoint,
    binary_metrics,
    evaluate,
    predict_with_details,
    seed_everything,
    train_one_epoch,
)
from src.data.transforms import build_image_transform
from scripts.train_classifier import make_pilot_indices
from src.data.splitting import create_three_way_splits


def _write_two_class_dataset(tmp_path: Path, *, duplicate_across: bool = False) -> tuple[Path, Path]:
    root = tmp_path / "images"
    (root / "Myopia_images").mkdir(parents=True)
    (root / "Normal_images").mkdir()
    Image.new("RGB", (12, 12), "red").save(root / "Myopia_images" / "m1.png")
    (root / "Myopia_images" / "m1_copy.png").write_bytes(
        (root / "Myopia_images" / "m1.png").read_bytes()
    )
    Image.new("RGB", (12, 12), "green").save(root / "Myopia_images" / "m2.png")
    Image.new("RGB", (12, 12), "blue").save(root / "Normal_images" / "n1.png")
    Image.new("RGB", (12, 12), "yellow").save(root / "Normal_images" / "n2.png")
    if duplicate_across:
        (root / "Normal_images" / "n2.png").write_bytes(
            (root / "Myopia_images" / "m2.png").read_bytes()
        )
    manifest = tmp_path / "image_manifest.csv"
    build_manifest(root, root.rglob("*.png"), manifest, tmp_path / "duplicate_groups.csv")
    return root, manifest


def _folder_dataset(root: Path, manifest: Path) -> FolderLabelDataset:
    base = ManifestImageDataset(root, manifest, include_provisional_folder_label=True)
    return FolderLabelDataset(base, {"Myopia_images": 0, "Normal_images": 1},
                              allow_unverified_folder_labels=True)


def test_folder_targets_require_unverified_label_opt_in(tmp_path: Path) -> None:
    root, manifest = _write_two_class_dataset(tmp_path)
    base = ManifestImageDataset(root, manifest, include_provisional_folder_label=True)
    with pytest.raises(ValueError, match="unverified"):
        FolderLabelDataset(base, {"Myopia_images": 0, "Normal_images": 1})
    dataset = _folder_dataset(root, manifest)
    sample = dataset[0]
    assert sample["target"].item() in (0, 1)
    assert sample["target_status"] == "unverified_dataset_folder_label"


def test_pilot_indices_are_deterministic_balanced_and_hash_disjoint(tmp_path: Path) -> None:
    root, manifest = _write_two_class_dataset(tmp_path)
    dataset = _folder_dataset(root, manifest)
    train, validation = make_pilot_indices(dataset, batch_size=2, seed=7)
    assert train == make_pilot_indices(dataset, batch_size=2, seed=7)[0]
    assert len(train) == len(validation) == 2
    base = dataset.dataset
    assert {base.records[i].sha256 for i in train}.isdisjoint(
        {base.records[i].sha256 for i in validation}
    )
    assert {dataset[i]["target"].item() for i in train} == {0.0, 1.0}
    assert {dataset[i]["target"].item() for i in validation} == {0.0, 1.0}
    with pytest.raises(ValueError, match="even integer"):
        make_pilot_indices(dataset, batch_size=3, seed=7)


def test_train_and_validation_manifests_reject_duplicate_hash_overlap(tmp_path: Path) -> None:
    root, manifest = _write_two_class_dataset(tmp_path)
    train = _folder_dataset(root, manifest)
    validation = _folder_dataset(root, manifest)
    with pytest.raises(ValueError, match="cross train/validation"):
        assert_manifest_hashes_disjoint(train, validation)


def test_three_way_split_keeps_exact_duplicate_groups_together(tmp_path: Path) -> None:
    manifest = tmp_path / "synthetic_manifest.csv"
    columns = ["relative_image_path", "sha256", "source_folder_name"]
    rows = []
    for folder in ("Myopia_images", "Normal_images"):
        for index in range(20):
            digest = f"{(index + (0 if folder == 'Myopia_images' else 100)):064x}"
            rows.append({"relative_image_path": f"{folder}/{index}.png", "sha256": digest,
                         "source_folder_name": folder})
            if index == 0:
                rows.append({"relative_image_path": f"{folder}/{index}_copy.png", "sha256": digest,
                             "source_folder_name": folder})
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        import csv
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    output = tmp_path / "partitions"
    result = create_three_way_splits(
        manifest, output, class_mapping={"Myopia_images": 0, "Normal_images": 1}, seed=42,
    )
    hash_sets = {}
    row_groups = {}
    for partition in ("train", "validation", "test"):
        with (output / f"{partition}.csv").open(newline="", encoding="utf-8") as stream:
            contents = list(csv.DictReader(stream))
        hash_sets[partition] = {row["sha256"] for row in contents}
        row_groups.update({row["relative_image_path"]: partition for row in contents})
        assert contents
    assert all(not (hash_sets[left] & hash_sets[right])
               for left, right in (("train", "validation"), ("train", "test"),
                                   ("validation", "test")))
    assert row_groups["Myopia_images/0.png"] == row_groups["Myopia_images/0_copy.png"]
    assert result["hash_disjoint"] is True
    assert set(result["partitions"]) == {"train", "validation", "test"}


def test_three_way_hash_guard_rejects_test_overlap() -> None:
    from types import SimpleNamespace

    def wrapped(digests: list[str]) -> FolderLabelDataset:
        base = ManifestImageDataset.__new__(ManifestImageDataset)
        base.records = [SimpleNamespace(sha256=digest, provisional_label="Myopia_images")
                        for digest in digests]
        return FolderLabelDataset(base, {"Myopia_images": 0, "Normal_images": 1},
                                  allow_unverified_folder_labels=True)

    train = wrapped(["a" * 64])
    validation = wrapped(["b" * 64])
    test = wrapped(["a" * 64])
    with pytest.raises(ValueError, match="train/test"):
        assert_three_manifest_hashes_disjoint(train, validation, test)


def test_final_test_evaluation_returns_exploratory_row_predictions() -> None:
    class TinyModel(nn.Module):
        def forward(self, images: torch.Tensor) -> torch.Tensor:
            return images.mean(dim=(1, 2, 3)).clamp(0.0, 1.0)

    loader = [{
        "image": torch.tensor([[[[0.0]]], [[[1.0]]]]),
        "target": torch.tensor([0.0, 1.0]),
        "relative_image_path": ["a.png", "b.png"],
        "sha256": ["a" * 64, "b" * 64],
    }]
    metrics, rows = predict_with_details(TinyModel(), loader, torch.device("cpu"))
    assert metrics["accuracy"] == 1.0
    assert metrics["support"] == {"class_0": 1, "class_1": 1}
    assert [row["relative_image_path"] for row in rows] == ["a.png", "b.png"]
    assert all(row["target_status"] == "unverified_dataset_folder_label" for row in rows)


def test_efficientnet_b0_head_and_freezing_configuration() -> None:
    model = EfficientNetB0Classifier(pretrained=False)
    model.eval()
    output = model(torch.rand(1, 3, 64, 64))
    assert output.shape == (1,)
    assert torch.all((output >= 0) & (output <= 1))
    linear_layers = [layer for layer in model.classifier if isinstance(layer, nn.Linear)]
    assert [layer.out_features for layer in linear_layers] == [128, 1]
    dropout = [layer.p for layer in model.classifier if isinstance(layer, nn.Dropout)]
    assert dropout == [0.5, 0.3]
    model.configure_initial_stage()
    assert all(not p.requires_grad for p in model.features.parameters())
    assert all(p.requires_grad for p in model.classifier.parameters())
    model.configure_fine_tuning(2)
    assert any(p.requires_grad for p in model.features[-1].parameters())
    assert all(p.requires_grad for p in model.classifier.parameters())


def test_metrics_and_one_batch_train_validation() -> None:
    result = binary_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.8, 0.9]))
    assert result["accuracy"] == 1.0
    assert result["precision"] == result["recall"] == result["f1"] == result["roc_auc"] == 1.0
    assert result["confusion_matrix"] == [[2, 0], [0, 2]]
    assert binary_metrics([0, 0], [0.1, 0.9])["roc_auc"] is None

    class TinyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(3, 1)

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            return torch.sigmoid(self.linear(images.mean(dim=(2, 3))).squeeze(1))

    model = TinyModel()
    images = torch.rand(4, 3, 4, 4)
    targets = torch.tensor([0.0, 1.0, 0.0, 1.0])
    loader = [{"image": images, "target": targets}]
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    seed_everything(123)
    train_metrics = train_one_epoch(model, loader, optimizer, torch.device("cpu"))
    validation_metrics = evaluate(model, loader, torch.device("cpu"))
    assert np.isfinite(train_metrics["loss"])
    assert np.isfinite(validation_metrics["loss"])
    assert "confusion_matrix" in validation_metrics


def test_rotation_zoom_and_normalization_transforms_are_configurable() -> None:
    transform = build_image_transform({
        "image_size": [16, 16],
        "horizontal_flip_probability": 0.5,
        "rotation_degrees": 10,
        "zoom_scale": [0.9, 1.1],
        "normalize": {"mean": [0.5] * 3, "std": [0.5] * 3},
    })
    result = transform(Image.new("RGB", (12, 12), "white"))
    assert result.shape == (3, 16, 16)
    assert result.dtype == torch.float32
