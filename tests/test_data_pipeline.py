import csv
import hashlib
from pathlib import Path

import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.audit.manifest import build_manifest
from src.data.dataset import (
    DuplicatePartitionError,
    ImageLoadError,
    ManifestImageDataset,
    ManifestValidationError,
    assert_no_duplicate_hash_leakage,
)
from src.data.dataloaders import create_data_loader
from src.data.transforms import build_image_transform


def _write_images_and_manifest(root: Path, *, duplicate: bool = False) -> Path:
    folder = root / "Myopia_images"
    folder.mkdir(parents=True)
    Image.new("RGB", (10, 8), "red").save(folder / "a.png")
    if duplicate:
        (folder / "a_copy.png").write_bytes((folder / "a.png").read_bytes())
    Image.new("RGB", (10, 8), "blue").save(folder / "b.png")
    manifest = root.parent / "image_manifest.csv"
    build_manifest(root, root.rglob("*.png"), manifest, root.parent / "duplicate_groups.csv")
    return manifest


def _write_single_row_manifest(root: Path, image_path: Path, *, width: str = "10") -> Path:
    relative = image_path.relative_to(root).as_posix()
    columns = [
        "relative_image_path", "file_extension", "width", "height", "file_size_bytes",
        "sha256", "source_folder_name", "folder_label_provisional_unverified",
        "exact_duplicate_group_id",
    ]
    manifest = root.parent / "image_manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerow({
            "relative_image_path": relative,
            "file_extension": image_path.suffix,
            "width": width,
            "height": "8",
            "file_size_bytes": str(image_path.stat().st_size),
            "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
            "source_folder_name": "Myopia_images",
            "folder_label_provisional_unverified": "Myopia_images",
            "exact_duplicate_group_id": "",
        })
    return manifest


def test_lazy_image_loading_and_batched_transformed_samples(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    manifest = _write_images_and_manifest(root)
    dataset = ManifestImageDataset(
        root,
        manifest,
        transform_config={"image_size": [16, 12], "horizontal_flip_probability": 0.0},
    )
    assert len(dataset) == 2
    sample = dataset[0]
    assert sample["image"].shape == (3, 16, 12)
    assert sample["image"].dtype == torch.float32
    assert sample["label_status"] == "unverified_folder_name"
    assert "label" not in sample and "target" not in sample
    assert "folder_label_provisional_unverified" not in sample

    batch = next(iter(create_data_loader(dataset, batch_size=2)))
    assert batch["image"].shape == (2, 3, 16, 12)
    assert batch["label_status"] == ["unverified_folder_name"] * 2


def test_transform_normalization_is_configurable() -> None:
    transform = build_image_transform({
        "image_size": [4, 4],
        "normalize": {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
    })
    tensor = transform(Image.new("RGB", (2, 2), "white"))
    assert tensor.shape == (3, 4, 4)
    assert torch.allclose(tensor, torch.ones_like(tensor))


def test_provisional_folder_label_requires_explicit_opt_in(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    manifest = _write_images_and_manifest(root)
    dataset = ManifestImageDataset(root, manifest, include_provisional_folder_label=True)
    sample = dataset[0]
    assert sample["folder_label_provisional_unverified"] == "Myopia_images"
    assert sample["label_status"] == "unverified_folder_name"
    assert "label" not in sample


def test_manifest_rejects_missing_columns_and_malformed_row(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    root.mkdir()
    image = root / "sample.png"
    Image.new("RGB", (10, 8)).save(image)
    missing_column = tmp_path / "missing-column.csv"
    missing_column.write_text("relative_image_path,sha256\nsample.png,abc\n", encoding="utf-8")
    with pytest.raises(ManifestValidationError, match="missing required columns"):
        ManifestImageDataset(root, missing_column)

    malformed = tmp_path / "malformed.csv"
    malformed.write_text(
        "relative_image_path,file_extension,width,height,file_size_bytes,sha256,source_folder_name,folder_label_provisional_unverified,exact_duplicate_group_id\n"
        '"unterminated,.png,10,8,1,' + "0" * 64 + ",.,,,\n",
        encoding="utf-8",
    )
    with pytest.raises(ManifestValidationError):
        ManifestImageDataset(root, malformed)


@pytest.mark.parametrize("relative_path", ["missing.png", "../outside.png", "C:/outside.png"])
def test_manifest_rejects_missing_or_unsafe_paths(tmp_path: Path, relative_path: str) -> None:
    root = tmp_path / "dataset"
    root.mkdir()
    manifest = tmp_path / "bad-path.csv"
    columns = [
        "relative_image_path", "file_extension", "width", "height", "file_size_bytes",
        "sha256", "source_folder_name", "folder_label_provisional_unverified",
        "exact_duplicate_group_id",
    ]
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerow({
            "relative_image_path": relative_path,
            "file_extension": ".png", "width": 10, "height": 8,
            "file_size_bytes": 5, "sha256": "0" * 64,
            "source_folder_name": Path(relative_path).parts[0],
            "folder_label_provisional_unverified": "", "exact_duplicate_group_id": "",
        })
    with pytest.raises(ManifestValidationError):
        ManifestImageDataset(root, manifest)


def test_unreadable_image_fails_when_lazily_loaded(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    folder = root / "Myopia_images"
    folder.mkdir(parents=True)
    unreadable = folder / "broken.png"
    unreadable.write_bytes(b"not a readable image")
    manifest = _write_single_row_manifest(root, unreadable)
    dataset = ManifestImageDataset(root, manifest)
    with pytest.raises(ImageLoadError, match="Unable to decode image"):
        dataset[0]


def test_changed_image_hash_fails_on_first_load(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    manifest = _write_images_and_manifest(root)
    dataset = ManifestImageDataset(root, manifest)
    (root / "Myopia_images" / "a.png").write_bytes(b"changed")
    with pytest.raises(ImageLoadError, match="SHA-256 mismatch"):
        dataset[0]


def test_image_dimensions_must_match_manifest(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    folder = root / "Myopia_images"
    folder.mkdir(parents=True)
    image = folder / "sample.png"
    Image.new("RGB", (10, 8), "purple").save(image)
    manifest = _write_single_row_manifest(root, image, width="9")
    dataset = ManifestImageDataset(root, manifest, verify_sha256_on_first_load=False)
    with pytest.raises(ImageLoadError, match="dimensions .* do not match manifest"):
        dataset[0]


def test_exact_hash_groups_are_indivisible_for_future_partitions(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    manifest = _write_images_and_manifest(root, duplicate=True)
    dataset = ManifestImageDataset(root, manifest)
    assert len(dataset.exact_hash_groups) == 1
    duplicate_indices = next(iter(dataset.exact_hash_groups.values()))
    assert len(duplicate_indices) == 2
    assert duplicate_indices in dataset.group_indices_by_hash()

    other_indices = set(range(len(dataset))) - set(duplicate_indices)
    assert_no_duplicate_hash_leakage(dataset, {
        "train": [*duplicate_indices, *other_indices],
        "test": [],
    })
    with pytest.raises(DuplicatePartitionError, match="split across partitions"):
        assert_no_duplicate_hash_leakage(dataset, {
            "train": [duplicate_indices[0]],
            "test": [duplicate_indices[1]],
        })
