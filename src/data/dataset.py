"""Lazy, manifest-backed image access with exact-hash leakage guards."""

from __future__ import annotations

import csv
import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Callable, Iterable, Mapping

from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset
from .transforms import build_image_transform


REQUIRED_MANIFEST_COLUMNS = {
    "relative_image_path",
    "file_extension",
    "width",
    "height",
    "file_size_bytes",
    "sha256",
    "source_folder_name",
    "folder_label_provisional_unverified",
    "exact_duplicate_group_id",
}


class ManifestValidationError(ValueError):
    """Raised when the manifest is incomplete, unsafe, or inconsistent."""


class ImageLoadError(OSError):
    """Raised when a listed image cannot be read or fails integrity checks."""


class DuplicatePartitionError(ValueError):
    """Raised when exact copies are assigned to different partitions."""


@dataclass(frozen=True)
class ManifestRecord:
    relative_path: str
    resolved_path: Path
    file_extension: str
    width: int
    height: int
    file_size_bytes: int
    sha256: str
    source_folder_name: str
    provisional_label: str
    duplicate_group_id: str


class ManifestImageDataset(Dataset):
    """Lazily decode images listed by the audit CSV manifest.

    The manifest's folder label is never returned as ``label`` or ``target``.
    It can be explicitly included under its provisional field name for
    exploratory review. Pixel data is decoded only in ``__getitem__``.
    """

    def __init__(
        self,
        dataset_root: Path | str,
        manifest_path: Path | str,
        transform: Callable | None = None,
        *,
        transform_config: Mapping[str, object] | None = None,
        verify_sha256_on_first_load: bool = True,
        include_provisional_folder_label: bool = False,
    ) -> None:
        self.dataset_root = Path(dataset_root).resolve(strict=True)
        if not self.dataset_root.is_dir():
            raise NotADirectoryError(self.dataset_root)
        self.manifest_path = Path(manifest_path)
        self.transform = transform or build_image_transform(transform_config)
        self.verify_sha256_on_first_load = verify_sha256_on_first_load
        self.include_provisional_folder_label = include_provisional_folder_label
        self.records = self._read_manifest()
        if not self.records:
            raise ManifestValidationError(f"Manifest contains no image rows: {self.manifest_path}")
        self._verified_indices: set[int] = set()
        self._exact_hash_groups = self._index_hash_groups()

    def _read_manifest(self) -> list[ManifestRecord]:
        records: list[ManifestRecord] = []
        seen_paths: set[str] = set()
        group_to_hash: dict[str, str] = {}
        hash_to_group: dict[str, str] = {}
        try:
            stream = self.manifest_path.open("r", newline="", encoding="utf-8-sig")
        except OSError as exc:
            raise ManifestValidationError(f"Cannot open manifest {self.manifest_path}: {exc}") from exc

        with stream:
            reader = csv.DictReader(stream, strict=True)
            if reader.fieldnames is None:
                raise ManifestValidationError(f"Manifest has no header: {self.manifest_path}")
            if len(reader.fieldnames) != len(set(reader.fieldnames)):
                raise ManifestValidationError("Manifest has duplicate column names")
            missing = REQUIRED_MANIFEST_COLUMNS - set(reader.fieldnames)
            if missing:
                raise ManifestValidationError(f"Manifest missing required columns: {', '.join(sorted(missing))}")
            try:
                for line_number, row in enumerate(reader, start=2):
                    if None in row or any(value is None for value in row.values()):
                        raise ManifestValidationError(f"Malformed manifest row at line {line_number}")
                    try:
                        record = self._validate_row(row, line_number)
                    except (OSError, ValueError) as exc:
                        if isinstance(exc, ManifestValidationError):
                            raise
                        raise ManifestValidationError(f"Invalid manifest row at line {line_number}: {exc}") from exc
                    if record.relative_path in seen_paths:
                        raise ManifestValidationError(f"Duplicate image path at line {line_number}: {record.relative_path}")
                    seen_paths.add(record.relative_path)
                    if record.duplicate_group_id:
                        old_hash = group_to_hash.setdefault(record.duplicate_group_id, record.sha256)
                        old_group = hash_to_group.setdefault(record.sha256, record.duplicate_group_id)
                        if old_hash != record.sha256 or old_group != record.duplicate_group_id:
                            raise ManifestValidationError(f"Inconsistent duplicate group/hash at line {line_number}")
                    records.append(record)
            except (csv.Error, UnicodeError) as exc:
                raise ManifestValidationError(f"Malformed CSV in {self.manifest_path}: {exc}") from exc
        return records

    def _validate_row(self, row: Mapping[str, str], line_number: int) -> ManifestRecord:
        relative_text = row["relative_image_path"].strip()
        posix_path = PurePosixPath(relative_text)
        windows_path = PureWindowsPath(relative_text)
        if (not relative_text or posix_path.is_absolute() or windows_path.is_absolute()
                or windows_path.drive or ".." in posix_path.parts or ".." in windows_path.parts):
            raise ManifestValidationError(f"Unsafe relative_image_path at line {line_number}: {relative_text!r}")
        resolved = self.dataset_root.joinpath(*posix_path.parts).resolve(strict=True)
        try:
            resolved.relative_to(self.dataset_root)
        except ValueError as exc:
            raise ManifestValidationError(f"Image path escapes dataset root at line {line_number}") from exc
        if not resolved.is_file():
            raise ManifestValidationError(f"Image path is not a file at line {line_number}: {relative_text}")

        extension = row["file_extension"].strip().lower()
        if not extension.startswith(".") or resolved.suffix.lower() != extension:
            raise ManifestValidationError(f"File extension mismatch at line {line_number}")
        try:
            width, height = int(row["width"]), int(row["height"])
            file_size = int(row["file_size_bytes"])
        except ValueError as exc:
            raise ManifestValidationError(f"Invalid image dimensions or file size at line {line_number}") from exc
        if width <= 0 or height <= 0 or file_size <= 0:
            raise ManifestValidationError(f"Non-positive dimensions/file size at line {line_number}")
        if resolved.stat().st_size != file_size:
            raise ManifestValidationError(f"File size does not match manifest at line {line_number}: {relative_text}")

        digest = row["sha256"].strip().lower()
        if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ManifestValidationError(f"Invalid SHA-256 at line {line_number}")
        source_folder = row["source_folder_name"].strip()
        relative_parts = posix_path.parts
        expected_folder = relative_parts[0] if len(relative_parts) > 1 else "."
        if source_folder != expected_folder:
            raise ManifestValidationError(f"Source folder does not match path at line {line_number}")
        provisional = row["folder_label_provisional_unverified"].strip()
        if provisional and provisional != source_folder:
            raise ManifestValidationError(f"Provisional folder label does not match source folder at line {line_number}")
        return ManifestRecord(
            relative_path=posix_path.as_posix(), resolved_path=resolved,
            file_extension=extension, width=width, height=height,
            file_size_bytes=file_size, sha256=digest,
            source_folder_name=source_folder, provisional_label=provisional,
            duplicate_group_id=row["exact_duplicate_group_id"].strip(),
        )

    def _index_hash_groups(self) -> dict[str, tuple[int, ...]]:
        by_hash: dict[str, list[int]] = defaultdict(list)
        for index, record in enumerate(self.records):
            by_hash[record.sha256].append(index)
        return {digest: tuple(indices) for digest, indices in by_hash.items() if len(indices) > 1}

    @property
    def exact_hash_groups(self) -> Mapping[str, tuple[int, ...]]:
        """Exact duplicated SHA-256 groups mapped to dataset row indices."""
        return self._exact_hash_groups

    def group_indices_by_hash(self) -> tuple[tuple[int, ...], ...]:
        """Return indivisible row-index groups, including singleton images."""
        by_hash: dict[str, list[int]] = defaultdict(list)
        for index, record in enumerate(self.records):
            by_hash[record.sha256].append(index)
        return tuple(tuple(indices) for _, indices in sorted(by_hash.items()))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, object]:
        record = self.records[index]
        if self.verify_sha256_on_first_load and index not in self._verified_indices:
            digest = _sha256(record.resolved_path)
            if digest != record.sha256:
                raise ImageLoadError(f"SHA-256 mismatch for manifest image: {record.relative_path}")
            self._verified_indices.add(index)
        try:
            with Image.open(record.resolved_path) as source:
                source.load()
                if source.size != (record.width, record.height):
                    raise ImageLoadError(
                        f"Image dimensions {source.size} do not match manifest "
                        f"({record.width}, {record.height}): {record.relative_path}"
                    )
                image = source.convert("RGB")
            tensor = self.transform(image) if self.transform is not None else image
        except (OSError, ValueError, UnidentifiedImageError, SyntaxError) as exc:
            raise ImageLoadError(f"Unable to decode image {record.relative_path}: {exc}") from exc

        sample: dict[str, object] = {
            "image": tensor,
            "relative_image_path": record.relative_path,
            "sha256": record.sha256,
            "exact_duplicate_group_id": record.duplicate_group_id,
            "label_status": "unverified_folder_name" if record.provisional_label else "no_label",
        }
        if self.include_provisional_folder_label and record.provisional_label:
            sample["folder_label_provisional_unverified"] = record.provisional_label
        return sample


def assert_no_duplicate_hash_leakage(
    dataset: ManifestImageDataset,
    partitions: Mapping[str, Iterable[int]],
) -> None:
    """Raise if one exact-hash group has rows assigned to multiple partitions.

    This validates a caller-provided assignment only; it does not create splits
    or imply patient-level independence.
    """
    partition_by_index: dict[int, str] = {}
    for partition, indices in partitions.items():
        for index in indices:
            if type(index) is not int or index < 0 or index >= len(dataset):
                raise ValueError(f"Invalid dataset index in partition {partition!r}: {index!r}")
            if index in partition_by_index:
                raise ValueError(f"Dataset index {index} appears in more than one partition")
            partition_by_index[index] = partition
    for digest, indices in dataset.exact_hash_groups.items():
        assigned = {partition_by_index[index] for index in indices if index in partition_by_index}
        if len(assigned) > 1:
            raise DuplicatePartitionError(
                f"Exact duplicate hash {digest} is split across partitions: {', '.join(sorted(assigned))}"
            )


def _sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()
