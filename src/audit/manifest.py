"""Create a privacy-conscious image manifest and exact-duplicate analysis."""
from __future__ import annotations

import csv
import hashlib
import logging
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, UnidentifiedImageError

LOGGER = logging.getLogger(__name__)
PROVISIONAL_FOLDERS = {"Myopia_images", "Normal_images"}


def _folder(path: Path, root: Path) -> str:
    """Return the first directory under root, or a safe marker for root files."""
    relative = path.relative_to(root)
    return relative.parts[0] if len(relative.parts) > 1 else "."


def _sha256(path: Path, chunk_size: int) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(
    root: Path,
    image_paths: Iterable[Path],
    manifest_path: Path,
    groups_path: Path,
    progress_every: int = 1000,
    chunk_size: int = 1024 * 1024,
) -> dict[str, Any]:
    """Hash incrementally, write manifest rows, and summarize duplicate risk.

    Only paths relative to ``root`` are written. Pixel data is opened one image
    at a time; the in-memory index contains paths and hashes, never image arrays.
    """
    root = root.resolve()
    paths = sorted(
        (p.resolve() for p in image_paths),
        key=lambda p: (p.relative_to(root).as_posix().casefold(), p.relative_to(root).as_posix()),
    )
    hash_by_path: dict[str, str] = {}
    digest_counts: Counter[str] = Counter()
    digest_folders: dict[str, Counter[str]] = {}
    folder_files: Counter[str] = Counter()
    folder_hashes: dict[str, set[str]] = {}

    for index, path in enumerate(paths, 1):
        digest = _sha256(path, chunk_size)
        relative = path.relative_to(root).as_posix()
        folder = _folder(path, root)
        hash_by_path[relative] = digest
        digest_counts[digest] += 1
        digest_folders.setdefault(digest, Counter())[folder] += 1
        folder_files[folder] += 1
        folder_hashes.setdefault(folder, set()).add(digest)
        if progress_every > 0 and index % progress_every == 0:
            LOGGER.info("Hashed %d images for manifest and duplicate analysis", index)

    duplicate_digests = sorted(d for d, count in digest_counts.items() if count > 1)
    group_id = {digest: f"DG{index:06d}" for index, digest in enumerate(duplicate_digests, 1)}
    group_relationships: Counter[str] = Counter()
    duplicate_file_counts: Counter[str] = Counter()
    group_rows: list[dict[str, Any]] = []
    for digest in duplicate_digests:
        folders = digest_folders[digest]
        recognized = all(name in PROVISIONAL_FOLDERS for name in folders)
        relationship = ("crosses_classes" if len(folders) > 1 else "within_one_class") if recognized else "unclassified_folder"
        group_relationships[relationship] += 1
        for folder, count in folders.items():
            duplicate_file_counts[folder] += count
        group_rows.append({
            "duplicate_group_id": group_id[digest],
            "sha256": digest,
            "copy_count": digest_counts[digest],
            "class_relationship": relationship,
            "copies_by_source_folder": "; ".join(f"{name}={count}" for name, count in sorted(folders.items())),
        })

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["relative_image_path", "file_extension", "width", "height", "file_size_bytes", "sha256",
               "source_folder_name", "folder_label_provisional_unverified", "exact_duplicate_group_id"]
    with manifest_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for index, path in enumerate(paths, 1):
            relative = path.relative_to(root).as_posix()
            folder = _folder(path, root)
            try:
                with Image.open(path) as image:
                    width, height = image.size
            except (OSError, ValueError, UnidentifiedImageError, SyntaxError):
                width, height = "", ""
            digest = hash_by_path[relative]
            writer.writerow({
                "relative_image_path": relative,
                "file_extension": path.suffix.lower(),
                "width": width,
                "height": height,
                "file_size_bytes": path.stat().st_size,
                "sha256": digest,
                "source_folder_name": folder,
                "folder_label_provisional_unverified": folder if folder in PROVISIONAL_FOLDERS else "",
                "exact_duplicate_group_id": group_id.get(digest, ""),
            })
            if progress_every > 0 and index % progress_every == 0:
                LOGGER.info("Wrote %d image manifest rows", index)

    groups_path.parent.mkdir(parents=True, exist_ok=True)
    with groups_path.open("w", newline="", encoding="utf-8") as stream:
        columns = ["duplicate_group_id", "sha256", "copy_count", "class_relationship", "copies_by_source_folder"]
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(group_rows)

    return {
        "image_count": len(paths),
        "unique_sha256_count_overall": len(digest_counts),
        "copies_removed_if_one_per_exact_group_retained": len(paths) - len(digest_counts),
        "duplicate_group_count": len(duplicate_digests),
        "duplicate_group_relationship_counts": dict(sorted(group_relationships.items())),
        "duplicate_groups": group_rows,
        "per_source_folder": {
            folder: {
                "file_count": count,
                "unique_sha256_count_within_folder": len(folder_hashes[folder]),
                "files_in_duplicate_groups": duplicate_file_counts[folder],
            }
            for folder, count in sorted(folder_files.items())
        },
        "duplicate_groups_csv": groups_path.name,
        "manifest_csv": manifest_path.name,
    }


def write_duplicate_report(summary: dict[str, Any], output_path: Path) -> None:
    """Write human-readable duplicate and split-risk findings."""
    per_folder = summary["per_source_folder"]
    relationship = summary["duplicate_group_relationship_counts"]
    lines = [
        "# Exact duplicate analysis", "",
        "Duplicate identity is determined by exact SHA-256 equality of complete file bytes. Perceptual similarity was not assessed.", "",
        f"- Images indexed: {summary['image_count']:,}",
        f"- Distinct SHA-256 hashes overall: {summary['unique_sha256_count_overall']:,}",
        f"- Exact duplicate groups: {summary['duplicate_group_count']:,}",
        f"- Images removed by retaining one file per exact group: {summary['copies_removed_if_one_per_exact_group_retained']:,}",
        f"- Images remaining under that rule: {summary['unique_sha256_count_overall']:,}",
        "", "## Group relationship", "",
        "| Relationship | Groups |", "|---|---:|",
    ]
    lines.extend(f"| {name} | {count:,} |" for name, count in sorted(relationship.items()))
    if relationship.get("within_one_class", 0) == summary["duplicate_group_count"] and summary["duplicate_group_count"]:
        lines += ["", "All exact duplicate groups occur within a single observed folder; none cross between `Myopia_images` and `Normal_images`."]
    lines += ["", "## Counts by observed source folder", "", "| Source folder | Files | Distinct hashes within folder | Files participating in duplicate groups |", "|---|---:|---:|---:|"]
    lines.extend(f"| `{folder}` | {values['file_count']:,} | {values['unique_sha256_count_within_folder']:,} | {values['files_in_duplicate_groups']:,} |" for folder, values in sorted(per_folder.items()))
    lines += [
        "", "Folder names are observed organization only; any folder-derived label remains provisional and unverified.",
        "", "## Reproducible group details", "",
        f"The complete per-group table is in [`{summary['duplicate_groups_csv']}`](./{summary['duplicate_groups_csv']}). It records each group ID, SHA-256, copy count, class relationship, and copies per observed folder. The row-level image mapping is in [`{summary['manifest_csv']}`](./{summary['manifest_csv']}).",
        "", "## Split leakage and recommended handling", "",
        "If exact copies are assigned to different partitions, evaluation can be inflated because a test image may be byte-identical to a training image. After label provenance is resolved, keep every exact-hash group wholly within one partition. For any cross-folder duplicate groups, resolve the label conflict from documented source records before splitting.",
        "Patient IDs are absent. Grouping by exact image hash prevents duplicate-image leakage but does not establish patient independence: distinct images may belong to the same person, eye, or visit. If patient linkage is later obtained, make split groups that join all images sharing either a patient ID or an exact-hash group, then keep each connected group in one partition. Until then, do not claim patient-independent validation or create final train/validation/test splits.",
        "", "No image files were changed or removed.", "",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
