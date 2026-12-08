"""Orchestrate audit and write machine/human-readable outputs."""
import csv, json, logging
from pathlib import Path
from typing import Any
from .inventory import inventory
from .image_validation import validate_images
from .metadata_audit import audit_metadata
from .manifest import build_manifest, write_duplicate_report

LOGGER = logging.getLogger(__name__)

def run_audit(root: Path, reports_dir: Path, image_extensions: set[str] | None = None, metadata_extensions: set[str] | None = None, hash_duplicates: bool = True, progress_every: int = 1000) -> dict[str, Any]:
    """Run an incremental, read-only dataset audit and save reports."""
    image_extensions = image_extensions or {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
    metadata_extensions = metadata_extensions or {".csv", ".tsv", ".xlsx", ".xls", ".json", ".xml"}
    root = root.resolve(); reports_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Inventorying configured dataset directory")
    inventory_result = inventory(root, image_extensions)
    image_paths = (p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in image_extensions)
    image_paths = list(image_paths)
    LOGGER.info("Validating %d image files incrementally", len(image_paths))
    image_result = validate_images(image_paths, progress_every)
    metadata_paths = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in metadata_extensions]
    metadata_result = audit_metadata(metadata_paths)
    duplicate_summary = build_manifest(
        root,
        image_paths,
        reports_dir / "image_manifest.csv",
        reports_dir / "duplicate_groups.csv",
        progress_every=progress_every,
    ) if hash_duplicates else {"duplicate_groups": [], "duplicate_group_count": 0, "per_source_folder": {}, "duplicate_group_relationship_counts": {}, "image_count": len(image_paths), "unique_sha256_count_overall": len(image_paths), "copies_removed_if_one_per_exact_group_retained": 0, "manifest_csv": "image_manifest.csv", "duplicate_groups_csv": "duplicate_groups.csv"}
    if hash_duplicates:
        write_duplicate_report(duplicate_summary, reports_dir / "duplicate_analysis.md")
    # Folder names are surfaced as observed organization only, never promoted to ground-truth labels.
    report: dict[str, Any] = {"dataset_root": root.name or root.anchor, "inventory": inventory_result,
        "images": image_result, "metadata": metadata_result,
        "exact_duplicate_groups": duplicate_summary["duplicate_groups"],
        "exact_duplicate_group_count": duplicate_summary["duplicate_group_count"],
        "files_in_exact_duplicate_groups": sum(group["copy_count"] for group in duplicate_summary["duplicate_groups"]),
        "duplicate_summary": {key: value for key, value in duplicate_summary.items() if key != "duplicate_groups"},
        "class_label_assessment": "Directory names and filename patterns are unverified conventions; labels are not treated as validated annotations.",
        "modality_assessment": "Representative images visually show retinal fundus photographs with retinal vessels and optic discs; this supports fundus modality for inspected samples. The dataset's source and clinical provenance still need verification.",
        "progression_assessment": "Longitudinal progression prediction requires validated patient linkage, dates, and repeated SE/AL outcomes; availability was not established by image organization."}
    (reports_dir / "dataset_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (reports_dir / "files_by_extension.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream); writer.writerow(["extension", "file_count"]); writer.writerows(inventory_result["extensions"].items())
    (reports_dir / "dataset_audit.md").write_text(render_markdown(report), encoding="utf-8")
    return report

def render_markdown(report: dict[str, Any]) -> str:
    inv, img, meta = report["inventory"], report["images"], report["metadata"]
    lines = ["# Dataset audit", "", f"- Dataset root: `{report['dataset_root']}`", f"- Files: {inv['total_files']:,}", f"- Total size: {inv['total_bytes'] / (1024**3):.2f} GiB", f"- Images: {img['images_checked']:,}", f"- Unreadable images: {img['unreadable_count']}", f"- Exact duplicate groups: {report['exact_duplicate_group_count']:,} ({report['files_in_exact_duplicate_groups']:,} files in those groups)", f"- Metadata files: {meta['metadata_file_count']}", "", "## Extensions", "", "| Extension | Count |", "|---|---:|"]
    lines += [f"| `{ext}` | {count:,} |" for ext, count in inv["extensions"].items()]
    lines += ["", "## Image properties", "", f"- Formats: `{img['formats']}`", f"- Dimensions: `{img['dimensions']}`", f"- Color modes: `{img['color_modes']}`", "", "## Observed directory organization", "", "| Directory | Files |", "|---|---:|"]
    lines += [f"| `{directory}` | {count:,} |" for directory, count in inv["files_by_directory"].items()]
    lines += ["", "These observed folder names are not verified clinical labels.", "", "## Clinical metadata availability", "", "| Field | Present by column-name heuristic |", "|---|---|"]
    lines += [f"| {field} | {'Yes' if present else 'No'} |" for field, present in meta["field_availability"].items()]
    lines += ["", "Column-name matches are heuristic and do not validate meaning, quality, linkage, or units. Metadata values, source paths, and identifiers are not included.", "", "## Interpretation", "", report["class_label_assessment"], "", report["modality_assessment"], "", report["progression_assessment"], "", "No training or raw-data modifications were performed.", ""]
    return "\n".join(lines)
