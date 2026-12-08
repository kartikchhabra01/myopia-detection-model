import csv
import hashlib
from pathlib import Path

from PIL import Image

from src.audit.manifest import build_manifest


def test_manifest_duplicate_relationships_and_safe_paths(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    myopia = root / "Myopia_images"
    normal = root / "Normal_images"
    myopia.mkdir(parents=True)
    normal.mkdir()

    Image.new("RGB", (5, 4), "red").save(myopia / "a.png")
    (myopia / "a_copy.png").write_bytes((myopia / "a.png").read_bytes())
    (normal / "same_content.png").write_bytes((myopia / "a.png").read_bytes())
    Image.new("RGB", (5, 4), "blue").save(myopia / "b.png")
    (myopia / "b_copy.png").write_bytes((myopia / "b.png").read_bytes())
    Image.new("RGB", (5, 4), "green").save(normal / "unique.png")

    manifest = tmp_path / "reports" / "image_manifest.csv"
    groups = tmp_path / "reports" / "duplicate_groups.csv"
    result = build_manifest(root, root.rglob("*.png"), manifest, groups)

    assert result["image_count"] == 6
    assert result["unique_sha256_count_overall"] == 3
    assert result["copies_removed_if_one_per_exact_group_retained"] == 3
    assert result["duplicate_group_relationship_counts"] == {"crosses_classes": 1, "within_one_class": 1}
    assert result["per_source_folder"]["Myopia_images"]["unique_sha256_count_within_folder"] == 2
    assert result["per_source_folder"]["Normal_images"]["unique_sha256_count_within_folder"] == 2

    with manifest.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 6
    assert all(not Path(row["relative_image_path"]).is_absolute() for row in rows)
    assert all(row["folder_label_provisional_unverified"] in {"Myopia_images", "Normal_images"} for row in rows)
    assert all(len(row["sha256"]) == 64 for row in rows)
    assert len({row["exact_duplicate_group_id"] for row in rows if row["exact_duplicate_group_id"]}) == 2

    expected = hashlib.sha256((myopia / "a.png").read_bytes()).hexdigest()
    assert expected in {row["sha256"] for row in rows}
