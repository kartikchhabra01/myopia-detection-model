from pathlib import Path
from PIL import Image
from src.audit.inventory import inventory
from src.audit.image_validation import validate_images
from src.audit.duplicate_detection import find_duplicates

def test_inventory_and_validation_are_incremental(tmp_path: Path) -> None:
    folder = tmp_path / "class_a"; folder.mkdir()
    image_path = folder / "sample.png"
    Image.new("RGB", (12, 8), "blue").save(image_path)
    (folder / "broken.png").write_bytes(b"not an image")
    result = inventory(tmp_path, {".png"})
    assert result["total_files"] == 2
    assert result["image_files"] == 2
    checked = validate_images(tmp_path.rglob("*.png"))
    assert checked["images_checked"] == 2
    assert checked["unreadable_count"] == 1
    assert checked["dimensions"] == {"12x8": 1}

def test_exact_duplicate_hashes(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"same"); b.write_bytes(b"same")
    result = find_duplicates([a, b])
    assert len(result) == 1
    assert result[0]["file_count"] == 2
