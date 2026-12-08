"""Incremental image readability and property audit."""
from collections import Counter
import hashlib
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable
from PIL import Image, UnidentifiedImageError
LOGGER = logging.getLogger(__name__)

def _inspect(path: Path) -> tuple[str | None, str | None, str | None, str | None]:
    """Decode one image and return aggregate properties or a path-local error."""
    try:
        with Image.open(path) as image:
            image.load()
            return f"{image.width}x{image.height}", image.mode, str(image.format), None
    except (OSError, ValueError, UnidentifiedImageError, SyntaxError):
        return None, None, None, str(path)

def validate_images(paths: Iterable[Path], progress_every: int = 1000, workers: int = 4) -> dict[str, Any]:
    """Inspect images concurrently with bounded memory; report failure paths only."""
    dimensions: Counter[str] = Counter(); modes: Counter[str] = Counter(); formats: Counter[str] = Counter()
    corrupt: list[str] = []; total = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        iterator = iter(paths)
        while batch := list(__import__("itertools").islice(iterator, 512)):
            for width_height, mode, fmt, error in executor.map(_inspect, batch):
                total += 1
                if error:
                    corrupt.append(hashlib.sha256(error.encode("utf-8")).hexdigest())
                else:
                    dimensions[width_height] += 1
                    modes[mode] += 1
                    formats[fmt] += 1
                if progress_every > 0 and total % progress_every == 0:
                    LOGGER.info("Validated %d images", total)
    return {"images_checked": total, "dimensions": dict(dimensions), "color_modes": dict(modes),
            "formats": dict(formats), "unreadable_count": len(corrupt), "unreadable_file_references": corrupt}
