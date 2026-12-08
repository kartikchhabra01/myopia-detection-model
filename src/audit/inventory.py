"""Incremental filesystem inventory."""
from collections import Counter
from pathlib import Path
from typing import Any

def inventory(root: Path, image_extensions: set[str], progress_every: int = 1000) -> dict[str, Any]:
    """Count files, extensions, hierarchy, and bytes without opening image contents."""
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    extensions: Counter[str] = Counter()
    directories: Counter[str] = Counter()
    total_bytes = total_files = 0
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        total_files += 1
        size = path.stat().st_size
        total_bytes += size
        extensions[path.suffix.lower() or "[no extension]"] += 1
        directories[path.parent.relative_to(root).as_posix() or "."] += 1
    return {"root": root.name or root.anchor, "total_files": total_files, "total_bytes": total_bytes,
            "extensions": dict(sorted(extensions.items())), "files_by_directory": dict(sorted(directories.items())),
            "image_files": sum(n for ext, n in extensions.items() if ext in image_extensions)}
