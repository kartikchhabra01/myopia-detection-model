"""Streaming exact duplicate detection using SHA-256."""
import hashlib
import logging
from collections import defaultdict
from pathlib import Path
LOGGER = logging.getLogger(__name__)
from typing import Any, Iterable

def find_duplicates(paths: Iterable[Path], chunk_size: int = 1024 * 1024) -> list[dict[str, Any]]:
    """Summarize identical groups without exposing source paths in reports."""
    by_hash: dict[str, list[str]] = defaultdict(list)
    for index, path in enumerate(paths, 1):
        if index % 1000 == 0:
            LOGGER.info("Hashed %d images for exact-duplicate detection", index)
        digest = hashlib.sha256()
        try:
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(chunk_size), b""):
                    digest.update(block)
        except OSError:
            continue
        by_hash[digest.hexdigest()].append(str(path))
    return [{"sha256": digest, "file_count": len(group)} for digest, group in by_hash.items() if len(group) > 1]
