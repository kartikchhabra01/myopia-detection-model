"""Load project configuration files using Python's standard JSON support."""

import json
from pathlib import Path
from typing import Any


def load_config(path: Path) -> dict[str, Any]:
    """Read a JSON configuration object from *path*.

    Missing files and malformed JSON are allowed to raise their standard
    exceptions so callers and tests can report the original cause.
    """
    with path.open("r", encoding="utf-8") as config_file:
        config = json.load(config_file)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a JSON object: {path}")
    return config
