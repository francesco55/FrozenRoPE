"""Small helpers shared across posext modules (no torch import, so CLI tools stay light)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def read_json(path: str | Path) -> Any:
    """Parsed JSON at `path`, or None if the file does not exist."""
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else None
