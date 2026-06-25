"""General utility helpers."""

from pathlib import Path


def ensure_directory(path: str) -> None:
    """Create a directory if it does not exist."""
    Path(path).mkdir(parents=True, exist_ok=True)
