"""Per-image JSON cache helpers shared by SAM3 detection and box judges."""

import json
from pathlib import Path

from anno_sam3 import files
from anno_sam3.config import Project


def stamp(path: Path) -> list[int]:
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def read_cache(path: Path, key: list) -> dict:
    """Entries of a cache file written for the same `key`; anything else is empty."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data["entries"] if data["key"] == key else {}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def write_cache(path: Path, key: list, entries: dict) -> None:
    files.write(path, json.dumps({"key": key, "entries": entries}))


def cache_file(p: Project, path: Path, suffix: str) -> Path:
    """One cache file per image, grouped by the folder that holds its `images` directory."""
    return p.cache / path.parent.parent.name / f"{path.name}{suffix}"
