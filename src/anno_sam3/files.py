"""Atomic writes and the image queue."""

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@contextmanager
def _temp(path: Path, text: str) -> Iterator[Path]:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mktemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent))
    try:
        tmp.write_text(text, encoding="utf-8")
        yield tmp
    finally:
        tmp.unlink(missing_ok=True)


def write(path: Path, text: str) -> None:
    with _temp(path, text) as tmp:
        os.replace(tmp, path)


def write_new(path: Path, text: str) -> bool:
    """Write only when `path` does not exist; False leaves the existing file unchanged."""
    with _temp(path, text) as tmp:
        try:
            os.link(tmp, path)
        except FileExistsError:
            return False
    return True


def images(folder: Path) -> list[Path]:
    """Images by name; two images that would share one label file are an error."""
    found = sorted(f for f in folder.iterdir() if f.suffix.lower() in SUFFIXES)
    stems: dict[str, Path] = {}
    for f in found:
        if f.stem in stems:
            raise ValueError(f"two images share a label file name: {stems[f.stem].name} and {f.name} ({folder})")
        stems[f.stem] = f
    return found


def label(labels: Path, name: str) -> Path:
    return labels / f"{Path(name).stem}.txt"
