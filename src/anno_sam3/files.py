"""Atomic writes and the image queue."""

import os
import secrets
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@contextmanager
def _temp(path: Path, text: str) -> Iterator[Path]:
    path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        tmp = path.parent / f".{path.name}.{secrets.token_hex(4)}.tmp"
        try:
            handle = tmp.open("x", encoding="utf-8")
            break
        except FileExistsError:
            continue
    try:
        with handle:
            handle.write(text)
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
