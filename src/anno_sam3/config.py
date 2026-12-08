"""Project paths, configuration and classes."""

import json
from functools import cached_property
from pathlib import Path

import yaml

from anno_sam3 import files

TEMPLATES = Path(__file__).parent / "templates"


class Project:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.images = self.root / "datasets/images"
        self.labels = self.root / "datasets/labels"
        self.data_yaml = self.root / "datasets/data.yaml"
        self.label_md = self.root / "label.md"
        self.prompts_yaml = self.root / "prompts.yaml"
        self.calibration_yaml = self.root / "calibration.yaml"
        self.config_path = self.root / "config.json"
        self.samples_images = self.root / "samples/images"
        self.samples_labels = self.root / "samples/labels"
        self.cache = self.root / "work/cache"
        self.errors = self.root / "work/errors"
        self.preview = self.root / "work/preview"

    @cached_property
    def config(self) -> dict:
        return json.loads(self.config_path.read_text(encoding="utf-8"))

    @cached_property
    def classes(self) -> dict[int, str]:
        names = yaml.safe_load(self.data_yaml.read_text(encoding="utf-8"))["names"]
        return dict(names) if isinstance(names, dict) else dict(enumerate(names))


def template(name: str) -> str:
    return (TEMPLATES / name).read_text(encoding="utf-8")


def init(root: Path) -> tuple[list[str], list[str]]:
    """Create the folders and the missing files; return (created, kept) file names."""
    p = Project(root)
    folders = (p.images, p.labels, p.samples_images, p.samples_labels, p.root / "models", p.cache, p.errors, p.preview)
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
    created, kept = [], []
    for path in (p.config_path, p.label_md, p.data_yaml):
        name = path.relative_to(p.root).as_posix()
        (created if files.write_new(path, template(path.name)) else kept).append(name)
    return created, kept
