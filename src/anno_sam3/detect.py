"""SAM3 on the whole image and its tiles, with the raw boxes cached per image."""

import json
from pathlib import Path

from PIL import Image, ImageOps

from anno_sam3 import files
from anno_sam3.config import Project
from anno_sam3.geometry import MODES, Det, is_cut, tiles

FLOOR = 0.1


class Sam3:
    def __init__(self, cfg: dict, checkpoint: Path):
        self.checkpoint = Path(checkpoint)
        self.device = cfg["device"]
        self._processor = None

    @property
    def signature(self) -> str:
        stat = self.checkpoint.stat()
        return f"{stat.st_size}:{stat.st_mtime_ns}"

    def load(self) -> None:
        if self._processor is not None:
            return
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"SAM3 checkpoint not found: {self.checkpoint}")
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        model = build_sam3_image_model(checkpoint_path=str(self.checkpoint), load_from_HF=False, device=self.device)
        self._processor = Sam3Processor(model, device=self.device, confidence_threshold=FLOOR)

    def _autocast(self):
        import torch

        return torch.autocast(self.device.split(":")[0], dtype=torch.bfloat16)

    def encode(self, image: Image.Image) -> dict:
        self.load()
        with self._autocast():
            return self._processor.set_image(image)

    def find(self, state: dict, phrase: str) -> list[Det]:
        with self._autocast():
            self._processor.reset_all_prompts(state)
            out = self._processor.set_text_prompt(prompt=phrase, state=state)
        pairs = zip(out["scores"].float().tolist(), out["boxes"].float().tolist(), strict=True)
        return [(score, tuple(box)) for score, box in pairs]


def load_image(path: Path) -> Image.Image:
    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def image_size(path: Path) -> tuple[int, int]:
    """Image (width, height) after EXIF orientation, without decoding the pixels."""
    with Image.open(path) as source:
        w, h = source.size
        orientation = source.getexif().get(274)
    return (h, w) if orientation in (5, 6, 7, 8) else (w, h)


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


def _cache(p: Project, sam, path: Path) -> tuple[Path, list, dict]:
    file = cache_file(p, path, ".json")
    key = [sam.signature, stamp(path)]
    return file, key, read_cache(file, key)


def fresh(p: Project, sam, path: Path) -> bool:
    """True when nothing of this image is cached yet."""
    return not _cache(p, sam, path)[2]


def raw(p: Project, sam, path: Path, modes: set[str], phrases: set[str]) -> dict[str, dict[str, list[Det]]]:
    """raw[mode][phrase]: boxes in image pixels, cut boxes removed, duplicates kept."""
    file, key, entries = _cache(p, sam, path)
    layouts = {layout for mode in modes for layout in MODES[mode]}
    image = None
    for cols, rows in sorted(layouts):
        done = entries.setdefault(f"{cols}x{rows}", {})
        missing = sorted(set(phrases) - set(done))
        if not missing:
            continue
        image = image or load_image(path)
        w, h = image.size
        found: dict[str, list] = {phrase: [] for phrase in missing}
        for tile in tiles(w, h, cols, rows):
            x0, y0 = tile[:2]
            state = sam.encode(image.crop(tile))
            for phrase in missing:
                for score, box in sam.find(state, phrase):
                    if not is_cut(box, tile, w, h):
                        found[phrase].append([score, [box[0] + x0, box[1] + y0, box[2] + x0, box[3] + y0]])
        done.update(found)
        write_cache(file, key, entries)
    return {
        mode: {
            phrase: [
                (score, tuple(box)) for cols, rows in MODES[mode] for score, box in entries[f"{cols}x{rows}"][phrase]
            ]
            for phrase in phrases
        }
        for mode in modes
    }
