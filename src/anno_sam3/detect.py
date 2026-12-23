"""SAM3 on the whole image and its tiles, with the raw boxes cached per image."""

import pickle
import struct
from pathlib import Path
from typing import TYPE_CHECKING, cast

from PIL import Image, ImageOps

from anno_sam3.cache import cache_file, read_cache, stamp, write_cache
from anno_sam3.config import Project
from anno_sam3.geometry import LAYOUTS, Det, is_cut, tiles

if TYPE_CHECKING:
    from sam3.model.sam3_image_processor import Sam3Processor

FLOOR = 0.1


class Sam3:
    def __init__(self, cfg: dict, checkpoint: Path):
        self.checkpoint = Path(checkpoint)
        self.device = cfg["device"]
        self._processor: Sam3Processor | None = None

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

        try:
            model = build_sam3_image_model(
                checkpoint_path=str(self.checkpoint), load_from_HF=False, device=self.device
            )
        except (pickle.PickleError, EOFError, IndexError, struct.error, RuntimeError) as e:
            if isinstance(e, RuntimeError) and not str(e).startswith(("PytorchStreamReader failed", "unexpected EOF")):
                raise
            raise RuntimeError(f"cannot read SAM3 checkpoint {self.checkpoint}: check the download") from e
        self._processor = Sam3Processor(model, device=self.device, confidence_threshold=FLOOR)

    def _autocast(self):
        import torch

        return torch.autocast(self.device.split(":")[0], dtype=torch.bfloat16)

    def encode(self, image: Image.Image) -> dict:
        self.load()
        with self._autocast():
            return cast("Sam3Processor", self._processor).set_image(image)

    def find(self, state: dict, phrase: str) -> list[Det]:
        processor = cast("Sam3Processor", self._processor)
        with self._autocast():
            processor.reset_all_prompts(state)
            out = processor.set_text_prompt(prompt=phrase, state=state)
        pairs = zip(out["scores"].float().tolist(), out["boxes"].float().tolist(), strict=True)
        return [(score, tuple(box)) for score, box in pairs]


def load_image(path: Path) -> Image.Image:
    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def image_size(path: Path) -> tuple[int, int]:
    """Image (width, height) after EXIF/XMP orientation (header-only for JPEG/WebP/BMP; Pillow may decode PNG)."""
    with Image.open(path) as source:
        w, h = source.size
        orientation = source.getexif().get(274)
    return (h, w) if orientation in (5, 6, 7, 8) else (w, h)


def _cache(p: Project, sam, path: Path) -> tuple[Path, list, dict]:
    file = cache_file(p, path, ".json")
    key = [sam.signature, stamp(path)]
    return file, key, read_cache(file, key)


def raw(p: Project, sam, path: Path, phrases: set[str]) -> dict[str, list[Det]]:
    """raw[phrase]: boxes in image pixels across whole image and 2x2 tiles, cut boxes removed, duplicates kept."""
    file, key, entries = _cache(p, sam, path)
    image = None
    for cols, rows in LAYOUTS:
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
        phrase: [(score, tuple(box)) for cols, rows in LAYOUTS for score, box in entries[f"{cols}x{rows}"][phrase]]
        for phrase in phrases
    }
