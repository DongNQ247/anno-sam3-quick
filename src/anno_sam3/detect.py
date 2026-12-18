"""SAM3 on the whole image and its tiles, with the raw boxes cached per image."""

import os
import struct
from pathlib import Path

from PIL import Image, ImageOps

from anno_sam3.cache import cache_file, read_cache, stamp, write_cache
from anno_sam3.config import Project
from anno_sam3.geometry import LAYOUTS, Det, is_cut, tiles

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


def _png_exif(path: Path) -> bytes | None:
    """Read raw EXIF bytes from a PNG's eXIf chunk without decoding pixel data (even after IDAT)."""
    with path.open("rb") as f:
        if f.read(8) != b"\x89PNG\r\n\x1a\n":
            return None
        while header := f.read(8):
            if len(header) < 8:
                return None
            length, chunk = struct.unpack(">I4s", header)
            if chunk == b"eXIf":
                return f.read(length)
            if chunk == b"IEND":
                return None
            f.seek(length + 4, os.SEEK_CUR)
    return None


def image_size(path: Path) -> tuple[int, int]:
    """Image (width, height) after EXIF orientation, without decoding the pixels."""
    with Image.open(path) as source:
        w, h = source.size
        if source.format == "PNG":
            raw_exif = source.info.get("exif") or _png_exif(path)
            exif = Image.Exif()
            if raw_exif:
                exif.load(raw_exif)
            orientation = exif.get(274)
        else:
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
