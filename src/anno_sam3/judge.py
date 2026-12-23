"""What every box filter shares: crops, class descriptions, per-image cache and batching."""

import hashlib
import io
import json
import math
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Protocol, cast

from PIL import Image, ImageDraw

from anno_sam3.cache import cache_file, read_cache, stamp, write_cache
from anno_sam3.config import Project, Prompts
from anno_sam3.detect import load_image
from anno_sam3.geometry import Box

BATCH = 8
CROP_VERSION = 2
JUDGE_FLOOR = 0.3  # only boxes SAM3 scores at least this are sent to the judge
SIDE = 448
RED = (230, 40, 40)
INTRO = (
    "Each image c<id> is a crop of a photo; a red rectangle marks one candidate region. "
    "Judge only what is inside the red rectangle, using the surroundings as context."
)


class JudgeError(Exception):
    """A box filter failed after its configured retries."""


class JudgeFatal(JudgeError):
    """A box filter cannot work for any image (bad API key, missing agent CLI)."""


class Judge(Protocol):
    @property
    def tokens(self) -> int | None: ...

    @property
    def answered(self) -> int: ...

    def ask(self, p: Project, path: Path, boxes: list[Box]) -> list[dict[str, float]]:
        """Score per class name (and `other` when the engine has it), one dict per box, in the order of `boxes`."""


def crop(image: Image.Image, box: Box) -> Image.Image:
    """Square view around `box` (2.5x its long side, at least 256 px), shrunk to 448 px; outside the photo is white."""
    x0, y0, x1, y1 = box
    side = max(max(x1 - x0, y1 - y0) * 2.5, 256)
    left, top = int((x0 + x1) / 2 - side / 2), int((y0 + y1) / 2 - side / 2)
    right, bottom = min(image.width, left + int(side)), min(image.height, top + int(side))
    part = image.crop((max(0, left), max(0, top), right, bottom))
    zoom = SIDE / side
    part = part.resize((max(1, round(part.width * zoom)), max(1, round(part.height * zoom))))
    canvas = Image.new("RGB", (SIDE, SIDE), "white")  # keep the aspect ratio: pad what is outside the photo
    ox, oy = round(max(0, -left) * zoom), round(max(0, -top) * zoom)
    canvas.paste(part, (ox, oy))
    ax, ay = ox - max(0, left) * zoom, oy - max(0, top) * zoom
    frame = [x0 * zoom + ax - 2, y0 * zoom + ay - 2, x1 * zoom + ax + 2, y1 * zoom + ay + 2]
    ImageDraw.Draw(canvas).rectangle(frame, outline=RED, width=2)
    return canvas


def png(img: Image.Image) -> bytes:
    out = io.BytesIO()
    img.save(out, "PNG")
    return out.getvalue()


def document(prompts: Prompts) -> str:
    lines = [f"{c.name}: {c.describe or c.name}" for c in prompts.classes.values()]
    return "\n".join([INTRO, *lines, f"other: {prompts.other}"])


def instruction(key: str) -> str:
    return f"What is inside the red rectangle of image {key}?"


def criteria(key: str, names: list[str]) -> dict[str, str]:
    return {n: f"The red rectangle of image {key} holds: {n}." for n in names}


def probabilities(data: dict, keys: Iterable[str], names: list[str]) -> list[dict[str, float]]:
    out: list[dict[str, float]] = []
    answers = data["answers"]
    if not isinstance(answers, dict):
        raise ValueError("answers must be a dict")
    for key in keys:
        raw = answers[key]["probabilities"]
        if not isinstance(raw, dict):
            raise ValueError(f"{key}: probabilities must be a dict")
        checked: dict[str, float] = {}
        for label, value in raw.items():
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise ValueError(f"{key}: probability {label!r} is not a number")
            f = float(value)
            if not math.isfinite(f) or not 0.0 <= f <= 1.0:
                raise ValueError(f"{key}: probability {label!r} is outside 0-1")
            checked[label] = f
        missing = [n for n in names if n not in checked]
        if not checked or (missing and sum(checked.values()) < 0.98):
            raise ValueError(f"{key}: incomplete probabilities")
        out.append({n: checked.get(n, 0.0) for n in names})
    return out


def signature(engine: str, model: str, prompts: Prompts, extra: str = "") -> str:
    """Changes whenever an answer cached under the old value would no longer be the same question."""
    described = [[c.name, c.describe] for c in prompts.classes.values()]
    source = json.dumps([engine, model, CROP_VERSION, described, prompts.other, extra])
    return hashlib.sha256(source.encode()).hexdigest()


def ask_cached(
    p: Project,
    path: Path,
    boxes: list[Box],
    suffix: str,
    signature: str,
    send: Callable[[Image.Image, list[Box]], list[dict[str, float]]],
    batch: int = BATCH,
) -> list[dict[str, float]]:
    """Answers per box in order; each finished batch is saved, so a failure keeps the work already paid for."""
    file = cache_file(p, path, suffix)
    key = [signature, stamp(path)]
    answers = read_cache(file, key)
    keys = [",".join(str(round(v)) for v in box) for box in boxes]
    missing = list({k: box for k, box in zip(keys, boxes, strict=True) if k not in answers}.items())
    image = load_image(path) if missing else None
    for start in range(0, len(missing), batch):
        part = missing[start : start + batch]
        for (box_key, _), answer in zip(part, send(cast(Image.Image, image), [box for _, box in part]), strict=True):
            answers[box_key] = answer
        write_cache(file, key, answers)
    return [answers[k] for k in keys]
