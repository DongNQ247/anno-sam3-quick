"""Jev scores each candidate box from a crop around it; answers are cached per image."""

import hashlib
import io
import json
import os
from pathlib import Path

from PIL import Image, ImageDraw
from typesafe_sdk import Choice, RetryPolicy, TypeSafeClient, TypeSafeError
from typesafe_sdk import Image as JevImage

from anno_sam3.config import Project, Prompts
from anno_sam3.detect import cache_file, load_image, read_cache, stamp, write_cache
from anno_sam3.geometry import Box

BATCH = 8
NO_RETRY = {401, 403, 413}
INTRO = (
    "Each image c<id> is a crop of a photo; a red rectangle marks one candidate region. "
    "Judge only what is inside the red rectangle, using the surroundings as context."
)


class JevError(Exception):
    """A Jev request failed after its configured retries."""


def crop(image: Image.Image, box: Box) -> bytes:
    x0, y0, x1, y1 = box
    side = max(max(x1 - x0, y1 - y0) * 2.5, 256)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left, top = max(0, int(cx - side / 2)), max(0, int(cy - side / 2))
    right, bottom = min(image.width, int(cx + side / 2)), min(image.height, int(cy + side / 2))
    part = image.crop((left, top, right, bottom))
    zoom = 448 / max(part.size)
    part = part.resize((max(280, round(part.width * zoom)), max(280, round(part.height * zoom))))
    zx, zy = part.width / (right - left), part.height / (bottom - top)
    frame = [(x0 - left) * zx - 2, (y0 - top) * zy - 2, (x1 - left) * zx + 2, (y1 - top) * zy + 2]
    ImageDraw.Draw(part).rectangle(frame, outline=(230, 40, 40), width=2)
    out = io.BytesIO()
    part.save(out, "PNG")
    return out.getvalue()


class Jev:
    def __init__(self, cfg: dict, prompts: Prompts, client=None):
        self.cfg = cfg
        self.client = client
        self.tokens = 0
        self.names = [c.name for c in prompts.classes.values()] + ["other"]
        lines = [f"{c.name}: {c.describe or c.name}" for c in prompts.classes.values()]
        self.document = "\n".join([INTRO, *lines, f"other: {prompts.other}"])
        source = json.dumps([cfg["model"], [[c.name, c.describe] for c in prompts.classes.values()], prompts.other])
        self.signature = hashlib.sha256(source.encode()).hexdigest()

    def ask(self, p: Project, path: Path, boxes: list[Box]) -> list[dict[str, float]]:
        """Probability per class name and `other`, one dict per box, in the order of `boxes`."""
        file = cache_file(p, path, ".jev.json")
        key = [self.signature, stamp(path)]
        answers = read_cache(file, key)
        keys = [",".join(str(round(v)) for v in box) for box in boxes]
        missing = list({k: box for k, box in zip(keys, boxes, strict=True) if k not in answers}.items())
        image = load_image(path) if missing else None
        for start in range(0, len(missing), BATCH):
            batch = missing[start : start + BATCH]
            for (box_key, _), answer in zip(batch, self._send(image, [box for _, box in batch]), strict=True):
                answers[box_key] = answer
            write_cache(file, key, answers)
        return [answers[k] for k in keys]

    def _client(self):
        if self.client is None:
            self.client = TypeSafeClient(
                api_key=os.environ[self.cfg["key_env"]],
                model=self.cfg["model"],
                timeout=self.cfg["timeout"],
                retry=RetryPolicy(max_retries=0),
                headers={"TypeSafe-Danger-Zone-Images": "true"},
            )
        return self.client

    def _send(self, image: Image.Image, boxes: list[Box]) -> list[dict[str, float]]:
        state: dict = {"document": self.document}
        questions = {}
        for j, box in enumerate(boxes):
            key = f"c{j}"
            state[key] = JevImage(crop(image, box))
            questions[key] = Choice(
                instructions=f"What is inside the red rectangle of image {key}?",
                criteria={n: f"The red rectangle of image {key} holds: {n}." for n in self.names},
            )
        try:
            client = self._client()
            for attempt in range(1 + self.cfg["retries"]):
                try:
                    data = client.system_one(state=state, questions=questions).model_dump(mode="json")
                    break
                except TypeSafeError as e:
                    if getattr(e, "status", None) in NO_RETRY or attempt == self.cfg["retries"]:
                        raise
            usage = data.get("usage") or {}
            self.tokens += (usage.get("input_tokens") or 0) + (usage.get("output_tokens") or 0)
            return [
                {n: float(data["answers"][key]["probabilities"].get(n, 0.0)) for n in self.names} for key in questions
            ]
        except (TypeSafeError, KeyError, TypeError) as e:
            raise JevError(f"Jev lỗi: {e}") from e
