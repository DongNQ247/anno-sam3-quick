"""What every box filter shares: crops, class descriptions, per-image cache, batching, and the choice of engine."""

import hashlib
import io
import json
import os
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Protocol

from PIL import Image, ImageDraw

from anno_sam3 import config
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
    tokens: int | None
    answered: int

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
    return [{n: float(data["answers"][key]["probabilities"].get(n, 0.0)) for n in names} for key in keys]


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
        for (box_key, _), answer in zip(part, send(image, [box for _, box in part]), strict=True):
            answers[box_key] = answer
        write_cache(file, key, answers)
    return [answers[k] for k in keys]


def _key(cfg: dict) -> None:
    if not os.environ.get(cfg["key_env"]):
        raise ValueError(f"{cfg['key_env']} is not set: run anno-sam3 init")


def make(p: Project, prompts: Prompts) -> Judge | None:
    """The configured box filter; None when `judge.engine` is none."""
    section = config.judge_config(p)
    engine = section["engine"]
    if engine not in config.JUDGE_ENGINES:
        raise ValueError(f"invalid judge.engine '{engine}': choose one of {', '.join(config.JUDGE_ENGINES)}")
    if engine == "none":
        return None
    if engine in config.HTTP_JUDGES:
        _key(section[engine])
    if engine == "jev":
        from anno_sam3.jev import Jev

        return Jev(section["jev"], prompts)
    if engine == "gemini":
        from anno_sam3.gemini import Gemini

        return Gemini(section["gemini"], prompts)
    from anno_sam3 import agent as agent_cli
    from anno_sam3.agent_judge import AgentJudge

    agent = section["agent"]
    if engine not in agent["commands"]:
        raise ValueError(f"judge.engine '{engine}' is not in judge.agent.commands: {', '.join(agent['commands'])}")
    cfg = {"engine": engine, "timeout": agent["timeout"], "retries": agent["retries"], "commands": agent["commands"]}

    def ask(prompt: str, files: dict[str, bytes]) -> str:
        try:
            return agent_cli.ask(cfg, prompt, files, section="judge")
        except agent_cli.AgentNotFound as e:
            raise JudgeFatal(str(e)) from e
        except agent_cli.AgentError as e:
            raise JudgeError(str(e)) from e

    return AgentJudge(cfg, prompts, p.label_md.read_text(encoding="utf-8"), ask)
