"""An agent CLI as a box filter: up to 12 numbered crops on one sheet, percentages back as JSON."""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

from PIL import Image, ImageDraw

from anno_sam3.config import Project, Prompts
from anno_sam3.geometry import Box
from anno_sam3.judge import CROP_VERSION, JudgeError, ask_cached, crop, png

PER_SHEET = 12
COLUMNS = 4
CELL = 336


TEMPLATE = (
    "Labeling rules:\n<rules>\n{rules}\n</rules>\n\n"
    "Read the image file sheet.png in the current directory. It has {count} numbered tiles. Each tile is a "
    "close-up of a photo with ONE red rectangle marking a candidate. For each tile decide, using the rules "
    "above, how likely the red rectangle encloses a real object of each of these classes: {classes}. "
    "Judge each tile on its own. Reply with JSON only, mapping tile number to the percent chance (0-100) "
    "for each class, like {example}."
)


class AgentJudgeError(JudgeError):
    """The agent never gave a usable answer."""


class _BadReply(ValueError):
    pass


class AgentJudge:
    def __init__(self, cfg: dict, prompts: Prompts, rules: str, ask: Callable[[str, dict[str, bytes]], str]):
        self.cfg = cfg
        self.tokens: int | None = None  # an agent CLI does not report them
        self.answered = 0
        self._ask = ask
        self.rules = rules
        self.names = [c.name for i, c in prompts.classes.items() if c.sam3 and i not in prompts.ignore]
        command = cfg["commands"][cfg["engine"]]  # holds the model, so another model never reuses these answers
        layout = json.dumps([TEMPLATE, PER_SHEET, COLUMNS, CELL, self.names, command])
        extra = hashlib.sha256((rules + "\0" + layout).encode()).hexdigest()
        source = json.dumps([cfg["engine"], "agent", CROP_VERSION, extra])
        self.signature = hashlib.sha256(source.encode()).hexdigest()

    def ask(self, p: Project, path: Path, boxes: list[Box]) -> list[dict[str, float]]:
        """Score (0-1) per asked class, one dict per box, in the order of `boxes`."""
        return ask_cached(p, path, boxes, f".agent-{self.cfg['engine']}.json", self.signature, self._send, PER_SHEET)

    def _prompt(self, count: int) -> str:
        classes = ", ".join(f"`{n}`" for n in self.names)
        first = {n: 85 if k == 0 else 5 for k, n in enumerate(self.names)}
        example = json.dumps({"1": first, "2": dict.fromkeys(self.names, 0)})
        text = TEMPLATE.replace("{count}", str(count)).replace("{classes}", classes).replace("{example}", example)
        return text.replace("{rules}", self.rules)  # last, so braces inside the rules are left alone

    def _sheet(self, image: Image.Image, boxes: list[Box]) -> bytes:
        rows = (len(boxes) + COLUMNS - 1) // COLUMNS
        sheet = Image.new("RGB", (COLUMNS * CELL, rows * CELL), "white")
        for j, box in enumerate(boxes):
            tile = crop(image, box).resize((CELL, CELL))
            draw = ImageDraw.Draw(tile)
            draw.rectangle([0, 0, 40, 28], fill="black")
            draw.text((8, 7), str(j + 1), fill="white")
            sheet.paste(tile, ((j % COLUMNS) * CELL, (j // COLUMNS) * CELL))
        return png(sheet)

    def _scores(self, text: str, count: int) -> list[dict[str, float]]:
        try:
            data = json.loads(text[text.index("{") : text.rindex("}") + 1])
            out = []
            for j in range(count):
                tile = data[str(j + 1)]
                row = {}
                for name in self.names:
                    value = tile[name]
                    if isinstance(value, bool) or not isinstance(value, int | float) or not 0 <= value <= 100:
                        raise _BadReply(f"score {name} of tile {j + 1} is outside 0-100")
                    row[name] = value / 100
                out.append(row)
            return out
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise _BadReply(f"{type(e).__name__}: {e}") from None

    def _send(self, image: Image.Image, boxes: list[Box]) -> list[dict[str, float]]:
        files = {"sheet.png": self._sheet(image, boxes)}
        prompt = self._prompt(len(boxes))
        retries = self.cfg["retries"]
        for attempt in range(retries + 1):
            reply = self._ask(prompt, files)
            try:
                out = self._scores(reply, len(boxes))
            except _BadReply as e:
                if attempt == retries:
                    raise AgentJudgeError(
                        f"{self.cfg['engine']} gave no usable reply after {retries + 1} tries ({e}): "
                        f"{reply.strip()[:200]}"
                    ) from None
                continue
            self.answered += 1
            return out
        raise AssertionError("unreachable")
