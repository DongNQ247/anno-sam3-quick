"""Label the dataset, or draw a preview of the first images."""

import time
from collections import Counter
from pathlib import Path
from typing import cast

from PIL import ImageDraw, ImageFont

from anno_sam3 import config, env, files
from anno_sam3.config import ClassPrompt, Project, Prompts
from anno_sam3.detect import image_size, load_image, raw
from anno_sam3.geometry import Box, Det, cross_class, merge
from anno_sam3.judge import JUDGE_FLOOR, JudgeError, JudgeFatal

THRESHOLD = 0.4
MAX_JUDGE_FAILURES = 3


class _JudgeHealth:
    """Stop a run early when the judge is broken: at once on a fatal error, or after 3 failed images in a row."""

    def __init__(self, judge):
        self.judge = judge
        self.answered = judge.answered if judge is not None else 0
        self.streak = 0

    def succeeded(self) -> None:
        if self.judge is not None and self.judge.answered > self.answered:
            self.answered = self.judge.answered
            self.streak = 0

    def failed(self, error: Exception) -> str | None:
        if isinstance(error, JudgeFatal):
            return f"the judge cannot work: {error}"
        if self.judge is not None and self.judge.answered > self.answered:
            self.answered = self.judge.answered
        if not isinstance(error, JudgeError):
            return None
        self.streak += 1
        if self.streak >= MAX_JUDGE_FAILURES:
            return f"{MAX_JUDGE_FAILURES} images in a row failed in the judge (last: {error})"
        return None


def labeled(prompts: Prompts) -> dict[int, ClassPrompt]:
    """The classes that get labeled: those with SAM3 phrases that are not ignored."""
    out = {i: c for i, c in prompts.classes.items() if i not in prompts.ignore and c.sam3}
    if not out:
        raise ValueError("no class has SAM3 phrases: fix sam3 in prompts.yaml")
    return out


def detect_image(p: Project, sam, judge, path: Path, prompts: Prompts, threshold: float) -> list[tuple[int, Det]]:
    classes = labeled(prompts)
    boxes = raw(p, sam, path, {phrase for c in classes.values() for phrase in c.sam3})
    per_class: dict[int, list[Det]] = {}
    for i, c in classes.items():
        dets = merge([d for phrase in c.sam3 for d in boxes[phrase]])
        per_class[i] = [d for d in dets if d[0] >= JUDGE_FLOOR] if judge is not None else dets
    scores: dict[Box, dict[str, float]] = {}
    if judge is not None:
        unique = list(dict.fromkeys(box for dets in per_class.values() for _, box in dets))
        if unique:
            scores = dict(zip(unique, judge.ask(p, path, unique), strict=True))
    found: list[tuple[int, Det]] = []
    for i, c in classes.items():
        dets = per_class[i]
        if judge is not None:
            dets = [(0.5 * s + 0.5 * scores[box][c.name], box) for s, box in dets]
        found += [(i, d) for d in dets if d[0] >= threshold]
    return cross_class(found)


def _yolo(found: list[tuple[int, Det]], size: tuple[int, int]) -> str:
    w, h = size
    lines = []
    for cls, (_, box) in found:
        x0, x1 = (min(max(v, 0), w) / w for v in (box[0], box[2]))
        y0, y1 = (min(max(v, 0), h) / h for v in (box[1], box[3]))
        lines.append(f"{cls} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}\n")
    return "".join(lines)


def _notices(judge, prompts: Prompts, threshold: float) -> None:
    """What produced these boxes, and what was left out."""
    score = "blend of SAM3 and judge" if judge is not None else "SAM3"
    print(f"Threshold: {threshold:.2f} on the {score} score (change with --threshold)")
    classes = labeled(prompts)
    skipped = [c.name for i, c in prompts.classes.items() if i not in classes]
    if skipped:
        print(f"Not labeled: {', '.join(skipped)}")


def run(p: Project, sam, judge, prompts: Prompts, threshold: float = THRESHOLD) -> int:
    start = time.monotonic()
    classes = labeled(prompts)
    pending = []
    for path in files.images(p.images):
        if files.label(p.labels, path.name).exists():
            (p.errors / f"{path.name}.txt").unlink(missing_ok=True)
        else:
            pending.append(path)
    if pending:
        sam.load()  # a model that cannot load stops the run instead of failing every image
    done, failed = 0, 0
    count: Counter[int] = Counter()
    health = _JudgeHealth(judge)
    for n, path in enumerate(pending, 1):
        error = p.errors / f"{path.name}.txt"
        try:
            found = detect_image(p, sam, judge, path, prompts, threshold)
            text = _yolo(found, image_size(path))
            if files.write_new(files.label(p.labels, path.name), text):
                done += 1
                count.update(cls for cls, _ in found)
            error.unlink(missing_ok=True)
            print(f"{n}/{len(pending)} {path.name}: {len(found)} box", flush=True)
            health.succeeded()
        except Exception as e:  # one bad image must not stop the rest
            failed += 1
            masked = env.mask(str(e), config.key_names(p))
            files.write(error, f"{type(e).__name__}: {masked}\n")
            print(f"{n}/{len(pending)} {path.name}: error: {masked}", flush=True)
            if reason := health.failed(e):
                reason = env.mask(reason, config.key_names(p))
                print(f"Stopped: {reason} (check with anno-sam3 doctor --online)", flush=True)
                break
    print(f"\nLabeled images: {done}")
    for i, c in classes.items():
        print(f"  {c.name}: {count[i]} box")
    print(f"Failed images: {failed}" + (f" (see {p.errors})" if failed else ""))
    if judge is not None:
        print(f"Judge tokens: {'not reported' if judge.tokens is None else judge.tokens}")
    print(f"Time: {time.monotonic() - start:.1f} s")
    _notices(judge, prompts, threshold)
    return 1 if failed else 0


def preview(p: Project, sam, judge, prompts: Prompts, n: int, threshold: float = THRESHOLD) -> int:
    labeled(prompts)  # fail before loading the model
    chosen = files.images(p.images)[:n]
    if chosen:
        sam.load()
    p.preview.mkdir(parents=True, exist_ok=True)
    failed = 0
    health = _JudgeHealth(judge)
    for path in chosen:
        try:
            found = detect_image(p, sam, judge, path, prompts, threshold)
            image = load_image(path)
            draw = ImageDraw.Draw(image)
            width = max(2, max(image.size) // 600)
            font = cast(ImageFont.FreeTypeFont, ImageFont.load_default(max(12, max(image.size) // 80)))
            for cls, (score, box) in found:
                draw.rectangle(box, outline=(230, 40, 40), width=width)
                text = f"{prompts.classes[cls].name} {score:.2f}"
                draw.text((box[0], max(0, box[1] - font.size - 2)), text, fill=(230, 40, 40), font=font)
            image.save(p.preview / path.name)
            print(f"{path.name}: {len(found)} box")
            health.succeeded()
        except Exception as e:  # one bad image must not stop the rest
            failed += 1
            print(f"{path.name}: error: {env.mask(str(e), config.key_names(p))}")
            if reason := health.failed(e):
                reason = env.mask(reason, config.key_names(p))
                print(f"Stopped: {reason} (check with anno-sam3 doctor --online)", flush=True)
                break
    print(f"Preview images: {p.preview}")
    if judge is not None:
        print(f"Judge tokens: {'not reported' if judge.tokens is None else judge.tokens}")
    _notices(judge, prompts, threshold)
    return 1 if failed else 0
