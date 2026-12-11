"""Label the dataset, or draw a preview of the first images."""

import time
from collections import Counter
from pathlib import Path

import yaml
from PIL import ImageDraw, ImageFont

from anno_sam3 import files
from anno_sam3.calibrate import Choice, fingerprint
from anno_sam3.config import Project, Prompts
from anno_sam3.detect import load_image, raw
from anno_sam3.geometry import MODES, Det, cross_class, merge
from anno_sam3.judge import JUDGE_FLOOR, identity


def plan(p: Project, prompts: Prompts) -> dict[int, Choice]:
    """Settings of every class that gets labeled: calibrated, or the default."""
    saved: dict = {}
    if p.calibration_yaml.exists():
        data = yaml.safe_load(p.calibration_yaml.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("fingerprint") != fingerprint(prompts):
            raise ValueError("calibration.yaml does not match prompts.yaml: run anno-sam3 calibrate again")
        if data.get("judge_id") != identity(p):
            raise ValueError(
                f"calibration.yaml was made for judge '{data.get('judge_id')}', the judge is now '{identity(p)}': "
                "run anno-sam3 calibrate again"
            )
        saved = data.get("classes") or {}
    out = {}
    for i, c in prompts.classes.items():
        if i in prompts.ignore or not c.sam3:
            continue
        try:
            out[i] = Choice(**saved[i]) if i in saved else Choice(list(c.sam3), "2x2", 0.5, False, 0, 0, 0)
        except TypeError as e:
            raise ValueError("calibration.yaml has the wrong format: run anno-sam3 calibrate again") from e
        if out[i].mode not in MODES:
            raise ValueError("calibration.yaml has the wrong format: run anno-sam3 calibrate again")
    return out


def _checked_plan(p: Project, judge, prompts: Prompts) -> dict[int, Choice]:
    choices = plan(p, prompts)
    if not choices:
        raise ValueError("no class has SAM3 phrases: fix sam3 in prompts.yaml")
    needs = [prompts.classes[i].name for i, c in choices.items() if c.judge]
    if needs and judge is None:
        raise ValueError(
            f"calibration uses the judge for {', '.join(needs)} but judge.engine is none: set judge.engine in "
            "config.json or run anno-sam3 calibrate again"
        )
    return choices


def detect_image(
    p: Project, sam, judge, path: Path, choices: dict[int, Choice], prompts: Prompts
) -> list[tuple[int, Det]]:
    modes = {c.mode for c in choices.values()}
    phrases = {phrase for c in choices.values() for phrase in c.phrases}
    boxes = raw(p, sam, path, modes, phrases)
    found: list[tuple[int, Det]] = []
    for i, c in choices.items():
        dets = merge([d for phrase in c.phrases for d in boxes[c.mode][phrase]])
        if c.judge:
            dets = [d for d in dets if d[0] >= JUDGE_FLOOR]
            answers = judge.ask(p, path, [box for _, box in dets]) if dets else []
            name = prompts.classes[i].name
            dets = [(0.5 * s + 0.5 * a[name], box) for (s, box), a in zip(dets, answers, strict=True)]
        found += [(i, d) for d in dets if d[0] >= c.threshold]
    return cross_class(found)


def _yolo(found: list[tuple[int, Det]], size: tuple[int, int]) -> str:
    w, h = size
    lines = []
    for cls, (_, box) in found:
        x0, x1 = (min(max(v, 0), w) / w for v in (box[0], box[2]))
        y0, y1 = (min(max(v, 0), h) / h for v in (box[1], box[3]))
        lines.append(f"{cls} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}\n")
    return "".join(lines)


def _notices(p: Project, judge, prompts: Prompts, choices: dict[int, Choice]) -> None:
    """What the user must know about how far these labels can be trusted."""
    names = {i: c.name for i, c in prompts.classes.items()}
    skipped = [name for i, name in names.items() if i not in choices]
    if skipped:
        print(f"Not labeled: {', '.join(skipped)}")
    uncalibrated = [names[i] for i, c in choices.items() if not c.objects]
    if not p.calibration_yaml.exists():
        print("Warning: not calibrated (no calibration.yaml); using every phrase, 2x2, threshold 0.5")
    elif uncalibrated:
        print(f"Warning: not calibrated, using defaults: {', '.join(uncalibrated)}")
    without = [names[i] for i, c in choices.items() if not c.judge]
    if judge is not None and without:
        print(f"The judge is on but not used for: {', '.join(without)} (used only where calibrate found it helps; "
              "if you turned the judge on after calibrating, run anno-sam3 calibrate again)")
    never_found = []
    if p.calibration_yaml.exists():
        never_found = yaml.safe_load(p.calibration_yaml.read_text(encoding="utf-8")).get("weak") or []
    weak = [names[i] for i, c in choices.items() if i in never_found or (c.objects and c.tp / c.objects < 0.5)]
    if weak:
        print(f"Weak classes (recall < 0.5 in calibration, label them by hand): {', '.join(weak)}")


def run(p: Project, sam, judge, prompts: Prompts) -> int:
    start = time.monotonic()
    choices = _checked_plan(p, judge, prompts)
    pending = []
    for path in files.images(p.images):
        if files.label(p.labels, path.name).exists():
            (p.errors / f"{path.name}.txt").unlink(missing_ok=True)
        else:
            pending.append(path)
    if pending:
        sam.load()  # a model that cannot load stops the run instead of failing every image
    done, failed, count = 0, 0, Counter()
    for n, path in enumerate(pending, 1):
        error = p.errors / f"{path.name}.txt"
        try:
            found = detect_image(p, sam, judge, path, choices, prompts)
            text = _yolo(found, load_image(path).size)
            if files.write_new(files.label(p.labels, path.name), text):
                done += 1
                count.update(cls for cls, _ in found)
            error.unlink(missing_ok=True)
            print(f"{n}/{len(pending)} {path.name}: {len(found)} box", flush=True)
        except Exception as e:  # one bad image must not stop the rest
            failed += 1
            files.write(error, f"{type(e).__name__}: {e}\n")
            print(f"{n}/{len(pending)} {path.name}: error: {e}", flush=True)
    print(f"\nLabeled images: {done}")
    for i in choices:
        print(f"  {prompts.classes[i].name}: {count[i]} box")
    print(f"Failed images: {failed}" + (f" (see {p.errors})" if failed else ""))
    if judge is not None:
        print(f"Judge tokens: {judge.tokens}")
    print(f"Time: {time.monotonic() - start:.1f} s")
    _notices(p, judge, prompts, choices)
    return 1 if failed else 0


def preview(p: Project, sam, judge, prompts: Prompts, n: int) -> int:
    choices = _checked_plan(p, judge, prompts)
    chosen = files.images(p.images)[:n]
    if chosen:
        sam.load()
    p.preview.mkdir(parents=True, exist_ok=True)
    failed = 0
    for path in chosen:
        try:
            found = detect_image(p, sam, judge, path, choices, prompts)
            image = load_image(path)
            draw = ImageDraw.Draw(image)
            width = max(2, max(image.size) // 600)
            font = ImageFont.load_default(max(12, max(image.size) // 80))
            for cls, (score, box) in found:
                draw.rectangle(box, outline=(230, 40, 40), width=width)
                text = f"{prompts.classes[cls].name} {score:.2f}"
                draw.text((box[0], max(0, box[1] - font.size - 2)), text, fill=(230, 40, 40), font=font)
            image.save(p.preview / path.name)
            print(f"{path.name}: {len(found)} box")
        except Exception as e:  # one bad image must not stop the rest
            failed += 1
            print(f"{path.name}: error: {e}")
    print(f"Preview images: {p.preview}")
    if judge is not None:
        print(f"Judge tokens: {judge.tokens}")
    _notices(p, judge, prompts, choices)
    return 1 if failed else 0
