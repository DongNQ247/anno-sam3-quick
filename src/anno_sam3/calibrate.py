"""Pick phrases, tiling, threshold and box filter per class on the hand-labeled samples."""

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path

import yaml

from anno_sam3 import files
from anno_sam3.config import Project, Prompts, load_prompts
from anno_sam3.detect import fresh, load_image, raw
from anno_sam3.geometry import MODES, Box, Det, iou, merge
from anno_sam3.judge import JUDGE_FLOOR, identity

THRESHOLDS = [i / 100 for i in range(10, 81, 5)]
JUDGE_GAIN = 0.02


@dataclass
class Choice:
    phrases: list[str]
    mode: str
    threshold: float
    judge: bool
    objects: int
    tp: int
    fp: int


def f1(choice: Choice) -> float:
    return 2 * choice.tp / (choice.tp + choice.fp + choice.objects)


def read_labels(path: Path, size: tuple[int, int], classes: dict[int, str]) -> list[tuple[int, Box]]:
    """YOLO boxes or polygons as pixel boxes."""
    w, h = size
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts:
            continue
        try:
            cls, values = int(parts[0]), [float(v) for v in parts[1:]]
        except ValueError as e:
            raise ValueError(f"{path.name}: dòng không đọc được: {line}") from e
        if cls not in classes:
            raise ValueError(f"{path.name}: class {cls} không có trong data.yaml")
        if len(values) == 4:
            cx, cy, bw, bh = values
            x0, x1, y0, y1 = cx - bw / 2, cx + bw / 2, cy - bh / 2, cy + bh / 2
        elif len(values) >= 6 and len(values) % 2 == 0:
            x0, x1 = min(values[0::2]), max(values[0::2])
            y0, y1 = min(values[1::2]), max(values[1::2])
        else:
            raise ValueError(f"{path.name}: dòng không đọc được: {line}")
        out.append((cls, (x0 * w, y0 * h, x1 * w, y1 * h)))
    return out


def score(
    preds: dict[str, list[Det]], truth: dict[str, list[Box]], ignore: dict[str, list[Box]]
) -> tuple[int, int, int]:
    """(true positives, false positives, objects); a miss on an ignored region is not counted."""
    tp = fp = 0
    for name, dets in preds.items():
        free = list(truth.get(name, []))
        for _, box in sorted(dets, key=lambda d: d[0], reverse=True):
            best = max(free, key=lambda t: iou(box, t), default=None)
            if best is not None and iou(box, best) >= 0.5:
                free.remove(best)
                tp += 1
            elif not any(iou(box, other) >= 0.5 for other in ignore.get(name, [])):
                fp += 1
    return tp, fp, sum(map(len, truth.values()))


def fingerprint(prompts: Prompts) -> str:
    classes = [[i, c.name, c.sam3, c.describe] for i, c in sorted(prompts.classes.items())]
    source = ["v2", classes, sorted(prompts.ignore), prompts.other]
    return hashlib.sha256(json.dumps(source).encode()).hexdigest()[:16]


def _best_threshold(merged: dict, truth: dict, ignore: dict, phrases: list[str], mode: str, judge: bool) -> Choice:
    options = []
    for threshold in THRESHOLDS:
        kept = {name: [d for d in dets if d[0] >= threshold] for name, dets in merged.items()}
        tp, fp, objects = score(kept, truth, ignore)
        options.append(Choice(phrases, mode, threshold, judge, objects, tp, fp))
    return max(options, key=lambda c: (f1(c), c.threshold))


def _merged(boxes: dict, mode: str, phrases: list[str]) -> dict[str, list[Det]]:
    return {name: merge([d for phrase in phrases for d in found[mode][phrase]]) for name, found in boxes.items()}


def _search(boxes: dict, truth: dict, ignore: dict, all_phrases: list[str]) -> Choice:
    options = []
    for mode in MODES:
        for k in range(1, len(all_phrases) + 1):
            for subset in combinations(all_phrases, k):
                phrases = list(subset)
                options.append(_best_threshold(_merged(boxes, mode, phrases), truth, ignore, phrases, mode, False))
    passes = {mode: sum(cols * rows for cols, rows in layouts) for mode, layouts in MODES.items()}
    return max(options, key=lambda c: (f1(c), -passes[c.mode], -len(c.phrases), c.threshold))


def _with_judge(
    p: Project, judge, paths: dict, boxes: dict, truth: dict, ignore: dict, name: str, base: Choice
) -> Choice:
    combined = {}
    for image, dets in _merged(boxes, base.mode, base.phrases).items():
        asked = [d for d in dets if d[0] >= JUDGE_FLOOR]
        answers = judge.ask(p, paths[image], [box for _, box in asked]) if asked else []
        combined[image] = [(0.5 * s + 0.5 * a[name], box) for (s, box), a in zip(asked, answers, strict=True)]
    return _best_threshold(combined, truth, ignore, base.phrases, base.mode, True)


def _line(c: Choice) -> str:
    precision = c.tp / (c.tp + c.fp) if c.tp + c.fp else 0.0
    return (
        f"vật mẫu {c.objects}, tp {c.tp}, fp {c.fp}, recall {c.tp / c.objects:.2f}, precision {precision:.2f}, "
        f"cụm {c.phrases}, mode {c.mode}, ngưỡng {c.threshold:.2f}"
    )


def calibrate(p: Project, sam, judge) -> dict[int, Choice]:
    found = files.images(p.samples_images) if p.samples_images.is_dir() else []
    labeled = [f for f in found if files.label(p.samples_labels, f.name).exists()]
    if not labeled:
        raise ValueError("Không có ảnh mẫu đã gán nhãn trong samples/images và samples/labels")
    for f in found:
        if f not in labeled:
            print(f"Bỏ qua ảnh mẫu thiếu file nhãn: {f.name}")
    prompts = load_prompts(p)
    targets = {i: c for i, c in prompts.classes.items() if c.sam3 and i not in prompts.ignore}
    phrases = {phrase for c in targets.values() for phrase in c.sam3}

    # read every label before the slow part, so a bad file stops the command at once
    labels = {}
    for f in labeled:
        labels[f.name] = read_labels(files.label(p.samples_labels, f.name), load_image(f).size, p.classes)
    paths = {f.name: f for f in labeled}
    boxes, seconds, measured = {}, 0.0, 0
    for n, path in enumerate(labeled, 1):
        measure = bool(phrases) and fresh(p, sam, path)
        if measure:
            sam.load()  # loading the model is not part of the time per image
        start = time.monotonic()
        boxes[path.name] = raw(p, sam, path, set(MODES), phrases)
        if measure:
            seconds += time.monotonic() - start
            measured += 1
        print(f"SAM3 {n}/{len(labeled)}: {path.name}", flush=True)

    ignore = {name: [box for cls, box in rows if cls in prompts.ignore] for name, rows in labels.items()}
    choices: dict[int, Choice] = {}
    weak: list[int] = []  # never found by any setting: run uses the defaults and keeps warning
    print("\nKết quả hiệu chỉnh")
    for i, c in prompts.classes.items():
        if i in prompts.ignore and not c.sam3:
            print(f"{c.name}: không có cụm, lớp bỏ qua, không được gán")
            continue
        if not c.sam3:
            print(f"{c.name}: không có cụm cho SAM3, không được gán, cần gán tay")
            continue
        if i in prompts.ignore:
            print(f"{c.name}: thuộc ignore_classes, không được gán")
            continue
        truth = {name: [box for cls, box in rows if cls == i] for name, rows in labels.items()}
        if not any(truth.values()):
            print(f"{c.name}: không có vật mẫu, dùng mặc định (mọi cụm, 2x2, ngưỡng 0.5, không bộ lọc)")
            continue
        best = _search(boxes, truth, ignore, c.sam3)
        if not best.tp:
            weak.append(i)
            print(f"{c.name}: vật mẫu {best.objects}, tp 0: không cấu hình nào tìm được vật, dùng mặc định")
        elif judge is None:
            print(f"{c.name}: {_line(best)}")
        else:
            other = _with_judge(p, judge, paths, boxes, truth, ignore, c.name, best)
            print(f"{c.name} không bộ lọc: {_line(best)}")
            print(f"{c.name} có bộ lọc: {_line(other)}")
            if f1(other) - f1(best) >= JUDGE_GAIN - 1e-9:
                best = other
            print(f"{c.name}: {'dùng' if best.judge else 'không dùng'} bộ lọc")
        if best.tp:
            choices[i] = best
        if best.objects < 10:
            print(f"  Cảnh báo: {c.name} có dưới 10 vật mẫu, số đo không đáng tin")
        if best.tp / best.objects < 0.5:
            print(f"  Cảnh báo: {c.name} recall < 0.5: SAM3 làm kém, cần gán tay")

    data = {"fingerprint": fingerprint(prompts), "judge_id": identity(p)}
    data["classes"] = {i: asdict(c) for i, c in choices.items()}
    data["weak"] = weak
    files.write(p.calibration_yaml, yaml.safe_dump(data, allow_unicode=True, sort_keys=False))
    print("Số đo được chọn trên chính ảnh mẫu nên lạc quan hơn thực tế")
    total = len(files.images(p.images)) if p.images.is_dir() else 0
    if measured and total:
        minutes = seconds / measured * total / 60
        note = "đo khi chạy mọi cách cắt, chưa tính bộ lọc"
        print(f"Ước tính cả bộ {total} ảnh: tối đa khoảng {minutes:.0f} phút SAM3 ({note})")
    if judge is not None:
        print(f"Token bộ lọc: {judge.tokens}")
    return choices
