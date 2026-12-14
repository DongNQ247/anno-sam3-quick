"""Score the labels of an acceptance project against the ground truth: score_acceptance.py <project dir>."""

import sys
from pathlib import Path

from anno_sam3.detect import load_image
from anno_sam3.geometry import Box, Det, iou

TRUTH = Path.home() / "workspace/data/demo1/labels"
CLASSES = {0: "pothole", 1: "manhole", 2: "drain", 3: "unsure"}
UNSURE = 3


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
            raise ValueError(f"{path.name}: unreadable line: {line}") from e
        if cls not in classes:
            raise ValueError(f"{path.name}: class {cls} is not in data.yaml")
        if len(values) == 4:
            cx, cy, bw, bh = values
            x0, x1, y0, y1 = cx - bw / 2, cx + bw / 2, cy - bh / 2, cy + bh / 2
        elif len(values) >= 6 and len(values) % 2 == 0:
            x0, x1 = min(values[0::2]), max(values[0::2])
            y0, y1 = min(values[1::2]), max(values[1::2])
        else:
            raise ValueError(f"{path.name}: unreadable line: {line}")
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


def of_class(labels: dict, cls: int) -> dict:
    return {k: [b for c, b in v if c == cls] for k, v in labels.items()}


def main(run: Path) -> None:
    images = sorted((run / "datasets/images").glob("*.jpg"))
    truth, pred = {}, {}
    for f in images:
        label = run / "datasets/labels" / f"{f.stem}.txt"
        if label.exists():
            size = load_image(f).size
            truth[f.stem] = read_labels(TRUTH / label.name, size, CLASSES)
            pred[f.stem] = read_labels(label, size, CLASSES)
    print(f"{run.name}: {len(pred)}/{len(images)} ảnh đã gán")
    for cls in (0, 1, 2):
        boxes = {k: [(1.0, b) for b in v] for k, v in of_class(pred, cls).items()}
        tp, fp, n = score(boxes, of_class(truth, cls), of_class(truth, UNSURE))
        p, r = tp / (tp + fp) if tp + fp else 0, tp / n if n else 0
        f1 = 2 * p * r / (p + r) if p + r else 0
        print(f"  {CLASSES[cls]:8} vật {n:3} tp {tp:3} fp {fp:3} P {p:.2f} R {r:.2f} F1 {f1:.2f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
