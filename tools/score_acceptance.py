"""Score the labels of an acceptance project against the ground truth: score_acceptance.py <project dir>."""

import sys
from pathlib import Path

from anno_sam3.calibrate import read_labels, score
from anno_sam3.detect import load_image

TRUTH = Path.home() / "workspace/data/demo1/labels"
CLASSES = {0: "pothole", 1: "manhole", 2: "drain", 3: "unsure"}
UNSURE = 3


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
