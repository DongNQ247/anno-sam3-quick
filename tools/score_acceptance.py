import sys
from pathlib import Path
from PIL import ImageOps, Image
from anno_sam3.calibrate import read_labels, score
W = Path.home() / "workspace"
run = Path(sys.argv[1])
classes = {0: "pothole", 1: "manhole", 2: "drain", 3: "unsure"}
gt = W / "data/demo1/labels"
images = sorted((run / "datasets/images").glob("*.jpg"))
truth, pred = {}, {}
for f in images:
    label = run / "datasets/labels" / f"{f.stem}.txt"
    if not label.exists():
        continue
    size = ImageOps.exif_transpose(Image.open(f)).size
    truth[f.stem] = read_labels(gt / f"{f.stem}.txt", size, classes)
    pred[f.stem] = read_labels(label, size, classes)
print(f"{run.name}: {len(pred)}/{len(images)} ảnh đã gán")
for c in (0, 1, 2):
    pick = lambda d, c=c: {k: [b for i, b in v if i == c] for k, v in d.items()}
    tp, fp, n = score({k: [(1.0, b) for b in v] for k, v in pick(pred).items()}, pick(truth), {k: [b for i, b in v if i == 3] for k, v in truth.items()})
    p, r = tp / (tp + fp) if tp + fp else 0, tp / n if n else 0
    print(f"  {classes[c]:8} vật {n:3} tp {tp:3} fp {fp:3} P {p:.2f} R {r:.2f} F1 {2 * p * r / (p + r) if p + r else 0:.2f}")
