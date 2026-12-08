"""Boxes, tiles and duplicate removal."""

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
Det = tuple[float, Box]  # score, box

# passes of each mode as (columns, rows); the tiled modes also see the whole image
MODES = {"full": [(1, 1)], "2x2": [(1, 1), (2, 2)], "3x2": [(1, 1), (3, 2)]}
OVERLAP = 0.2


def _spans(n: int, k: int) -> list[tuple[int, int]]:
    size = n / (k - (k - 1) * OVERLAP)
    step = size * (1 - OVERLAP)
    return [(round(i * step), min(n, round(i * step + size))) for i in range(k)]


def tiles(w: int, h: int, cols: int, rows: int) -> list[tuple[int, int, int, int]]:
    return [(x0, y0, x1, y1) for x0, x1 in _spans(w, cols) for y0, y1 in _spans(h, rows)]


def is_cut(box: Box, tile: tuple[int, int, int, int], w: int, h: int) -> bool:
    """A box (tile coordinates) on an inner tile edge is partial: another pass covers the object."""
    x0, y0, x1, y1 = tile
    return (
        (x0 > 0 and box[0] < 3)
        or (y0 > 0 and box[1] < 3)
        or (x1 < w and box[2] > x1 - x0 - 3)
        or (y1 < h and box[3] > y1 - y0 - 3)
    )


def _area(a: Box) -> float:
    return (a[2] - a[0]) * (a[3] - a[1])


def _inter(a: Box, b: Box) -> float:
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def iou(a: Box, b: Box) -> float:
    i = _inter(a, b)
    return i / (_area(a) + _area(b) - i + 1e-9)


def merge(dets: list[Det]) -> list[Det]:
    """Best score first; drop boxes that overlap or sit inside a kept one."""
    keep: list[Det] = []
    for score, box in sorted(dets, key=lambda d: d[0], reverse=True):
        if all(iou(box, k) < 0.5 and _inter(box, k) / (min(_area(box), _area(k)) + 1e-9) < 0.8 for _, k in keep):
            keep.append((score, box))
    return keep


def cross_class(items: list[tuple[int, Det]]) -> list[tuple[int, Det]]:
    keep: list[tuple[int, Det]] = []
    for cls, det in sorted(items, key=lambda item: item[1][0], reverse=True):
        if all(cls == other or iou(det[1], kept[1]) < 0.8 for other, kept in keep):
            keep.append((cls, det))
    return keep
