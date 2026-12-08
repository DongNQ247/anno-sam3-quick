from anno_sam3.geometry import MODES, cross_class, iou, is_cut, merge, tiles


def test_tiles_cover_and_overlap():
    t = tiles(1000, 500, 2, 2)
    assert t[0] == (0, 0, 556, 278) and t[-1] == (444, 222, 1000, 500)
    assert tiles(1000, 500, 1, 1) == [(0, 0, 1000, 500)]
    assert all((1, 1) in layouts for layouts in MODES.values())


def test_cut_only_on_inner_edges():
    assert is_cut((0, 10, 50, 50), (444, 0, 1000, 278), 1000, 500)
    assert not is_cut((0, 0, 50, 50), (0, 0, 556, 278), 1000, 500)
    assert is_cut((10, 10, 555, 50), (0, 0, 556, 278), 1000, 500)


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) > 0.999
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0


def test_merge_drops_overlap_and_contained():
    dets = [(0.9, (0, 0, 100, 100)), (0.8, (5, 0, 105, 100)), (0.7, (10, 10, 40, 40)), (0.6, (200, 200, 250, 250))]
    assert [s for s, _ in merge(dets)] == [0.9, 0.6]


def test_cross_class_keeps_higher_score_only_across_classes():
    box, near = (0, 0, 100, 100), (0, 0, 100, 90)
    items = [(0, (0.6, box)), (1, (0.8, near)), (1, (0.7, box))]
    assert cross_class(items) == [(1, (0.8, near)), (1, (0.7, box))]
