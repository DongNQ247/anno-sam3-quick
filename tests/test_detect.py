import os

import pytest
from conftest import FakeSam
from PIL import Image

from anno_sam3.cache import cache_file, stamp, write_cache
from anno_sam3.detect import Sam3, image_size, load_image, raw


def test_raw_encodes_once_per_tile_and_caches(project, fake_sam, image_file):
    raw(project, fake_sam, image_file, {"a", "b"})
    assert fake_sam.encodes == 5 and fake_sam.finds == 10
    raw(project, fake_sam, image_file, {"a"})
    assert fake_sam.encodes == 5


def test_raw_offsets_boxes_and_drops_cut_ones(project, image_file):
    # one box well inside every tile, one touching the left edge of every tile
    sam = FakeSam(lambda tile, phrase: [(0.9, (100, 100, 150, 150)), (0.5, (0, 100, 50, 150))])
    out = raw(project, sam, image_file, {"a"})
    two = out["a"]
    assert (0.9, (544, 322, 594, 372)) in two  # offset by the last tile
    assert len(two) == 2 + 4 + 2  # full image, four inner boxes, edge box only in the two left tiles


def test_cache_dropped_when_checkpoint_or_image_changes(project, fake_sam, image_file):
    raw(project, fake_sam, image_file, {"a"})
    fake_sam.signature = "other"
    raw(project, fake_sam, image_file, {"a"})
    assert fake_sam.encodes == 10
    os.utime(image_file, ns=(1, 1))
    raw(project, fake_sam, image_file, {"a"})
    assert fake_sam.encodes == 15


def test_cache_written_before_the_cleanup_is_still_used(project, fake_sam, image_file):
    entries = {"1x1": {"a": [[0.9, [1, 2, 3, 4]]]}, "2x2": {"a": []}}
    write_cache(cache_file(project, image_file, ".json"), [fake_sam.signature, stamp(image_file)], entries)
    assert raw(project, fake_sam, image_file, {"a"}) == {"a": [(0.9, (1, 2, 3, 4))]}
    assert fake_sam.encodes == 0


def test_load_image_applies_exif(tmp_path):
    img = Image.new("RGB", (40, 20))
    exif = img.getexif()
    exif[274] = 6
    img.save(tmp_path / "r.jpg", exif=exif)
    assert load_image(tmp_path / "r.jpg").size == (20, 40)


def test_signature_follows_checkpoint_without_loading_model(tmp_path):
    (tmp_path / "ck.pt").write_bytes(b"abc")
    sam = Sam3({"device": "cuda"}, tmp_path / "ck.pt")
    assert sam.signature.startswith("3:")


@pytest.mark.parametrize("orientation", [1, 3, 6, 8])
def test_image_size_matches_load_image(tmp_path, orientation):
    img = Image.new("RGB", (40, 20))
    exif = img.getexif()
    exif[274] = orientation
    img.save(tmp_path / "r.jpg", exif=exif)
    assert image_size(tmp_path / "r.jpg") == load_image(tmp_path / "r.jpg").size
