import os

from conftest import FakeSam
from PIL import Image

from anno_sam3.detect import Sam3, fresh, load_image, raw


def test_raw_encodes_once_per_tile_and_caches(project, fake_sam, image_file):
    assert fresh(project, fake_sam, image_file)
    raw(project, fake_sam, image_file, {"2x2"}, {"a", "b"})
    assert fake_sam.encodes == 5 and fake_sam.finds == 10
    raw(project, fake_sam, image_file, {"full", "2x2"}, {"a"})
    assert fake_sam.encodes == 5
    assert not fresh(project, fake_sam, image_file)


def test_raw_offsets_boxes_and_drops_cut_ones(project, image_file):
    # one box well inside every tile, one touching the left edge of every tile
    sam = FakeSam(lambda tile, phrase: [(0.9, (100, 100, 150, 150)), (0.5, (0, 100, 50, 150))])
    out = raw(project, sam, image_file, {"full", "2x2"}, {"a"})
    assert len(out["full"]["a"]) == 2
    two = out["2x2"]["a"]
    assert (0.9, (544, 322, 594, 372)) in two  # offset by the last tile
    assert len(two) == 2 + 4 + 2  # full image, four inner boxes, edge box only in the two left tiles


def test_cache_dropped_when_checkpoint_or_image_changes(project, fake_sam, image_file):
    raw(project, fake_sam, image_file, {"full"}, {"a"})
    fake_sam.signature = "other"
    raw(project, fake_sam, image_file, {"full"}, {"a"})
    assert fake_sam.encodes == 2
    os.utime(image_file, ns=(1, 1))
    raw(project, fake_sam, image_file, {"full"}, {"a"})
    assert fake_sam.encodes == 3


def test_load_image_applies_exif(tmp_path):
    img = Image.new("RGB", (40, 20))
    exif = img.getexif()
    exif[274] = 6
    img.save(tmp_path / "r.jpg", exif=exif)
    assert load_image(tmp_path / "r.jpg").size == (20, 40)


def test_signature_follows_checkpoint_without_loading_model(tmp_path):
    (tmp_path / "ck.pt").write_bytes(b"abc")
    sam = Sam3({"checkpoint": "ck.pt", "device": "cuda"}, tmp_path)
    assert sam.signature.startswith("3:")


def test_samples_and_dataset_images_of_one_name_keep_separate_caches(project, fake_sam):
    paths = [project.samples_images / "x.png", project.images / "x.png"]
    for size, path in zip((100, 200), paths, strict=True):
        Image.new("RGB", (size, size)).save(path)
    for path in paths * 2:
        raw(project, fake_sam, path, {"full"}, {"a"})
    assert fake_sam.encodes == 2
