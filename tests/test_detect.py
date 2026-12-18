import os
import struct
import zlib

import pytest
from conftest import FakeSam
from PIL import Image, JpegImagePlugin, PngImagePlugin, WebPImagePlugin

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


@pytest.mark.parametrize("orientation", [1, 3, 5, 6, 7, 8])
def test_image_size_matches_load_image(tmp_path, monkeypatch, orientation):
    path = tmp_path / "r.jpg"
    img = Image.new("RGB", (40, 20))
    exif = img.getexif()
    exif[274] = orientation
    img.save(path, exif=exif)
    expected = load_image(path).size
    monkeypatch.setattr(JpegImagePlugin.JpegImageFile, "load", lambda self: pytest.fail("decoded JPEG pixels"))
    assert image_size(path) == expected


def _pack_png_chunk(ctype: bytes, data: bytes) -> bytes:
    return struct.pack(">I4s", len(data), ctype) + data + struct.pack(">I", zlib.crc32(ctype + data) & 0xFFFFFFFF)


def _split_png_chunks(path) -> tuple[bytes, list[tuple[bytes, bytes]]]:
    raw_bytes = path.read_bytes()
    pos, chunks = 8, []
    while pos < len(raw_bytes):
        length, ctype = struct.unpack(">I4s", raw_bytes[pos : pos + 8])
        chunks.append((ctype, raw_bytes[pos + 8 : pos + 8 + length]))
        pos += 12 + length
    return raw_bytes[:8], chunks


def _move_png_chunks_after_idat(path, types):
    sig, chunks = _split_png_chunks(path)
    moved = [c for c in chunks if c[0] in types]
    other = [c for c in chunks if c[0] not in types and c[0] != b"IEND"]
    iend = [c for c in chunks if c[0] == b"IEND"]
    assert moved
    path.write_bytes(sig + b"".join(_pack_png_chunk(c, d) for c, d in other + moved + iend))


def _xmp_orientation(orientation: int) -> str:
    return (
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        f'<rdf:Description xmlns:tiff="http://ns.adobe.com/tiff/1.0/" tiff:Orientation="{orientation}"/>'
        "</rdf:RDF></x:xmpmeta>"
    )


@pytest.mark.parametrize("kind", ["exif", "xmp", "xmp_zip", "raw_text", "raw_ztxt"])
@pytest.mark.parametrize("after_idat", [False, True])
@pytest.mark.parametrize("orientation", [1, 3, 5, 6, 7, 8])
def test_image_size_matches_load_image_for_png_metadata(tmp_path, kind, after_idat, orientation):
    path = tmp_path / "rot.png"
    img = Image.new("RGB", (40, 20))
    if kind == "exif":
        exif = img.getexif()
        exif[274] = orientation
        img.save(path, exif=exif)
    else:
        info = PngImagePlugin.PngInfo()
        if kind in ("xmp", "xmp_zip"):
            info.add_itxt("XML:com.adobe.xmp", _xmp_orientation(orientation), zip=(kind == "xmp_zip"))
        else:
            ex = Image.Exif()
            ex[274] = orientation
            raw_exif = ex.tobytes()
            profile = f"\nexif\n{len(raw_exif):8d}\n{raw_exif.hex()}\n"
            info.add_text("Raw profile type exif", profile, zip=(kind == "raw_ztxt"))
        img.save(path, pnginfo=info)
    if after_idat:
        _move_png_chunks_after_idat(path, {b"eXIf", b"iTXt", b"tEXt", b"zTXt"})
    assert image_size(path) == load_image(path).size


@pytest.mark.parametrize("default_image", [False, True])
@pytest.mark.parametrize("where", ["before_idat", "between_frames", "after_last_frame"])
def test_image_size_matches_load_image_for_apng(tmp_path, default_image, where):
    path = tmp_path / "anim.png"
    f1 = Image.new("RGB", (40, 20), "red")
    f2 = Image.new("RGB", (40, 20), "blue")
    f1.save(path, format="PNG", save_all=True, append_images=[f2], default_image=default_image)
    ex = Image.Exif()
    ex[274] = 6
    meta = (b"eXIf", ex.tobytes().removeprefix(b"Exif\x00\x00"))
    sig, chunks = _split_png_chunks(path)
    idat_idx = next(i for i, (c, _) in enumerate(chunks) if c == b"IDAT")
    if where == "before_idat":
        chunks.insert(idat_idx, meta)
    elif where == "between_frames":
        chunks.insert(idat_idx + 1, meta)
    else:
        chunks.insert(len(chunks) - 1, meta)
    path.write_bytes(sig + b"".join(_pack_png_chunk(c, d) for c, d in chunks))
    assert image_size(path) == load_image(path).size


@pytest.mark.parametrize("fmt, cls", [("JPEG", JpegImagePlugin.JpegImageFile), ("WEBP", WebPImagePlugin.WebPImageFile)])
@pytest.mark.parametrize("orientation", [1, 3, 5, 6, 7, 8])
def test_image_size_matches_load_image_for_jpeg_and_webp_xmp(tmp_path, monkeypatch, fmt, cls, orientation):
    path = tmp_path / f"rot.{fmt.lower()}"
    Image.new("RGB", (40, 20)).save(path, format=fmt, xmp=_xmp_orientation(orientation).encode())
    expected = load_image(path).size
    monkeypatch.setattr(cls, "load", lambda self: pytest.fail(f"decoded {fmt} pixels"))
    assert image_size(path) == expected
