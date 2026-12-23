import json

import pytest
from conftest import set_engine
from PIL import Image

from anno_sam3 import config, judge
from anno_sam3.judge import ask_cached, crop, document, signature


def test_crop_is_square_448_with_white_padding_near_edge():
    img = Image.new("RGB", (1000, 500), "black")
    out = crop(img, (0, 0, 40, 40))
    assert out.size == (448, 448)
    assert out.getpixel((440, 440)) != (255, 255, 255) and out.getpixel((5, 5)) == (255, 255, 255)


def test_crop_draws_red_frame_around_box():
    out = crop(Image.new("RGB", (1000, 1000), "black"), (480, 480, 520, 520))
    assert (230, 40, 40) in {out.getpixel((x, 224)) for x in range(448)}


def test_document_lists_every_class_and_other(prompts):
    text = document(prompts)
    assert text.startswith(judge.INTRO)
    assert "pothole: Material is lost." in text and "other: Cracks." in text


def test_signature_changes_with_description_engine_and_extra(prompts, changed_prompts):
    a = signature("jev", "m", prompts)
    assert a != signature("jev", "m", changed_prompts) and a != signature("gemini", "m", prompts)
    assert a != signature("jev", "m", prompts, "x") and a != signature("jev", "n", prompts)
    assert a == signature("jev", "m", prompts)


def test_ask_cached_batches_orders_and_resumes(project, image_file):
    calls = []

    def send(image, boxes):
        calls.append(len(boxes))
        return [{"pothole": 0.5} for _ in boxes]

    boxes = [(i * 10, 0, i * 10 + 5, 5) for i in range(11)]
    out = ask_cached(project, image_file, boxes, ".t.json", "sig", send)
    assert calls == [8, 3] and len(out) == 11
    ask_cached(project, image_file, boxes, ".t.json", "sig", send)
    assert calls == [8, 3]
    ask_cached(project, image_file, boxes, ".t.json", "other-sig", send)
    assert calls == [8, 3, 8, 3]


def test_every_http_judge_has_a_template_section():
    section = json.loads(config.template("config.json"))["judge"]
    for name, keys in config.HTTP_JUDGES.items():
        assert set(keys) <= set(section[name])
    assert set(config.AGENT_KEYS) <= set(section["agent"])


def test_a_new_http_judge_needs_only_the_table_to_be_checked(project, monkeypatch):
    monkeypatch.setitem(config.HTTP_JUDGES, "newone", ("key_env",))
    set_engine(project, "newone")
    with pytest.raises(ValueError, match="judge.newone"):
        config.judge_config(project)


@pytest.mark.parametrize(
    "probs",
    [
        {"pothole": float("nan"), "unsure": 0.0, "other": 0.0},
        {"pothole": float("inf"), "unsure": 0.0, "other": 0.0},
        {"pothole": -0.1, "unsure": 0.5, "other": 0.6},
        {"pothole": 1.1, "unsure": 0.0, "other": 0.0},
        {"pothole": True, "unsure": 0.0, "other": 0.0},
        {"pothole": "0.5", "unsure": 0.5, "other": 0.0},
        {},
        {"pothole": 0.3},
        {"Pothole": 1.0},
        {"wrong": 1},
        {"other": 0.97},
        {"pothole": 10**400, "unsure": 0.0, "other": 0.0},
    ],
)
def test_probabilities_are_checked(probs):
    with pytest.raises(ValueError):
        judge.probabilities({"answers": {"c0": {"probabilities": probs}}}, ["c0"], ["pothole", "unsure", "other"])


def test_sparse_complete_probabilities_fill_missing_with_zero():
    out = judge.probabilities(
        {"answers": {"c0": {"probabilities": {"other": 0.98}}}}, ["c0"], ["pothole", "unsure", "other"]
    )
    assert out == [{"pothole": 0.0, "unsure": 0.0, "other": 0.98}]


def test_sparse_probabilities_sum_across_requested_classes():
    out = judge.probabilities(
        {"answers": {"c0": {"probabilities": {"pothole": 0.5, "unsure": 0.48}}}},
        ["c0"],
        ["pothole", "unsure", "other"],
    )
    assert out == [{"pothole": 0.5, "unsure": 0.48, "other": 0.0}]


def test_crop_red_frame_lies_on_the_box():
    out = crop(Image.new("RGB", (1000, 1000), "black"), (480, 480, 520, 520))
    # side=256, left=top=372, zoom=448/256=1.75 -> box 189..259, frame +/-2 -> 187..261 (width 2)
    red_x = [x for x in range(448) if out.getpixel((x, 224)) == judge.RED]
    red_y = [y for y in range(448) if out.getpixel((224, y)) == judge.RED]
    assert red_x == [187, 188, 260, 261]
    assert red_y == [187, 188, 260, 261]
