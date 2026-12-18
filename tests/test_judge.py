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


def test_make_none_gives_no_judge_and_missing_key_is_explained(project, prompts, monkeypatch):
    assert judge.make(project, prompts) is None
    set_engine(project, "gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        judge.make(project, prompts)


def test_make_unknown_engine_is_explained(project, prompts):
    set_engine(project, "gpt")
    with pytest.raises(ValueError, match="gpt"):
        judge.make(project, prompts)


def test_make_jev_builds_jev(project, prompts, monkeypatch):
    set_engine(project, "jev")
    monkeypatch.setenv("TYPESAFE_API_KEY", "k")
    assert judge.make(project, prompts).__class__.__name__ == "Jev"


def test_make_gemini_builds_gemini(project, prompts, monkeypatch):
    set_engine(project, "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    assert judge.make(project, prompts).__class__.__name__ == "Gemini"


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
