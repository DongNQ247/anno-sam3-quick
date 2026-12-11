import json

import pytest
import yaml
from conftest import PROMPTS_YAML, WRONG, FakeJev, FakeSam, seeing, set_engine, square_image
from PIL import Image

from anno_sam3 import cli, judge
from anno_sam3.calibrate import fingerprint
from anno_sam3.config import load_prompts, parse_prompts
from anno_sam3.jev import JevError
from anno_sam3.run import detect_image, plan, preview, run

PROMPTS = parse_prompts(yaml.safe_load(PROMPTS_YAML), {0: "pothole", 3: "unsure"})
LINE = "0 0.125000 0.250000 0.050000 0.100000\n"


def label_of(p, name):
    return p.labels / f"{name.rsplit('.', 1)[0]}.txt"


def finds_square(image, phrase):
    box = image.getbbox()
    return [(0.9, box)] if phrase == "good" and box else []


@pytest.fixture
def dataset(project):
    project.prompts_yaml.write_text(PROMPTS_YAML)
    for name in ("a.png", "b.png", "c.png"):
        square_image(project.images / name)
    square_image(project.images / "empty.png", square=False)
    return project


def calibrated(p, **choice):
    base = {"phrases": ["good"], "mode": "2x2", "threshold": 0.5, "judge": False, "objects": 10, "tp": 9, "fp": 1}
    data = {"fingerprint": fingerprint(PROMPTS), "judge_id": "none", "classes": {0: base | choice}}
    p.calibration_yaml.write_text(yaml.safe_dump(data))
    return p


def test_run_never_overwrites_and_writes_empty(dataset, capsys):
    label_of(dataset, "a.png").write_text("keep\n")
    assert run(dataset, FakeSam(finds_square), None, PROMPTS) == 0
    assert label_of(dataset, "a.png").read_text() == "keep\n"
    assert label_of(dataset, "b.png").read_text() == LINE
    assert label_of(dataset, "empty.png").read_text() == ""
    out = capsys.readouterr().out
    assert "Labeled images: 3" in out and "pothole: 2" in out and "not calibrated" in out
    assert "Not labeled: unsure" in out


def test_nothing_pending_does_not_load_sam(dataset):
    for name in ("a", "b", "c", "empty"):
        (dataset.labels / f"{name}.txt").write_text("")
    sam = FakeSam(finds_square)
    assert run(dataset, sam, None, PROMPTS) == 0
    assert sam.loads == 0 and sam.encodes == 0


def test_one_failing_image_does_not_stop_and_is_retried(dataset):
    Image.new("RGB", (1000, 500), "red").save(dataset.images / "b.png")

    def fail_on_red(image, phrase):
        if image.getpixel((0, 0)) == (255, 0, 0):
            raise RuntimeError("boom")
        return finds_square(image, phrase)

    assert run(dataset, FakeSam(fail_on_red), None, PROMPTS) == 1
    assert "boom" in (dataset.errors / "b.png.txt").read_text()
    assert label_of(dataset, "c.png").exists() and not label_of(dataset, "b.png").exists()
    sam = FakeSam(finds_square)
    sam.signature = "new"
    assert run(dataset, sam, None, PROMPTS) == 0
    assert label_of(dataset, "b.png").exists() and not (dataset.errors / "b.png.txt").exists()


def test_jev_failure_leaves_no_label(dataset):
    class FailingJev(FakeJev):
        def ask(self, p, path, boxes):
            raise JevError("down")

    assert run(calibrated(dataset, judge=True), FakeSam(finds_square), FailingJev(), PROMPTS) == 1
    assert not label_of(dataset, "a.png").exists()


def test_calibrated_jev_is_never_silently_dropped(dataset):
    with pytest.raises(ValueError, match="judge"):
        run(calibrated(dataset, judge=True), FakeSam(finds_square), None, PROMPTS)
    assert not list(dataset.labels.glob("*.txt"))


def test_jev_rescoring_and_floor(dataset):
    def answer(image, phrase):
        found = finds_square(image, phrase)
        full = image.size == (1000, 500)
        return found + ([(0.7, WRONG), (0.15, (800.0, 100.0, 850.0, 150.0))] if full and phrase == "good" else [])

    jev = FakeJev()
    dets = detect_image(
        dataset, FakeSam(answer), jev, dataset.images / "a.png", plan(calibrated(dataset, judge=True), PROMPTS), PROMPTS
    )
    assert [(cls, round(score, 2)) for cls, (score, _) in dets] == [(0, 0.95)]
    assert len(jev.asked) == 2  # the 0.15 box is never sent


def test_jev_notice_when_enabled_but_class_does_not_use_it(dataset, capsys):
    run(calibrated(dataset), FakeSam(finds_square), FakeJev(), PROMPTS)
    out = capsys.readouterr().out
    assert "not used for: pothole" in out and "run anno-sam3 calibrate again" in out


def test_stale_calibration_refused(dataset):
    changed = parse_prompts(yaml.safe_load(PROMPTS_YAML.replace("[good, bad]", "[good]")), dataset.classes)
    with pytest.raises(ValueError, match="calibrate"):
        plan(calibrated(dataset), changed)


def test_default_plan_without_calibration(dataset):
    choice = plan(dataset, load_prompts(dataset))
    assert list(choice) == [0]
    c = choice[0]
    assert (c.phrases, c.mode, c.threshold, c.judge) == (["good", "bad"], "2x2", 0.5, False)


def test_nothing_to_detect_is_an_error_not_empty_labels(dataset):
    nothing = parse_prompts(yaml.safe_load(PROMPTS_YAML.replace("[good, bad]", "[]")), dataset.classes)
    with pytest.raises(ValueError, match="no class has"):
        run(dataset, FakeSam(), None, nothing)
    assert not list(dataset.labels.glob("*.txt"))


def test_weak_class_labeled_and_reported(dataset, capsys):
    run(calibrated(dataset, tp=3), FakeSam(finds_square), None, PROMPTS)
    assert label_of(dataset, "a.png").read_text().startswith("0 ")
    assert "pothole" in capsys.readouterr().out.split("Weak classes")[1]


def test_preview_writes_images_only(dataset):
    assert preview(dataset, FakeSam(seeing), None, PROMPTS, 2) == 0
    assert sorted(f.name for f in dataset.preview.iterdir()) == ["a.png", "b.png"]
    assert not list(dataset.labels.glob("*.txt"))
    with Image.open(dataset.preview / "a.png") as drawn:
        assert drawn.getpixel((100, 125)) == (230, 40, 40)


def test_cli_run_and_preview(dataset, monkeypatch, capsys):
    monkeypatch.chdir(dataset.root)
    monkeypatch.setattr("anno_sam3.detect.Sam3", lambda cfg, checkpoint: FakeSam(finds_square))
    assert cli.main(["preview", "1"]) == 0
    assert cli.main(["run"]) == 0
    assert label_of(dataset, "a.png").read_text() == LINE
    dataset.config_path.write_text(dataset.config_path.read_text().replace('"engine": "none"', '"engine": "jev"'))
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    assert cli.main(["run"]) == 1
    assert "TYPESAFE_API_KEY" in capsys.readouterr().err


def test_never_found_class_runs_on_defaults_and_stays_weak(dataset, capsys):
    data = {"fingerprint": fingerprint(PROMPTS), "judge_id": "none", "classes": {}, "weak": [0]}
    dataset.calibration_yaml.write_text(yaml.safe_dump(data))
    c = plan(dataset, PROMPTS)[0]
    assert (c.mode, c.threshold, c.judge) == ("2x2", 0.5, False)
    run(dataset, FakeSam(finds_square), None, PROMPTS)
    assert label_of(dataset, "a.png").read_text() == LINE
    assert "pothole" in capsys.readouterr().out.split("Weak classes")[1]


def test_changed_judge_engine_after_calibrate_is_refused(dataset):
    calibrated(dataset)
    set_engine(dataset, "gemini")
    with pytest.raises(ValueError, match="calibrate"):
        plan(dataset, PROMPTS)
    with pytest.raises(ValueError, match="calibrate"):
        run(dataset, FakeSam(finds_square), FakeJev(), PROMPTS)
    with pytest.raises(ValueError, match="calibrate"):
        preview(dataset, FakeSam(finds_square), FakeJev(), PROMPTS, 1)


def test_changed_judge_model_after_calibrate_is_refused(dataset):
    set_engine(dataset, "gemini")
    data = {"fingerprint": fingerprint(PROMPTS), "judge_id": judge.identity(dataset), "classes": {}}
    dataset.calibration_yaml.write_text(yaml.safe_dump(data))
    plan(dataset, PROMPTS)  # same engine and model: accepted
    cfg = json.loads(dataset.config_path.read_text())
    cfg["judge"]["gemini"]["model"] = "gemini-decision-2"
    dataset.config_path.write_text(json.dumps(cfg))
    dataset.__dict__.pop("config", None)
    with pytest.raises(ValueError, match="calibrate"):
        plan(dataset, PROMPTS)


def test_calibration_without_judge_id_is_refused(dataset):
    data = {"fingerprint": fingerprint(PROMPTS), "classes": {}}
    dataset.calibration_yaml.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="calibrate"):
        plan(dataset, PROMPTS)
