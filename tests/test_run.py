import pytest
import yaml
from conftest import PROMPTS_YAML, WRONG, FakeJev, FakeSam, seeing, square_image
from PIL import Image

from anno_sam3 import cli
from anno_sam3.config import parse_prompts
from anno_sam3.jev import JevError
from anno_sam3.run import detect_image, labeled, preview, run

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


def test_run_never_overwrites_and_writes_empty(dataset, capsys):
    label_of(dataset, "a.png").write_text("keep\n")
    assert run(dataset, FakeSam(finds_square), None, PROMPTS) == 0
    assert label_of(dataset, "a.png").read_text() == "keep\n"
    assert label_of(dataset, "b.png").read_text() == LINE
    assert label_of(dataset, "empty.png").read_text() == ""
    out = capsys.readouterr().out
    assert "Labeled images: 3" in out and "pothole: 2" in out and "Threshold: 0.40 on the SAM3 score" in out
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

    assert run(dataset, FakeSam(finds_square), FailingJev(), PROMPTS) == 1
    assert not label_of(dataset, "a.png").exists()


def test_jev_rescoring_and_floor(dataset):
    def answer(image, phrase):
        found = finds_square(image, phrase)
        full = image.size == (1000, 500)
        return found + ([(0.7, WRONG), (0.15, (800.0, 100.0, 850.0, 150.0))] if full and phrase == "good" else [])

    jev = FakeJev()
    dets = detect_image(dataset, FakeSam(answer), jev, dataset.images / "a.png", PROMPTS, 0.5)
    assert [(cls, round(score, 2)) for cls, (score, _) in dets] == [(0, 0.95)]
    assert len(jev.asked) == 2  # the 0.15 box is never sent


def test_nothing_to_detect_is_an_error_not_empty_labels(dataset):
    nothing = parse_prompts(yaml.safe_load(PROMPTS_YAML.replace("[good, bad]", "[]")), dataset.classes)
    with pytest.raises(ValueError, match="no class has"):
        run(dataset, FakeSam(), None, nothing)
    assert not list(dataset.labels.glob("*.txt"))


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


def test_labeled_classes_skip_ignored_and_phraseless():
    assert list(labeled(PROMPTS)) == [0]


@pytest.mark.parametrize("threshold, kept", [(0.4, True), (0.9, True), (0.91, False)])
def test_threshold_decides_which_boxes_are_kept(dataset, threshold, kept):
    run(dataset, FakeSam(finds_square), None, PROMPTS, threshold)
    assert label_of(dataset, "a.png").read_text() == (LINE if kept else "")


def test_default_threshold_is_0_4(dataset):
    def weak(image, phrase):
        return [(0.4, box) for _, box in finds_square(image, phrase)]

    run(dataset, FakeSam(weak), None, PROMPTS)
    assert label_of(dataset, "a.png").read_text() == LINE


def test_cli_passes_threshold_and_rejects_out_of_range(dataset, monkeypatch, capsys):
    monkeypatch.chdir(dataset.root)
    monkeypatch.setattr("anno_sam3.detect.Sam3", lambda cfg, checkpoint: FakeSam(finds_square))
    assert cli.main(["run", "--threshold", "0.95"]) == 0
    assert label_of(dataset, "a.png").read_text() == ""
    assert "Threshold: 0.95" in capsys.readouterr().out
    for bad in ("0.05", "1.5", "x"):
        with pytest.raises(SystemExit):
            cli.main(["preview", "1", "--threshold", bad])


def test_run_does_not_decode_the_image_again(dataset, monkeypatch):
    monkeypatch.setattr("anno_sam3.run.load_image", lambda path: pytest.fail("decoded twice"))
    assert run(dataset, FakeSam(finds_square), None, PROMPTS) == 0
    assert label_of(dataset, "a.png").read_text() == LINE
