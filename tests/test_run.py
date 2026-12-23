import pytest
import yaml
from conftest import PROMPTS_YAML, WRONG, FakeJudge, FakeSam, seeing, square_image
from PIL import Image

from anno_sam3 import cli
from anno_sam3.config import parse_prompts
from anno_sam3.jev import JevError
from anno_sam3.judge import JudgeError, JudgeFatal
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
    class FailingJudge(FakeJudge):
        def ask(self, p, path, boxes):
            raise JevError("down")

    assert run(dataset, FakeSam(finds_square), FailingJudge(), PROMPTS) == 1
    assert not label_of(dataset, "a.png").exists()


def test_jev_rescoring_and_floor(dataset):
    def answer(image, phrase):
        found = finds_square(image, phrase)
        full = image.size == (1000, 500)
        return found + ([(0.7, WRONG), (0.15, (800.0, 100.0, 850.0, 150.0))] if full and phrase == "good" else [])

    judge = FakeJudge()
    dets = detect_image(dataset, FakeSam(answer), judge, dataset.images / "a.png", PROMPTS, 0.5)
    assert [(cls, round(score, 2)) for cls, (score, _) in dets] == [(0, 0.95)]
    assert len(judge.asked) == 2  # the 0.15 box is never sent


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


class Broken(FakeJudge):
    def __init__(self, script):
        super().__init__()
        self.script = list(script)  # per call: None = success, an exception, or (answers_first, exception)

    def ask(self, p, path, boxes):
        step = self.script.pop(0)
        if step is None:
            return super().ask(p, path, boxes)
        if isinstance(step, tuple):
            self.answered += 1
            step = step[1]
        raise step


def many(dataset, n):
    for i in range(n):
        square_image(dataset.images / f"m{i}.png")


def errors(dataset):
    return len(list(dataset.errors.glob("*.txt")))


def test_fatal_judge_error_stops_at_once_and_next_run_finishes(dataset, capsys):
    assert run(dataset, FakeSam(finds_square), Broken([JudgeFatal("bad key")]), PROMPTS) == 1
    out = capsys.readouterr().out
    assert "Stopped: the judge cannot work: bad key" in out and "Failed images: 1" in out and errors(dataset) == 1
    assert run(dataset, FakeSam(finds_square), FakeJudge(), PROMPTS) == 0
    assert len(list(dataset.labels.glob("*.txt"))) == 4 and errors(dataset) == 0


def test_three_judge_failures_in_a_row_stop(dataset, capsys):
    many(dataset, 3)
    assert run(dataset, FakeSam(finds_square), Broken([JudgeError("down")] * 9), PROMPTS) == 1
    assert errors(dataset) == 3 and "3 images in a row" in capsys.readouterr().out


def test_success_resets_the_streak(dataset):
    many(dataset, 3)  # a, b, c, m0, m1, m2 have boxes
    script = [JudgeError("x"), JudgeError("x"), None, JudgeError("x"), JudgeError("x"), None]
    run(dataset, FakeSam(finds_square), Broken(script), PROMPTS)
    assert errors(dataset) == 4 and len(list(dataset.labels.glob("*.txt"))) == 3  # two images and empty.png


def test_partial_success_restarts_the_streak_at_one(dataset):
    many(dataset, 3)
    script = [JudgeError("x"), JudgeError("x"), (True, JudgeError("x")), JudgeError("x"), None, None]
    run(dataset, FakeSam(finds_square), Broken(script), PROMPTS)
    assert errors(dataset) == 4


def test_image_without_a_request_keeps_the_streak(dataset, capsys):
    square_image(dataset.images / "b.png", square=False)  # no box, no request
    many(dataset, 2)
    run(dataset, FakeSam(finds_square), Broken([JudgeError("x")] * 9), PROMPTS)
    assert errors(dataset) == 3 and "Stopped" in capsys.readouterr().out


def test_preview_stops_on_a_fatal_judge_error(dataset, capsys):
    judge = Broken([JudgeFatal("bad key")])
    assert preview(dataset, FakeSam(finds_square), judge, PROMPTS, 3) == 1
    assert capsys.readouterr().out.count("error:") == 1


def test_unreported_tokens_are_said_so(dataset, capsys):
    judge = FakeJudge()
    judge.ask = lambda p, path, boxes: [{"pothole": 1.0} for _ in boxes]
    judge.tokens = None
    run(dataset, FakeSam(finds_square), judge, PROMPTS)
    assert "Judge tokens: not reported" in capsys.readouterr().out


def test_non_judge_error_keeps_the_streak(dataset, capsys):
    Image.new("RGB", (1000, 500), "red").save(dataset.images / "c.png")
    many(dataset, 2)  # a, b, c(red), empty, m0, m1

    def fail_on_red(image, phrase):
        if image.getpixel((0, 0)) == (255, 0, 0):
            raise RuntimeError("corrupt")
        return finds_square(image, phrase)

    assert run(dataset, FakeSam(fail_on_red), Broken([JudgeError("x")] * 9), PROMPTS) == 1
    out = capsys.readouterr().out
    assert "3 images in a row" in out and errors(dataset) == 4  # a, b, c(red), m0; m1 skipped
    assert not (dataset.errors / "m1.png.txt").exists()


def test_preview_stops_after_three_judge_failures_in_a_row(dataset, capsys):
    many(dataset, 3)  # a, b, c, empty, m0, m1, m2
    assert preview(dataset, FakeSam(finds_square), Broken([JudgeError("down")] * 9), PROMPTS, 7) == 1
    out = capsys.readouterr().out
    assert out.count("error:") == 3 and "3 images in a row" in out


def test_run_masks_keys_in_error_file_and_output(dataset, monkeypatch, capsys):
    import json

    from conftest import write_config

    cfg = json.loads(dataset.config_path.read_text())
    cfg["judge"]["engine"] = "gemini"
    cfg["judge"]["gemini"]["key_env"] = "MY_CRED"
    write_config(dataset, cfg)
    monkeypatch.setenv("MY_CRED", "SECRET9999")

    assert run(dataset, FakeSam(finds_square), Broken([JudgeError("failed SECRET9999")] * 3), PROMPTS) == 1
    out = capsys.readouterr().out
    assert "SECRET9999" not in out and "***" in out
    for err_file in dataset.errors.glob("*.txt"):
        text = err_file.read_text()
        assert "SECRET9999" not in text and "***" in text

    assert preview(dataset, FakeSam(finds_square), Broken([JudgeError("failed SECRET9999")] * 3), PROMPTS, 3) == 1
    out = capsys.readouterr().out
    assert "SECRET9999" not in out and "***" in out

    monkeypatch.chdir(dataset.root)
    monkeypatch.setattr("anno_sam3.detect.Sam3", lambda cfg, checkpoint: FakeSam(finds_square))

    def boom(p, prompts):
        raise RuntimeError("boom SECRET9999")

    monkeypatch.setattr("anno_sam3.engines.make", boom)
    assert cli.main(["run"]) == 1
    err = capsys.readouterr().err
    assert "error:" in err and "SECRET9999" not in err and "***" in err
