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


def test_partly_answered_images_still_count_as_failures(dataset, capsys):
    many(dataset, 3)
    script = [JudgeError("x"), JudgeError("x"), (True, JudgeError("x")), JudgeError("x"), None, None]
    assert run(dataset, FakeSam(finds_square), Broken(script), PROMPTS) == 1
    assert errors(dataset) == 3 and "3 images in a row" in capsys.readouterr().out


def test_failures_in_a_later_batch_stop_the_run(dataset, capsys):
    from anno_sam3.gemini import Gemini, GeminiHttpError

    many(dataset, 2)  # a, b, c, m0, m1 have boxes; empty has none (5 images with boxes)

    def nine_boxes(image, phrase):
        if phrase != "good" or image.getbbox() is None:
            return []
        return [(0.9, (10.0 * i, 10.0, 10.0 * i + 20, 30.0)) for i in range(9)]

    def post(body):
        if len(body["questions"]) == 1:
            raise GeminiHttpError(400)
        answers = {k: {"probabilities": {"pothole": 0.9, "unsure": 0.0, "other": 0.1}} for k in body["questions"]}
        return {"answers": answers, "usage": {"total_input_tokens": 10}}

    cfg = {"model": "gemini-decision-1", "key_env": "GEMINI_API_KEY", "timeout": 5, "retries": 0}
    g = Gemini(cfg, PROMPTS, post=post, sleep=lambda s: None)
    assert run(dataset, FakeSam(nine_boxes), g, PROMPTS) == 1
    assert errors(dataset) == 3 and "3 images in a row" in capsys.readouterr().out


def test_success_without_a_request_after_a_partial_failure_keeps_the_streak(dataset, capsys):
    square_image(dataset.images / "c.png", square=False)  # no boxes, succeeds without a judge request
    many(dataset, 2)  # a, b, c(empty), empty, m0, m1
    script = [JudgeError("x"), (True, JudgeError("x")), JudgeError("x"), None]
    assert run(dataset, FakeSam(finds_square), Broken(script), PROMPTS) == 1
    assert errors(dataset) == 3 and "3 images in a row" in capsys.readouterr().out


def test_judge_is_asked_once_per_image(dataset):
    three = parse_prompts(
        yaml.safe_load(
            """
classes:
  0: {name: c0, sam3: [p0], describe: d0}
  1: {name: c1, sam3: [p1], describe: d1}
  2: {name: c2, sam3: [p2], describe: d2}
ignore_classes: []
other: background
"""
        ),
        {0: "c0", 1: "c1", 2: "c2"},
    )
    by_phrase = {
        "p0": [(0.8, (10.0, 10.0, 40.0, 40.0)), (0.8, (100.0, 10.0, 130.0, 40.0))],
        "p1": [(0.8, (200.0, 10.0, 230.0, 40.0)), (0.8, (300.0, 10.0, 330.0, 40.0))],
        "p2": [(0.8, (400.0, 10.0, 430.0, 40.0)), (0.8, (500.0, 10.0, 530.0, 40.0))],
    }

    def multi(image, phrase):
        return by_phrase[phrase] if image.size == (1000, 500) else []

    calls = []

    judge_scores = {
        (10.0, 10.0, 40.0, 40.0): {"c0": 0.4, "c1": 0.0, "c2": 0.0},
        (100.0, 10.0, 130.0, 40.0): {"c0": 0.9, "c1": 0.0, "c2": 0.0},
        (200.0, 10.0, 230.0, 40.0): {"c0": 0.0, "c1": 0.5, "c2": 0.0},
        (300.0, 10.0, 330.0, 40.0): {"c0": 0.0, "c1": 0.8, "c2": 0.0},
        (400.0, 10.0, 430.0, 40.0): {"c0": 0.0, "c1": 0.0, "c2": 0.6},
        (500.0, 10.0, 530.0, 40.0): {"c0": 0.0, "c1": 0.0, "c2": 1.0},
    }

    class RecordingJudge(FakeJudge):
        def ask(self, p, path, boxes):
            calls.append(list(boxes))
            return [judge_scores[box] for box in boxes]

    dets = detect_image(dataset, FakeSam(multi), RecordingJudge(), dataset.images / "a.png", three, 0.5)
    assert len(calls) == 1 and len(calls[0]) == 6
    expected = [
        (0, (10.0, 10.0, 40.0, 40.0), 0.6),
        (0, (100.0, 10.0, 130.0, 40.0), 0.85),
        (1, (200.0, 10.0, 230.0, 40.0), 0.65),
        (1, (300.0, 10.0, 330.0, 40.0), 0.8),
        (2, (400.0, 10.0, 430.0, 40.0), 0.7),
        (2, (500.0, 10.0, 530.0, 40.0), 0.9),
    ]
    assert sorted((cls, box, round(s, 4)) for cls, (s, box) in dets) == expected


def test_box_shared_by_two_classes(dataset, monkeypatch):
    from anno_sam3.judge import ask_cached

    two = parse_prompts(
        yaml.safe_load(
            """
classes:
  0: {name: c0, sam3: [p0], describe: d0}
  1: {name: c1, sam3: [p1], describe: d1}
ignore_classes: []
other: background
"""
        ),
        {0: "c0", 1: "c1"},
    )
    shared = (100.0, 100.0, 150.0, 150.0)

    def same_box(image, phrase):
        return [(0.6, shared)] if image.size == (1000, 500) else []

    asks, sent = [], []

    class CachedJudge(FakeJudge):
        def ask(self, p, path, boxes):
            asks.append(list(boxes))

            def send(img, part):
                sent.append(list(part))
                return [{"c0": 0.9, "c1": 0.2} for _ in part]

            return ask_cached(p, path, boxes, ".shared.json", "sig", send)

    monkeypatch.setattr("anno_sam3.run.cross_class", lambda items: items)
    dets = detect_image(dataset, FakeSam(same_box), CachedJudge(), dataset.images / "a.png", two, 0.1)
    assert asks == [[shared]] and sent == [[shared]]
    assert [(cls, round(score, 2)) for cls, (score, _) in dets] == [(0, 0.75), (1, 0.4)]


def test_no_candidate_box_means_no_judge_call(dataset):
    class NeverCalled(FakeJudge):
        def ask(self, p, path, boxes):
            raise AssertionError("judge must not be called")

    def weak(image, phrase):
        return [(0.2, (10.0, 10.0, 40.0, 40.0))] if phrase == "good" else []

    assert detect_image(dataset, FakeSam(weak), NeverCalled(), dataset.images / "a.png", PROMPTS, 0.4) == []


@pytest.mark.parametrize("n", ["-1", "0"])
def test_preview_count_must_be_positive(dataset, monkeypatch, n):
    sam = FakeSam(finds_square)
    monkeypatch.chdir(dataset.root)
    monkeypatch.setattr("anno_sam3.detect.Sam3", lambda cfg, checkpoint: sam)
    with pytest.raises(SystemExit) as e:
        cli.main(["preview", n])
    assert e.value.code == 2 and sam.loads == 0


def test_run_drops_overlapping_box_of_another_class(dataset):
    two = parse_prompts(
        yaml.safe_load(
            """
classes:
  0: {name: c0, sam3: [p0], describe: d0}
  1: {name: c1, sam3: [p1], describe: d1}
ignore_classes: []
other: background
"""
        ),
        {0: "c0", 1: "c1"},
    )

    def overlapping(image, phrase):
        if image.size != (1000, 500):
            return []
        if phrase == "p0":
            return [(0.9, (100.0, 100.0, 200.0, 200.0))]
        return [(0.6, (105.0, 105.0, 205.0, 205.0))]  # IoU ~ 0.82

    assert run(dataset, FakeSam(overlapping), None, two) == 0
    lines = label_of(dataset, "a.png").read_text().splitlines()
    assert len(lines) == 1 and lines[0].startswith("0 ")


def test_box_at_judge_floor_is_sent_to_judge(dataset):
    def exact_floor(image, phrase):
        return [(0.3, (100.0, 100.0, 150.0, 150.0))] if phrase == "good" and image.size == (1000, 500) else []

    judge = FakeJudge()
    detect_image(dataset, FakeSam(exact_floor), judge, dataset.images / "a.png", PROMPTS, 0.5)
    assert judge.asked == [(100.0, 100.0, 150.0, 150.0)]


def test_box_past_image_edge_is_clamped_to_unit_square(dataset):
    def outside(image, phrase):
        if phrase != "good" or image.size != (1000, 500):
            return []
        return [(0.9, (-100.0, -50.0, 200.0, 300.0)), (0.9, (800.0, 300.0, 1200.0, 600.0))]

    assert run(dataset, FakeSam(outside), None, PROMPTS) == 0
    assert label_of(dataset, "a.png").read_text().splitlines() == [
        "0 0.100000 0.300000 0.200000 0.600000",
        "0 0.900000 0.800000 0.200000 0.400000",
    ]


def test_exif_orientation_6_uses_rotated_size(project):
    for f in project.images.iterdir():
        f.unlink()
    img = Image.new("RGB", (400, 200), "black")
    exif = Image.Exif()
    exif[274] = 6
    img.save(project.images / "rot.jpg", exif=exif.tobytes())

    def rotated_box(image, phrase):
        return [(0.9, (20.0, 40.0, 100.0, 240.0))] if phrase == "good" and image.size == (200, 400) else []

    assert run(project, FakeSam(rotated_box), None, PROMPTS) == 0
    assert label_of(project, "rot.jpg").read_text() == "0 0.300000 0.350000 0.400000 0.500000\n"


def test_label_created_during_run_is_kept(dataset):
    def create_midway(image, phrase):
        if not label_of(dataset, "a.png").exists():
            label_of(dataset, "a.png").write_text("concurrent\n")
        return finds_square(image, phrase)

    assert run(dataset, FakeSam(create_midway), None, PROMPTS) == 0
    assert label_of(dataset, "a.png").read_text() == "concurrent\n"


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


def test_huge_integer_probability_stops_run_after_three_images(dataset, capsys):
    from anno_sam3.gemini import Gemini

    many(dataset, 2)  # a, b, c, m0, m1 have boxes
    calls = []

    def post(body):
        calls.append(1)
        huge = 10**400
        assert len(str(huge)) == 401
        answers = {k: {"probabilities": {"pothole": huge, "unsure": 0.0, "other": 0.0}} for k in body["questions"]}
        return {"answers": answers, "usage": {"total_input_tokens": 10}}

    cfg = {"model": "gemini-decision-1", "key_env": "GEMINI_API_KEY", "timeout": 5, "retries": 0}
    g = Gemini(cfg, PROMPTS, post=post, sleep=lambda s: None)
    assert run(dataset, FakeSam(finds_square), g, PROMPTS) == 1
    assert len(calls) == 3 and errors(dataset) == 3 and "3 images in a row" in capsys.readouterr().out


def test_eof_during_run_is_an_error(dataset, monkeypatch, capsys):
    class EofSam(FakeSam):
        def load(self):
            raise EOFError()

    monkeypatch.chdir(dataset.root)
    monkeypatch.setattr("anno_sam3.detect.Sam3", lambda cfg, checkpoint: EofSam())
    assert cli.main(["run"]) == 1
    err = capsys.readouterr().err
    lines = err.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("error: ") and len(lines[0]) > len("error: ")


def test_eof_error_line_is_masked(dataset, monkeypatch, capsys):
    class EofSam(FakeSam):
        def load(self):
            raise EOFError("damaged SECRET_EOF_9999")

    monkeypatch.setenv("GEMINI_API_KEY", "SECRET_EOF_9999")
    monkeypatch.chdir(dataset.root)
    monkeypatch.setattr("anno_sam3.detect.Sam3", lambda cfg, checkpoint: EofSam())
    assert cli.main(["run"]) == 1
    err = capsys.readouterr().err
    lines = err.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("error: ")
    assert "SECRET_EOF_9999" not in err and "***" in err


def test_unpickling_error_during_run_is_an_error(dataset, monkeypatch, capsys):
    import pickle

    class BadCheckpointSam(FakeSam):
        def load(self):
            raise pickle.UnpicklingError("invalid load key")

    monkeypatch.chdir(dataset.root)
    monkeypatch.setattr("anno_sam3.detect.Sam3", lambda cfg, checkpoint: BadCheckpointSam())
    assert cli.main(["run"]) == 1
    err = capsys.readouterr().err
    lines = err.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("error: ") and "invalid load key" in lines[0]


def _install_fake_sam3(monkeypatch, error=None, *, builder=None):
    import sys
    import types

    sam3_pkg = types.ModuleType("sam3")
    sam3_model = types.ModuleType("sam3.model")
    processor_mod = types.ModuleType("sam3.model.sam3_image_processor")
    builder_mod = types.ModuleType("sam3.model_builder")

    class FakeProcessor:
        def __init__(self, model, device, confidence_threshold):
            pass

    def build_sam3_image_model(checkpoint_path, load_from_HF, device):
        if builder is not None:
            return builder(checkpoint_path, load_from_HF=load_from_HF, device=device)
        raise error

    processor_mod.Sam3Processor = FakeProcessor
    builder_mod.build_sam3_image_model = build_sam3_image_model
    for name, mod in (
        ("sam3", sam3_pkg),
        ("sam3.model", sam3_model),
        ("sam3.model.sam3_image_processor", processor_mod),
        ("sam3.model_builder", builder_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)


@pytest.mark.parametrize(
    "kind",
    ["pickle", "eof", "index", "struct", "multiline_pickle"],
)
def test_unreadable_checkpoint_in_sam3_load_is_one_short_line(dataset, monkeypatch, capsys, kind):
    import pickle
    import struct

    errors_by_kind = {
        "pickle": pickle.PickleError("bad pickle"),
        "eof": EOFError("unexpected EOF"),
        "index": IndexError("index out of range"),
        "struct": struct.error("unpack requires a buffer"),
        "multiline_pickle": pickle.UnpicklingError(
            "Weights only load failed.\nline 2\nline 3\nweights_only=False\nline 5\nline 6"
        ),
    }
    ckpt = dataset.root / "models/sam3.pt"
    ckpt.write_bytes(b"bad")
    monkeypatch.delenv("SAM3_CHECKPOINT", raising=False)
    monkeypatch.chdir(dataset.root)
    _install_fake_sam3(monkeypatch, errors_by_kind[kind])

    assert cli.main(["run"]) == 1
    lines = capsys.readouterr().err.strip().splitlines()
    assert len(lines) == 1
    assert str(ckpt) in lines[0] and "check the download" in lines[0]
    assert "weights_only" not in lines[0].lower() and "pytorch" not in lines[0].lower() and "line 2" not in lines[0]


@pytest.mark.parametrize(
    "modern,cut,expected_prefix",
    [
        (True, "half", "PytorchStreamReader failed"),
        (True, "minus_one", "PytorchStreamReader failed"),
        (False, "half", "unexpected EOF"),
    ],
)
def test_truncated_torch_checkpoint_in_sam3_load_is_one_short_line(
    dataset, monkeypatch, capsys, modern, cut, expected_prefix
):
    import torch

    def read_checkpoint(checkpoint_path, **kw):
        with open(checkpoint_path, "rb") as f:
            return torch.load(f, map_location="cpu", weights_only=True)

    ckpt = dataset.root / "models/sam3.pt"
    torch.save({"model": {"weights": torch.ones(128)}}, ckpt, _use_new_zipfile_serialization=modern)
    data = ckpt.read_bytes()
    size = len(data) // 2 if cut == "half" else len(data) - 1
    ckpt.write_bytes(data[:size])

    with pytest.raises(RuntimeError, match=f"^{expected_prefix}"):
        read_checkpoint(ckpt)

    monkeypatch.delenv("SAM3_CHECKPOINT", raising=False)
    monkeypatch.chdir(dataset.root)
    _install_fake_sam3(monkeypatch, builder=read_checkpoint)

    assert cli.main(["run"]) == 1
    lines = capsys.readouterr().err.strip().splitlines()
    assert len(lines) == 1
    assert str(ckpt) in lines[0] and "check the download" in lines[0]
    assert "PytorchStreamReader" not in lines[0] and "unexpected EOF" not in lines[0] and "miniz" not in lines[0]


def test_sam3_load_preserves_cuda_oom_message(dataset, monkeypatch, capsys):
    ckpt = dataset.root / "models/sam3.pt"
    ckpt.write_bytes(b"bad")
    monkeypatch.delenv("SAM3_CHECKPOINT", raising=False)
    monkeypatch.chdir(dataset.root)
    _install_fake_sam3(monkeypatch, RuntimeError("CUDA out of memory"))

    assert cli.main(["run"]) == 1
    lines = capsys.readouterr().err.strip().splitlines()
    assert len(lines) == 1 and "CUDA out of memory" in lines[0]
    assert "cannot read SAM3 checkpoint" not in lines[0]


@pytest.mark.parametrize(
    "message",
    ["note: PytorchStreamReader failed", "note: unexpected EOF"],
)
def test_sam3_load_preserves_non_prefix_runtime_error(dataset, monkeypatch, capsys, message):
    ckpt = dataset.root / "models/sam3.pt"
    ckpt.write_bytes(b"bad")
    monkeypatch.delenv("SAM3_CHECKPOINT", raising=False)
    monkeypatch.chdir(dataset.root)
    _install_fake_sam3(monkeypatch, RuntimeError(message))

    assert cli.main(["run"]) == 1
    lines = capsys.readouterr().err.strip().splitlines()
    assert len(lines) == 1 and message in lines[0]
    assert "cannot read SAM3 checkpoint" not in lines[0]


@pytest.mark.parametrize("offset_mode", ["old_200_head", "new_300_head", "new_500_tail"])
def test_agent_judge_masks_secret_across_limits_in_run(dataset, monkeypatch, capsys, offset_mode):
    from anno_sam3.agent_judge import AgentJudge

    secret = "FAKE_BOUNDARY_KEY_987654"
    monkeypatch.setenv("BOUNDARY_KEY", secret)
    if offset_mode == "old_200_head":
        reply = "x" * 190 + secret + "y" * 600
    elif offset_mode == "new_300_head":
        prefix = "claude gave no usable reply after 1 tries (ValueError: substring not found): "
        reply = "x" * (300 - len(prefix) - 10) + secret + "y" * 600
    else:
        reply = "x" * 600 + secret + "y" * 490
    cfg = {"engine": "claude", "retries": 0, "timeout": 5, "commands": {"claude": ["claude"]}}
    judge = AgentJudge(cfg, PROMPTS, "rules", lambda p, f: reply)
    assert run(dataset, FakeSam(finds_square), judge, PROMPTS) == 1
    out = capsys.readouterr().out
    error_texts = [err_file.read_text() for err_file in dataset.errors.glob("*.txt")]
    assert error_texts
    for text in [out, *error_texts]:
        for i in range(len(secret) - 5):
            assert secret[i : i + 6] not in text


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
