import pytest
import yaml
from conftest import WRONG, FakeJev, FakeSam, noisy, seeing, square_image

from anno_sam3 import cli
from anno_sam3.calibrate import calibrate, fingerprint, read_labels, score
from anno_sam3.config import load_prompts

B1, B2, B3 = (0, 0, 10, 10), (20, 20, 30, 30), (50, 50, 60, 60)


def test_score_ignores_unsure_overlap():
    assert score({"a": [(0.9, B1), (0.8, B2), (0.7, B3)]}, {"a": [B1]}, {"a": [B2]}) == (1, 1, 1)


def test_picks_best_mode_phrase_threshold(sample_project):
    sam = FakeSam(seeing)
    c = calibrate(sample_project, sam, None)[0]
    assert (c.mode, c.phrases, c.tp, c.fp, c.objects, c.judge) == ("2x2", ["good"], 2, 0, 2, False)
    assert c.threshold == 0.8  # ties go to the higher threshold
    saved = yaml.safe_load(sample_project.calibration_yaml.read_text())
    assert saved["fingerprint"] == fingerprint(load_prompts(sample_project))
    assert saved["classes"][0]["mode"] == "2x2" and 3 not in saved["classes"]


def test_jev_used_only_when_it_helps(sample_project):
    helpful = calibrate(sample_project, FakeSam(noisy), FakeJev())[0]
    assert helpful.judge is True and (helpful.tp, helpful.fp) == (2, 0)
    useless = calibrate(sample_project, FakeSam(noisy), FakeJev(lambda box: 0.5))[0]
    assert useless.judge is False and (useless.tp, useless.fp) == (2, 2)


def test_report_has_warnings_both_results_and_estimate(sample_project, capsys):
    square_image(sample_project.images / "d.png")
    calibrate(sample_project, FakeSam(noisy), FakeJev())
    out = capsys.readouterr().out
    assert "without judge" in out and "with judge" in out
    assert "fewer than 10 sample objects" in out and "unsure: no phrases" in out
    assert "optimistic" in out and "Estimate" in out
    calibrate(sample_project, FakeSam(noisy), None)
    assert "Estimate" not in capsys.readouterr().out  # everything cached, nothing measured


def test_weak_and_sampleless_classes_are_reported(sample_project, capsys):
    assert calibrate(sample_project, FakeSam(), None) == {}
    assert "recall < 0.5" in capsys.readouterr().out
    for f in sample_project.samples_labels.iterdir():
        f.write_text("")
    assert calibrate(sample_project, FakeSam(), None) == {}
    assert "pothole: no sample objects" in capsys.readouterr().out


def test_labels_polygon_blank_unknown(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("\n0 0.1 0.1 0.3 0.1 0.3 0.4\n")
    assert read_labels(f, (100, 100), {0: "a"}) == [(0, (10, 10, 30, 40))]
    f.write_text("0 0.5 0.5 0.2 0.4\n")
    assert read_labels(f, (100, 100), {0: "a"}) == [(0, (40, 30, 60, 70))]
    for bad in ("7 0.5 0.5 0.1 0.1\n", "0 0.5 0.5\n", "a b c d e\n"):
        f.write_text(bad)
        with pytest.raises(ValueError, match="x.txt"):
            read_labels(f, (100, 100), {0: "a"})


def test_no_samples_is_an_error(project, fake_sam):
    with pytest.raises(ValueError, match="samples"):
        calibrate(project, fake_sam, None)


def test_unlabeled_sample_is_skipped_not_negative(sample_project, capsys):
    square_image(sample_project.samples_images / "z.png")
    c = calibrate(sample_project, FakeSam(seeing), None)[0]
    assert c.fp == 0 and c.objects == 2 and "z.png" in capsys.readouterr().out


def test_cli_calibrate_creates_no_judge_when_disabled(sample_project, monkeypatch):
    monkeypatch.chdir(sample_project.root)
    monkeypatch.setattr("anno_sam3.detect.Sam3", lambda cfg, checkpoint: FakeSam(seeing))
    assert cli.main(["calibrate"]) == 0
    assert sample_project.calibration_yaml.exists()


@pytest.mark.parametrize(
    "old,new",
    [
        ("Material is lost.", "A hole."),
        ('other: "Cracks."', 'other: "Shadows."'),
        ("ignore_classes: [3]", "ignore_classes: []"),
    ],
)
def test_fingerprint_covers_jev_other_and_ignore(sample_project, old, new):
    before = fingerprint(load_prompts(sample_project))
    sample_project.prompts_yaml.write_text(sample_project.prompts_yaml.read_text().replace(old, new))
    assert fingerprint(load_prompts(sample_project)) != before


def test_class_never_found_is_left_out_but_reported_weak(sample_project, capsys):
    jev = FakeJev()
    assert calibrate(sample_project, FakeSam(lambda i, p: [(0.9, WRONG)]), jev) == {}
    saved = yaml.safe_load(sample_project.calibration_yaml.read_text())
    assert saved["classes"] == {} and saved["weak"] == [0]
    out = capsys.readouterr().out
    assert "pothole: 2 sample objects, tp 0" in out and "recall < 0.5" in out
    assert jev.asked == []  # nothing Jev could rescue, so nothing is sent


def test_calibration_records_which_judge_it_was_tuned_for(sample_project):
    calibrate(sample_project, FakeSam(seeing), None)
    assert yaml.safe_load(sample_project.calibration_yaml.read_text())["judge_id"] == "none"
