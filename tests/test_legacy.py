"""A project made before the jev -> judge/describe rename gets an explanation, not a KeyError."""

import json

import pytest
import yaml
from conftest import PROMPTS_YAML

from anno_sam3 import cli, config, run
from anno_sam3.config import parse_prompts

CLASSES = {0: "pothole", 3: "unsure"}


def test_old_jev_field_in_prompts_is_explained():
    old = PROMPTS_YAML.replace("describe:", "jev:")
    with pytest.raises(ValueError, match="describe"):
        parse_prompts(yaml.safe_load(old), CLASSES)


def test_old_config_with_jev_section_is_explained(project):
    project.config_path.write_text(json.dumps({"jev": {"enabled": False}, "sam3": {}}))
    project.__dict__.pop("config", None)
    with pytest.raises(ValueError, match="judge"):
        config.judge_config(project)


def test_old_calibration_is_refused_not_keyerror(project):
    project.prompts_yaml.write_text(PROMPTS_YAML)
    old = {"fingerprint": "abc", "classes": {0: {"phrases": ["good"], "mode": "2x2", "threshold": 0.5, "jev": True,
                                                 "objects": 5, "tp": 5, "fp": 0}}}
    project.calibration_yaml.write_text(yaml.safe_dump(old))
    with pytest.raises(ValueError, match="calibrate"):
        run.plan(project, config.load_prompts(project))


@pytest.mark.parametrize("engine, missing", [("gemini", "gemini"), ("jev", "jev"), ("claude", "agent")])
def test_hand_written_judge_section_missing_a_part_is_explained(project, engine, missing):
    cfg = json.loads(project.config_path.read_text())
    cfg["judge"] = {"engine": engine}
    project.config_path.write_text(json.dumps(cfg))
    project.__dict__.pop("config", None)
    with pytest.raises(ValueError, match=f"judge.{missing}.*init"):
        config.judge_config(project)


def test_judge_section_missing_one_key_names_it(project):
    cfg = json.loads(project.config_path.read_text())
    del cfg["judge"]["gemini"]["timeout"]
    cfg["judge"]["engine"] = "gemini"
    project.config_path.write_text(json.dumps(cfg))
    project.__dict__.pop("config", None)
    with pytest.raises(ValueError, match="judge.gemini.timeout"):
        config.judge_config(project)


def test_cli_shows_no_traceback_for_incomplete_config(project, monkeypatch, capsys):
    cfg = json.loads(project.config_path.read_text())
    cfg["judge"] = {"engine": "gemini"}
    project.config_path.write_text(json.dumps(cfg))
    project.prompts_yaml.write_text(PROMPTS_YAML)
    monkeypatch.chdir(project.root)
    monkeypatch.setattr("anno_sam3.detect.Sam3", lambda c, k: None)
    assert cli.main(["preview", "1"]) == 1
    err = capsys.readouterr().err
    assert "judge.gemini" in err and "Traceback" not in err
