"""A project made before the jev -> judge/describe rename gets an explanation, not a KeyError."""

import json

import pytest
import yaml
from conftest import PROMPTS_YAML, write_config

from anno_sam3 import cli, config, engines
from anno_sam3.config import parse_prompts

CLASSES = {0: "pothole", 3: "unsure"}


def test_old_jev_field_in_prompts_is_explained():
    old = PROMPTS_YAML.replace("describe:", "jev:")
    with pytest.raises(ValueError, match="describe"):
        parse_prompts(yaml.safe_load(old), CLASSES)


def test_old_config_with_jev_section_is_explained(project):
    write_config(project, {"jev": {"enabled": False}, "sam3": {}})
    with pytest.raises(ValueError, match="judge"):
        config.judge_config(project)


@pytest.mark.parametrize("engine, missing", [("gemini", "gemini"), ("jev", "jev"), ("claude", "agent")])
def test_hand_written_judge_section_missing_a_part_is_explained(project, engine, missing):
    cfg = json.loads(project.config_path.read_text())
    cfg["judge"] = {"engine": engine}
    write_config(project, cfg)
    with pytest.raises(ValueError, match=f"judge.{missing}.*init"):
        config.judge_config(project)


def test_judge_section_missing_one_key_names_it(project):
    cfg = json.loads(project.config_path.read_text())
    del cfg["judge"]["gemini"]["timeout"]
    cfg["judge"]["engine"] = "gemini"
    write_config(project, cfg)
    with pytest.raises(ValueError, match="judge.gemini.timeout"):
        config.judge_config(project)


def test_cli_shows_no_traceback_for_incomplete_config(project, monkeypatch, capsys):
    cfg = json.loads(project.config_path.read_text())
    cfg["judge"] = {"engine": "gemini"}
    write_config(project, cfg)
    project.prompts_yaml.write_text(PROMPTS_YAML)
    monkeypatch.chdir(project.root)
    monkeypatch.setattr("anno_sam3.detect.Sam3", lambda c, k: None)
    assert cli.main(["preview", "1"]) == 1
    err = capsys.readouterr().err
    assert "judge.gemini" in err and "Traceback" not in err


@pytest.mark.parametrize("key", ["engine", "timeout", "retries", "commands"])
def test_compile_section_missing_a_key_names_it(project, key):
    cfg = json.loads(project.config_path.read_text())
    del cfg["compile"][key]
    write_config(project, cfg)
    with pytest.raises(ValueError, match=f"compile.{key}.*init"):
        config.compile_config(project)


@pytest.mark.parametrize("sam3", [{}, None, "cuda"])
def test_bad_sam3_section_is_explained(project, sam3):
    cfg = json.loads(project.config_path.read_text())
    cfg["sam3"] = sam3
    write_config(project, cfg)
    with pytest.raises(ValueError, match="sam3"):
        config.sam3_config(project)


@pytest.mark.parametrize("bad_engine", [[], {}, 123])
def test_non_string_judge_engine_is_value_error_not_type_error(project, prompts, bad_engine):
    cfg = json.loads(project.config_path.read_text())
    cfg["judge"]["engine"] = bad_engine
    write_config(project, cfg)
    assert config.judge_config(project)["engine"] == bad_engine
    with pytest.raises(ValueError, match="judge.engine"):
        engines.make(project, prompts)


@pytest.mark.parametrize("value", [None, {}])
def test_null_or_empty_compile_section_uses_template(project, value):
    cfg = json.loads(project.config_path.read_text())
    cfg["compile"] = value
    write_config(project, cfg)
    loaded = config.compile_config(project)
    assert loaded["engine"] == "claude" and "commands" in loaded
