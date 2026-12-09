import json

import pytest
import yaml
from conftest import PROMPTS_YAML, set_engine, square_image

from anno_sam3 import cli, config, doctor
from anno_sam3.calibrate import fingerprint
from anno_sam3.doctor import Probes


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in ("SAM3_CHECKPOINT", "GEMINI_API_KEY", "TYPESAFE_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def probes(cuda=(True, 8), which=lambda n: "/bin/" + n, ping=None, ping_agent=None):
    def fail(*a):
        raise AssertionError("offline: must not ping")

    return Probes(cuda=lambda: cuda, which=which, ping_judge=ping or fail, ping_agent=ping_agent or fail)


def results(p, **kw):
    online = kw.pop("online", False)
    return {c.name: c for c in doctor.check(p, online=online, probes=probes(**kw))}


def status(p, name, **kw):
    return results(p, **kw)[name].status


def set_engines(p, compile=None, judge=None):
    if compile:
        set_engine(p, compile, "compile")
    if judge:
        set_engine(p, judge)


def test_fresh_project_reports_missing_things_without_crashing(project):
    result = results(project)
    assert result["checkpoint"].status == "fail" and "init" in result["checkpoint"].message
    assert result["prompts"].status == "warn" and result["samples"].status == "warn"
    assert result["images"].status == "warn" and result["label.md"].status == "ok"
    assert result["data.yaml"].status == "ok" and "2" in result["data.yaml"].message


def test_no_cuda_and_small_gpu(project):
    assert status(project, "gpu", cuda=(False, 0)) == "fail" and status(project, "gpu", cuda=(True, 3)) == "warn"
    assert status(project, "gpu", cuda=(True, 4)) == "ok"


def test_checkpoint_found_through_environment(project, monkeypatch, tmp_path):
    ckpt = tmp_path / "elsewhere.pt"
    ckpt.write_bytes(b"x")
    monkeypatch.setenv("SAM3_CHECKPOINT", str(ckpt))
    assert status(project, "checkpoint") == "ok"


def test_missing_cli_and_key(project, monkeypatch):
    set_engines(project, compile="codex", judge="gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert status(project, "compile-cli", which=lambda n: None) == "fail" and status(project, "judge-key") == "fail"
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    assert status(project, "judge-key") == "ok" and status(project, "compile-cli") == "ok"


def test_agent_judge_needs_its_cli_not_a_key(project):
    set_engines(project, judge="agy")
    assert status(project, "judge-cli", which=lambda n: None) == "fail" and status(project, "judge-key") == "ok"
    assert status(project, "judge-cli") == "ok"


def test_judge_none_needs_nothing(project):
    assert status(project, "judge-key") == "ok" and status(project, "judge-cli") == "ok"


def test_key_value_never_printed(project, monkeypatch, capsys):
    monkeypatch.chdir(project.root)
    set_engines(project, judge="gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "SECRET123")
    assert cli.main(["doctor"]) in (0, 1)
    assert "SECRET123" not in capsys.readouterr().out


def test_exit_code_and_offline_by_default(project, monkeypatch, capsys):
    monkeypatch.chdir(project.root)
    calls = []
    monkeypatch.setattr(doctor, "default_probes", lambda p: probes(ping=calls.append))
    assert cli.main(["doctor"]) == 1  # no checkpoint
    out = capsys.readouterr().out
    assert not calls and "[lỗi] checkpoint" in out and "[cảnh báo] prompts" in out and "[ok] gpu" in out


def test_exit_code_zero_without_failures(project, monkeypatch, tmp_path):
    monkeypatch.chdir(project.root)
    ckpt = tmp_path / "c.pt"
    ckpt.write_bytes(b"x")
    monkeypatch.setenv("SAM3_CHECKPOINT", str(ckpt))
    monkeypatch.setattr(doctor, "default_probes", lambda p: probes())
    assert cli.main(["doctor"]) == 0


def test_old_jev_section_in_config_fails_with_the_fix(project):
    project.config_path.write_text(json.dumps({"jev": {"enabled": False}, "sam3": {}}))
    project.__dict__.pop("config", None)
    result = results(project)["config"]
    assert result.status == "fail" and "judge" in result.message


def test_unknown_engine_in_config_fails(project):
    set_engines(project, judge="gpt")
    assert status(project, "config") == "fail"


def test_empty_label_md_fails(project):
    project.label_md.write_text(" \n")
    assert status(project, "label.md") == "fail"


def test_samples_need_labels(sample_project):
    assert status(sample_project, "samples") == "ok"
    for f in sample_project.samples_labels.iterdir():
        f.unlink()
    assert status(sample_project, "samples") == "warn"


def test_prompts_valid_invalid_and_old_format(sample_project):
    assert status(sample_project, "prompts") == "ok"
    sample_project.prompts_yaml.write_text(PROMPTS_YAML.replace("describe:", "jev:"))
    result = results(sample_project)["prompts"]
    assert result.status == "fail" and "describe" in result.message


def test_stale_calibration_is_a_failure_but_missing_one_is_a_warning(sample_project):
    data = {"fingerprint": "stale", "judge_id": "none", "classes": {}}
    assert status(sample_project, "calibration") == "warn"  # none yet
    sample_project.calibration_yaml.write_text(yaml.safe_dump(data))
    result = results(sample_project)["calibration"]
    assert result.status == "fail" and "calibrate" in result.message


def test_calibration_for_another_judge_is_a_failure(sample_project):
    prompts = config.load_prompts(sample_project)
    data = {"fingerprint": fingerprint(prompts), "judge_id": "none", "classes": {}}
    sample_project.calibration_yaml.write_text(yaml.safe_dump(data))
    set_engines(sample_project, judge="agy")
    result = results(sample_project)["calibration"]
    assert result.status == "fail" and "calibrate" in result.message


def test_current_calibration_is_ok(sample_project):
    prompts = config.load_prompts(sample_project)
    data = {"fingerprint": fingerprint(prompts), "judge_id": "none", "classes": {}}
    sample_project.calibration_yaml.write_text(yaml.safe_dump(data))
    assert status(sample_project, "calibration") == "ok"


def test_old_format_calibration_is_a_failure(sample_project):
    prompts = config.load_prompts(sample_project)
    old = {"phrases": ["good"], "mode": "2x2", "threshold": 0.5, "jev": True, "objects": 5, "tp": 5, "fp": 0}
    data = {"fingerprint": fingerprint(prompts), "judge_id": "none", "classes": {0: old}}
    sample_project.calibration_yaml.write_text(yaml.safe_dump(data))
    assert status(sample_project, "calibration") == "fail"


def test_images_counted(project):
    square_image(project.images / "a.png")
    assert status(project, "images") == "ok"


def test_one_broken_check_does_not_stop_the_rest(project):
    project.data_yaml.write_text("{{{")
    result = results(project)
    assert result["data.yaml"].status == "fail" and "prompts" in result and "calibration" in result


def test_a_probe_that_raises_is_reported_not_raised(project):
    def boom():
        raise RuntimeError("driver exploded")

    broken = Probes(cuda=boom, which=lambda n: "x", ping_judge=boom, ping_agent=lambda e: None)
    result = {c.name: c for c in doctor.check(project, probes=broken)}
    assert result["gpu"].status == "fail" and "driver exploded" in result["gpu"].message and "prompts" in result


def test_online_pings_judge_and_agent_and_masks_the_key(project, monkeypatch):
    set_engines(project, compile="codex", judge="gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "SECRET123")
    pinged = []

    def ping_judge():
        raise RuntimeError("HTTP 403 for key SECRET123")

    result = results(project, online=True, ping=ping_judge, ping_agent=pinged.append)
    assert result["ping-judge"].status == "fail" and "SECRET123" not in result["ping-judge"].message
    assert result["ping-agent"].status == "ok" and pinged == ["codex"]


def test_online_without_judge_skips_the_judge_ping(project):
    result = results(project, online=True, ping_agent=lambda e: None)
    assert "ping-judge" not in result and result["ping-agent"].status == "ok"


def test_incomplete_judge_section_is_reported_by_the_config_check(project):
    set_engine(project, "gemini")
    data = json.loads(project.config_path.read_text())
    del data["judge"]["gemini"]
    project.config_path.write_text(json.dumps(data))
    project.__dict__.pop("config", None)
    result = results(project)["config"]
    assert result.status == "fail" and "judge.gemini" in result.message and "init" in result.message
