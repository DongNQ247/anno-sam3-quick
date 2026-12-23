import json

import pytest
from conftest import PROMPTS_YAML, set_engine, square_image, write_config

from anno_sam3 import cli, doctor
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
    assert result["prompts"].status == "warn"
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
    assert not calls and "[fail] checkpoint" in out and "[warn] prompts" in out and "[ok] gpu" in out


def test_exit_code_zero_without_failures(project, monkeypatch, tmp_path):
    monkeypatch.chdir(project.root)
    ckpt = tmp_path / "c.pt"
    ckpt.write_bytes(b"x")
    monkeypatch.setenv("SAM3_CHECKPOINT", str(ckpt))
    monkeypatch.setattr(doctor, "default_probes", lambda p: probes())
    assert cli.main(["doctor"]) == 0


def test_old_jev_section_in_config_fails_with_the_fix(project):
    write_config(project, {"jev": {"enabled": False}, "sam3": {}})
    result = results(project)["config"]
    assert result.status == "fail" and "judge" in result.message


def test_unknown_engine_in_config_fails(project):
    set_engines(project, judge="gpt")
    assert status(project, "config") == "fail"


def test_empty_label_md_fails(project):
    project.label_md.write_text(" \n")
    assert status(project, "label.md") == "fail"


def test_prompts_valid_invalid_and_old_format(project):
    project.prompts_yaml.write_text(PROMPTS_YAML)
    assert status(project, "prompts") == "ok"
    project.prompts_yaml.write_text(PROMPTS_YAML.replace("describe:", "jev:"))
    result = results(project)["prompts"]
    assert result.status == "fail" and "describe" in result.message


def test_images_counted(project):
    square_image(project.images / "a.png")
    assert status(project, "images") == "ok"


def test_one_broken_check_does_not_stop_the_rest(project):
    project.data_yaml.write_text("{{{")
    result = results(project)
    assert result["data.yaml"].status == "fail" and "prompts" in result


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
    write_config(project, data)
    result = results(project)["config"]
    assert result.status == "fail" and "judge.gemini" in result.message and "init" in result.message


@pytest.mark.parametrize(
    "section, value, named",
    [
        ("sam3", {}, "sam3.device"),
        ("compile", {"engine": "codex"}, "compile.timeout"),
    ],
)
def test_config_check_fails_on_what_a_command_would_fail_on(project, section, value, named):
    cfg = json.loads(project.config_path.read_text())
    cfg[section] = value
    write_config(project, cfg)
    result = results(project)["config"]
    assert result.status == "fail" and named in result.message


def test_hand_added_compile_engine_is_accepted(project):
    data = json.loads(project.config_path.read_text())
    data["compile"]["engine"] = "mine"
    data["compile"]["commands"]["mine"] = ["mycli", "{prompt}"]
    write_config(project, data)
    result = results(project)
    assert result["config"].status == "ok" and "mine" in result["config"].message
    assert result["compile-cli"].status == "ok" and result["compile-cli"].message == "mycli"


@pytest.mark.parametrize("engine", ["nowhere", [], 123])
def test_compile_engine_found_nowhere_fails(project, engine):
    data = json.loads(project.config_path.read_text())
    data["compile"]["engine"] = engine
    write_config(project, data)
    result = results(project)["config"]
    assert result.status == "fail" and "invalid compile.engine" in result.message


def test_mask_hides_custom_key_env(project, monkeypatch):
    data = json.loads(project.config_path.read_text())
    data["judge"]["engine"] = "gemini"
    data["judge"]["gemini"]["key_env"] = "MY_CRED"
    write_config(project, data)
    monkeypatch.setenv("MY_CRED", "SECRET9999")

    def boom():
        raise RuntimeError("HTTP 403 for SECRET9999")

    result = results(project, online=True, ping=boom, ping_agent=lambda e: None)
    assert "SECRET9999" not in result["ping-judge"].message and "***" in result["ping-judge"].message


@pytest.mark.parametrize("has_prompts", [True, False])
def test_online_ping_sends_no_project_text(project, monkeypatch, has_prompts):
    import io
    import re
    import urllib.request

    from anno_sam3 import agent

    project.label_md.write_text("PRIVATE_RULE")
    if has_prompts:
        project.prompts_yaml.write_text(PROMPTS_YAML.replace("Material is lost.", "PRIVATE_DESC"))
    else:
        project.prompts_yaml.unlink(missing_ok=True)

    # Agent judge
    set_engines(project, judge="claude")
    agent_prompts = []

    def fake_ask(cfg, prompt, images=None, section="compile", *, hide):
        agent_prompts.append((section, prompt))
        if section == "judge":
            m = re.search(r"classes: `([^`]+)`", prompt)
            assert m
            return json.dumps({"1": {m.group(1): 100}})
        return "OK"

    monkeypatch.setattr(agent, "ask", fake_ask)
    probes_agent = doctor.default_probes(project)
    probes_agent.ping_judge()
    assert len(agent_prompts) == 1
    assert "PRIVATE_RULE" not in agent_prompts[0][1] and "PRIVATE_DESC" not in agent_prompts[0][1]

    probes_agent.ping_agent("claude")
    assert len(agent_prompts) == 2 and agent_prompts[1][1] == "Reply with exactly one word: OK"

    # Gemini judge
    set_engines(project, judge="gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    bodies = []

    class FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    def fake_urlopen(req, timeout=None):
        text = req.data.decode("utf-8")
        bodies.append(text)
        body = json.loads(text)
        answers = {
            k: {"probabilities": {opt: (1.0 if i == 0 else 0.0) for i, opt in enumerate(q["criteria"])}}
            for k, q in body["questions"].items()
        }
        return FakeResp(json.dumps({"answers": answers, "usage": {"total_input_tokens": 1}}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    doctor.default_probes(project).ping_judge()
    assert len(bodies) == 1
    assert "PRIVATE_RULE" not in bodies[0] and "PRIVATE_DESC" not in bodies[0]


def test_doctor_fails_when_the_engine_has_no_command(project):
    data = json.loads(project.config_path.read_text())
    del data["compile"]["commands"]["claude"]
    write_config(project, data)
    assert status(project, "compile-cli") == "fail"

    data["judge"]["engine"] = "claude"
    del data["judge"]["agent"]["commands"]["claude"]
    write_config(project, data)
    assert status(project, "judge-cli") == "fail"


def test_doctor_fails_when_no_class_has_phrases(project):
    project.prompts_yaml.write_text(PROMPTS_YAML.replace("[good, bad]", "[]"))
    assert status(project, "prompts") == "fail"


def test_missing_image_folder_fails(project):
    assert status(project, "images") == "warn"  # empty folder stays warn
    project.images.rmdir()
    assert status(project, "images") == "fail"
