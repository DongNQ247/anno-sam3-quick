import errno
import io
import json
import os
import subprocess

import pytest
import yaml
from conftest import PROMPTS_YAML, set_engine, write_config
from PIL import Image

from anno_sam3 import config, engines, judge
from anno_sam3.agent_judge import AgentJudge, AgentJudgeError
from anno_sam3.config import parse_prompts

CFG = {
    "engine": "claude",
    "retries": 2,
    "timeout": 5,
    "commands": {"claude": ["claude", "-p", "{prompt}"], "codex": ["codex"]},
}


def boxes(n):
    return [(10.0 * i, 10.0, 10.0 * i + 30, 40.0) for i in range(n)]


def test_sheet_and_prompt_and_scores(project, prompts, image_file):
    seen = []

    def ask(prompt, files):
        seen.append((prompt, files))
        return '{"1": {"pothole": 85}, "2": {"pothole": 5}}'

    j = AgentJudge(CFG, prompts, "Label potholes.", ask)
    out = j.ask(project, image_file, boxes(2))
    assert out == [{"pothole": 0.85}, {"pothole": 0.05}] and j.tokens is None
    assert "Label potholes." in seen[0][0] and "sheet.png" in seen[0][0] and set(seen[0][1]) == {"sheet.png"}
    assert "unsure" not in seen[0][0].split("</rules>")[1]  # a class without sam3 is not asked about
    Image.open(io.BytesIO(seen[0][1]["sheet.png"]))


def test_sheet_is_four_columns_of_336(project, prompts, image_file):
    sizes = []

    def ask(prompt, files):
        sizes.append(Image.open(io.BytesIO(files["sheet.png"])).size)
        return json.dumps({str(i + 1): {"pothole": 50} for i in range(12)})

    AgentJudge(CFG, prompts, "r", ask).ask(project, image_file, boxes(5))
    assert sizes == [(4 * 336, 2 * 336)]


def test_twelve_per_sheet(project, prompts, image_file):
    sheets = []

    def ask(prompt, files):
        sheets.append(prompt)
        return json.dumps({str(i + 1): {"pothole": 50} for i in range(12)})

    AgentJudge(CFG, prompts, "r", ask).ask(project, image_file, boxes(13))
    assert len(sheets) == 2


@pytest.mark.parametrize(
    "bad",
    ["sorry", '{"1": {"pothole": 85}}', '{"1": {"pothole": 150}, "2": {"pothole": 1}}', '{"1": {}, "2": {}}',
     '{"1": {"pothole": "high"}, "2": {"pothole": 1}}', '{"1": {"pothole": -1}, "2": {"pothole": 1}}'],
)
def test_bad_reply_retried_then_error_never_zero(project, prompts, image_file, bad):
    calls = []

    def ask(prompt, files):
        calls.append(1)
        return bad

    with pytest.raises(AgentJudgeError):
        AgentJudge({**CFG, "retries": 1}, prompts, "r", ask).ask(project, image_file, boxes(2))
    assert len(calls) == 2


def test_bad_reply_then_good_reply_succeeds(project, prompts, image_file):
    replies = iter(["sorry", '{"1": {"pothole": 30}}'])
    j = AgentJudge(CFG, prompts, "r", lambda p, f: next(replies))
    assert j.ask(project, image_file, boxes(1)) == [{"pothole": 0.3}]


def test_reply_may_have_text_around_json(project, prompts, image_file):
    j = AgentJudge(CFG, prompts, "r", lambda p, f: 'Here:\n```json\n{"1": {"pothole": 10}}\n```')
    assert j.ask(project, image_file, boxes(1)) == [{"pothole": 0.1}]


def test_cached_until_rules_change(project, prompts, image_file):
    calls = []

    def ask(prompt, files):
        calls.append(1)
        return '{"1": {"pothole": 10}}'

    AgentJudge(CFG, prompts, "r", ask).ask(project, image_file, boxes(1))
    AgentJudge(CFG, prompts, "r", ask).ask(project, image_file, boxes(1))
    assert len(calls) == 1
    AgentJudge(CFG, prompts, "r2", ask).ask(project, image_file, boxes(1))
    assert len(calls) == 2


@pytest.mark.parametrize(
    "change, asked_again",
    [
        ({"commands": {**CFG["commands"], "claude": ["claude", "-p", "{prompt}", "--model", "other"]}}, True),
        ({"commands": {**CFG["commands"], "codex": ["codex", "--model", "other"]}}, False),
        ({"timeout": 99}, False),
        ({"retries": 0}, False),
    ],
)
def test_cache_follows_the_command_of_the_engine_in_use(project, prompts, image_file, change, asked_again):
    calls = []

    def ask(prompt, files):
        calls.append(1)
        return '{"1": {"pothole": 10}}'

    AgentJudge(CFG, prompts, "r", ask).ask(project, image_file, boxes(1))
    AgentJudge({**CFG, **change}, prompts, "r", ask).ask(project, image_file, boxes(1))
    assert len(calls) == (2 if asked_again else 1)


def test_make_builds_agent_judge_from_config(project, prompts):
    set_engine(project, "codex")
    made = engines.make(project, prompts)
    assert made.__class__.__name__ == "AgentJudge" and made.cfg["engine"] == "codex"


def test_make_agent_without_command_is_explained(project, prompts):
    set_engine(project, "codex")
    data = json.loads(project.config_path.read_text())
    del data["judge"]["agent"]["commands"]["codex"]
    write_config(project, data)
    with pytest.raises(ValueError, match="codex"):
        engines.make(project, prompts)


def test_signature_covers_prompt_template_and_sheet_layout(prompts, monkeypatch):
    from anno_sam3 import agent_judge

    def sig():
        return AgentJudge(CFG, prompts, "r", lambda p, f: "").signature

    base = sig()
    assert sig() == base
    for name, value in (("TEMPLATE", agent_judge.TEMPLATE + " more"), ("CELL", 300), ("COLUMNS", 3), ("PER_SHEET", 6)):
        with monkeypatch.context() as m:
            m.setattr(agent_judge, name, value)
            assert sig() != base, name


def test_template_pins_the_claude_judge_but_not_compile():
    cfg = json.loads(config.template("config.json"))
    judge_command = cfg["judge"]["agent"]["commands"]["claude"]
    assert judge_command == ["claude", "-p", "{prompt}", "--model", "claude-haiku-5-5", "--allowedTools", "Read"]
    assert "--model" not in cfg["compile"]["commands"]["claude"]


def test_codex_prompt_comes_before_the_variadic_image_flag():
    """`codex exec -i` takes many files and would swallow a prompt placed after it (seen with the real CLI)."""
    command = json.loads(config.template("config.json"))["judge"]["agent"]["commands"]["codex"]
    assert command.index("{prompt}") < command.index("-i") < command.index("{image}")


def test_cache_is_dropped_when_the_asked_classes_change(project, image_file):
    def make(with_unsure):
        text = PROMPTS_YAML.replace("ignore_classes: [3]", "ignore_classes: []")
        if with_unsure:
            text = text.replace("sam3: []", "sam3: [thing]")
        return parse_prompts(yaml.safe_load(text), {0: "pothole", 3: "unsure"})

    AgentJudge(CFG, make(False), "r", lambda p, f: '{"1": {"pothole": 10}}').ask(project, image_file, boxes(1))
    reply = '{"1": {"pothole": 10, "unsure": 20}}'
    out = AgentJudge(CFG, make(True), "r", lambda p, f: reply).ask(project, image_file, boxes(1))
    assert out == [{"pothole": 0.1, "unsure": 0.2}]


@pytest.mark.parametrize("command, fatal", [("no-such-cli-xyz", True), ("false", False)])
def test_agent_cli_failures_reach_run_as_judge_errors(project, prompts, image_file, command, fatal):
    set_engine(project, "codex")
    data = json.loads(project.config_path.read_text())
    data["judge"]["agent"]["commands"]["codex"] = [command, "{prompt}"]
    write_config(project, data)
    made = engines.make(project, prompts)
    with pytest.raises(judge.JudgeError) as e:
        made.ask(project, image_file, boxes(1))
    assert isinstance(e.value, judge.JudgeFatal) == fatal and made.answered == 0


def test_unexecutable_agent_cli_is_fatal(project, prompts, image_file, tmp_path):
    script = tmp_path / "no-exec"
    script.write_text("#!/bin/sh\necho ok\n")
    script.chmod(0o644)
    set_engine(project, "codex")
    data = json.loads(project.config_path.read_text())
    data["judge"]["agent"]["commands"]["codex"] = [str(script), "{prompt}"]
    write_config(project, data)
    made = engines.make(project, prompts)
    with pytest.raises(judge.JudgeFatal):
        made.ask(project, image_file, boxes(1))
    assert made.answered == 0


def test_other_oserror_launching_agent_cli_is_fatal(project, prompts, image_file, monkeypatch):
    def boom(*a, **k):
        raise OSError(errno.ENOEXEC, "Exec format error")

    monkeypatch.setattr(subprocess, "Popen", boom)
    set_engine(project, "codex")
    made = engines.make(project, prompts)
    with pytest.raises(judge.JudgeFatal):
        made.ask(project, image_file, boxes(1))
    assert made.answered == 0


@pytest.mark.parametrize("err", [errno.EAGAIN, errno.ENOMEM, errno.EMFILE])
def test_transient_oserror_launching_agent_cli_is_not_fatal(project, prompts, image_file, monkeypatch, err):
    def boom(*a, **k):
        raise OSError(err, os.strerror(err))

    monkeypatch.setattr(subprocess, "Popen", boom)
    set_engine(project, "codex")
    made = engines.make(project, prompts)
    with pytest.raises(judge.JudgeError) as e:
        made.ask(project, image_file, boxes(1))
    assert not isinstance(e.value, judge.JudgeFatal) and made.answered == 0


def test_agent_cache_ignores_describe_and_other(project, prompts, image_file):
    calls = []

    def ask(prompt, files):
        calls.append(1)
        return '{"1": {"pothole": 10}}'

    changed = parse_prompts(
        yaml.safe_load(
            PROMPTS_YAML.replace("Material is lost.", "Completely different.").replace("Cracks.", "Other things.")
        ),
        {0: "pothole", 3: "unsure"},
    )
    AgentJudge(CFG, prompts, "rule one", ask).ask(project, image_file, boxes(1))
    AgentJudge(CFG, changed, "rule one", ask).ask(project, image_file, boxes(1))
    assert len(calls) == 1
    AgentJudge(CFG, changed, "rule two", ask).ask(project, image_file, boxes(1))
    assert len(calls) == 2


def test_sheet_tiles_are_numbered_from_one(prompts):
    from PIL import ImageDraw

    img = Image.new("RGB", (400, 400), "white")
    j = AgentJudge(CFG, prompts, "r", lambda p, f: "")
    sheet = Image.open(io.BytesIO(j._sheet(img, [(10.0, 10.0, 50.0, 50.0), (100.0, 100.0, 150.0, 150.0)])))

    def badge(label):
        tile = Image.new("RGB", (40, 28), "black")
        ImageDraw.Draw(tile).text((8, 7), label, fill="white")
        return tile.tobytes()

    assert sheet.crop((0, 0, 40, 28)).tobytes() == badge("1")
    assert sheet.crop((0, 0, 40, 28)).tobytes() != badge("0")
    assert sheet.crop((336, 0, 376, 28)).tobytes() == badge("2")


def test_bool_score_is_a_bad_agent_reply(project, prompts, image_file):
    with pytest.raises(AgentJudgeError):
        AgentJudge({**CFG, "retries": 0}, prompts, "r", lambda p, f: '{"1": {"pothole": true}}').ask(
            project, image_file, boxes(1)
        )


def test_agent_judge_counts_answered_batches(project, prompts, image_file):
    reply = json.dumps({str(i + 1): {"pothole": 50} for i in range(12)})
    j = AgentJudge(CFG, prompts, "r", lambda p, f: reply)
    assert j.answered == 0
    j.ask(project, image_file, boxes(13))
    assert j.answered == 2
