import json
import sys

import pytest
import yaml
from conftest import write_config

from anno_sam3 import agent, cli, config
from anno_sam3.agent import AgentError
from anno_sam3.compile import compile_prompts
from anno_sam3.config import load_prompts, parse_prompts

GOOD = """
classes:
  0: {name: pothole, sam3: [pothole], describe: "Material is lost."}
  3: {name: unsure, sam3: [], describe: "Cannot be judged."}
ignore_classes: [3]
other: "Cracks, patches, shadows."
"""
CLASSES = {0: "pothole", 3: "unsure"}
MISSING_CLASS = 'classes:\n  0: {name: pothole, sam3: [pothole], describe: x}\nignore_classes: []\nother: y\n'
FIVE_PHRASES = GOOD.replace("sam3: [pothole]", "sam3: [a, b, c, d, e]")
UNKNOWN_IGNORE = GOOD.replace("ignore_classes: [3]", "ignore_classes: [7]")
EMPTY_OTHER = GOOD.replace('other: "Cracks, patches, shadows."', 'other: ""')
WRONG_NAME = GOOD.replace("name: pothole", "name: hole")
EMPTY_PHRASE = GOOD.replace("sam3: [pothole]", 'sam3: [" "]')


def replies(*texts):
    """An agent answering from a queue; `prompts` records what it was asked."""
    queue, prompts = list(texts), []

    def ask(prompt):
        prompts.append(prompt)
        return queue.pop(0)

    ask.prompts = prompts
    return ask


def use_command(project, code, **extra):
    """Point the project's engine at a python one-liner that gets the prompt as argv[1]."""
    cfg = json.loads(project.config_path.read_text())
    commands = {"fake": [sys.executable, "-c", code, "{prompt}"]}
    cfg["compile"] = {"engine": "fake", "timeout": 20, "retries": 0, "commands": commands}
    cfg["compile"].update(extra)
    write_config(project, cfg)


def test_compile_writes_valid_yaml_and_sends_label(project):
    ask = replies("Here you go:\n```yaml\n" + GOOD + "\n```")
    prompts = compile_prompts(project, ask)
    assert prompts.classes[0].sam3 == ["pothole"] and load_prompts(project) == prompts
    assert "Label potholes." in ask.prompts[0] and "3: unsure" in ask.prompts[0]


def test_compile_retries_then_fails(project):
    ask = replies(*["nonsense"] * 3)
    with pytest.raises(ValueError):
        compile_prompts(project, ask)
    assert len(ask.prompts) == 3 and not project.prompts_yaml.exists()


def test_compile_keeps_existing_without_force(project):
    project.prompts_yaml.write_text("mine")
    with pytest.raises(FileExistsError):
        compile_prompts(project, replies(GOOD))
    assert project.prompts_yaml.read_text() == "mine"
    compile_prompts(project, replies(GOOD), force=True)
    assert project.prompts_yaml.read_text() != "mine"


def test_default_engines_are_the_three_clis(project):
    cfg = config.compile_config(project)
    assert cfg["engine"] == "claude" and {k: v[0] for k, v in cfg["commands"].items()} == {
        "claude": "claude", "codex": "codex", "agy": "agy"}
    assert all("{prompt}" in v and "--dangerously-skip-permissions" not in v for v in cfg["commands"].values())


def test_old_config_without_compile_section_uses_defaults(project):
    project.config_path.write_text(json.dumps({"api": {}, "sam3": {}, "judge": {}}))
    assert config.compile_config(project)["engine"] == "claude"


def test_agent_gets_prompt_in_an_empty_directory_and_only_stdout_counts(project):
    use_command(project, "import os,sys; print(sys.argv[1], os.listdir('.')); print('noise', file=sys.stderr)")
    assert agent.ask(config.compile_config(project), "hello", hide=()).strip() == "hello []"


@pytest.mark.parametrize("code, message", [("import sys; sys.exit('not logged in')", "not logged in"),
                                           ("import time; time.sleep(30)", "longer than")])
def test_agent_failures_are_reported(project, code, message):
    use_command(project, code, timeout=1)
    with pytest.raises(AgentError, match=message):
        agent.ask(config.compile_config(project), "x", hide=())


def test_missing_cli_and_unknown_engine(project):
    use_command(project, "", commands={"fake": ["no-such-cli-xyz", "{prompt}"]})
    with pytest.raises(AgentError, match="no-such-cli-xyz"):
        agent.ask(config.compile_config(project), "x", hide=())
    use_command(project, "", engine="gpt")
    with pytest.raises(ValueError, match="gpt"):
        agent.ask(config.compile_config(project), "x", hide=())


def test_unknown_engine_message_names_the_right_section():
    cfg = {"engine": "gpt", "timeout": 1, "commands": {}}
    with pytest.raises(ValueError, match="judge.agent.commands"):
        agent.ask(cfg, "x", section="judge", hide=())


@pytest.mark.parametrize("bad", [MISSING_CLASS, FIVE_PHRASES, UNKNOWN_IGNORE, EMPTY_OTHER, WRONG_NAME, EMPTY_PHRASE])
def test_parse_rejects(bad):
    with pytest.raises(ValueError):
        parse_prompts(yaml.safe_load(bad), CLASSES)


def test_parse_rejects_class_named_other():
    with pytest.raises(ValueError):
        parse_prompts(yaml.safe_load(GOOD.replace("name: pothole", "name: other")), {0: "other", 3: "unsure"})


def test_cli_compile_reports_classes_without_phrases(project, monkeypatch, capsys):
    monkeypatch.chdir(project.root)
    use_command(project, f"print({GOOD!r})")
    assert cli.main(["compile"]) == 0
    assert "unsure" in capsys.readouterr().out and project.prompts_yaml.exists()


def test_cli_compile_agent_failure_exits_1(project, monkeypatch, capsys):
    monkeypatch.chdir(project.root)
    use_command(project, "import sys; sys.exit('boom')")
    assert cli.main(["compile"]) == 1
    assert "boom" in capsys.readouterr().err and not project.prompts_yaml.exists()


def test_ask_agent_writes_attachments_in_empty_dir(project):
    use_command(project, "import sys,os; print(sorted(os.listdir('.')), sys.argv[1])")
    out = agent.ask(config.compile_config(project), "hi", {"sheet.png": b"x"}, hide=())
    assert "['sheet.png']" in out and "hi" in out


def test_image_placeholder_is_the_first_attachment_name(project):
    use_command(project, "import sys; print(sys.argv[1])")
    cfg = config.compile_config(project)
    cfg["commands"]["fake"] = cfg["commands"]["fake"][:-1] + ["{image}|{prompt}"]
    assert agent.ask(cfg, "{image}", {"sheet.png": b"x"}, hide=()).strip() == "sheet.png|{image}"


def _setup_env_dump_project(project, dump_path):
    from conftest import PROMPTS_YAML

    dump_code = (
        "import json, os, pathlib; "
        f"pathlib.Path({str(dump_path)!r}).write_text(json.dumps({{"
        "'GEMINI_API_KEY': os.environ.get('GEMINI_API_KEY'), "
        "'MY_CRED': os.environ.get('MY_CRED'), "
        "'has_PATH': 'PATH' in os.environ"
        "})); "
    )
    cfg = json.loads(project.config_path.read_text())
    cfg["compile"] = {
        "engine": "fake",
        "timeout": 20,
        "retries": 0,
        "commands": {"fake": [sys.executable, "-c", dump_code + f"print({GOOD!r})", "{prompt}"]},
    }
    cfg["judge"]["engine"] = "claude"
    cfg["judge"]["jev"]["key_env"] = "MY_CRED"
    cfg["judge"]["agent"]["commands"]["claude"] = [
        sys.executable,
        "-c",
        dump_code + 'print(\'{"1": {"pothole": 50}}\')',
        "{prompt}",
    ]
    write_config(project, cfg)
    (project.root / ".env").write_text("GEMINI_API_KEY=dotenv_gem\nMY_CRED=dotenv_cred\n")
    project.prompts_yaml.write_text(PROMPTS_YAML)


def test_agent_does_not_get_judge_keys_from_dotenv(project, prompts, image_file, tmp_path, monkeypatch):
    import os

    from anno_sam3 import doctor, engines, env

    dump = tmp_path / "env.json"
    _setup_env_dump_project(project, dump)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("MY_CRED", raising=False)
    monkeypatch.chdir(project.root)
    try:
        assert cli.main(["compile", "--force"]) == 0
        assert json.loads(dump.read_text()) == {"GEMINI_API_KEY": None, "MY_CRED": None, "has_PATH": True}

        dump.unlink()
        os.environ.pop("GEMINI_API_KEY", None)
        os.environ.pop("MY_CRED", None)
        from_dotenv = env.apply(project.root)
        p = config.Project(project.root, from_dotenv)
        made = engines.make(p, prompts)
        assert made is not None
        made.ask(p, image_file, [(10.0, 10.0, 40.0, 40.0)])
        assert json.loads(dump.read_text()) == {"GEMINI_API_KEY": None, "MY_CRED": None, "has_PATH": True}

        dump.unlink()
        doctor.default_probes(p).ping_agent("fake")
        assert json.loads(dump.read_text()) == {"GEMINI_API_KEY": None, "MY_CRED": None, "has_PATH": True}
    finally:
        os.environ.pop("GEMINI_API_KEY", None)
        os.environ.pop("MY_CRED", None)


def test_agent_keeps_a_key_exported_in_the_shell(project, prompts, image_file, tmp_path, monkeypatch):
    from anno_sam3 import doctor, engines, env

    dump = tmp_path / "env.json"
    _setup_env_dump_project(project, dump)
    monkeypatch.setenv("GEMINI_API_KEY", "shell_gem")
    monkeypatch.setenv("MY_CRED", "shell_cred")
    monkeypatch.chdir(project.root)

    expected = {"GEMINI_API_KEY": "shell_gem", "MY_CRED": "shell_cred", "has_PATH": True}
    assert cli.main(["compile", "--force"]) == 0
    assert json.loads(dump.read_text()) == expected

    dump.unlink()
    from_dotenv = env.apply(project.root)
    p = config.Project(project.root, from_dotenv)
    made = engines.make(p, prompts)
    assert made is not None
    made.ask(p, image_file, [(10.0, 10.0, 40.0, 40.0)])
    assert json.loads(dump.read_text()) == expected

    dump.unlink()
    doctor.default_probes(p).ping_agent("fake")
    assert json.loads(dump.read_text()) == expected


@pytest.mark.parametrize(
    "reply",
    [
        GOOD.replace("Material is lost.", "Keep ``` backticks inside."),
        "Here:\n```yaml\n" + GOOD.replace("Material is lost.", "Keep ``` backticks inside.") + "\n```",
        "Here:\n```YAML\n" + GOOD + "\n```",
        "Prose first.\n```text\nnot yaml: [\n```\n```yaml\n" + GOOD + "\n```",
        "Here:\n```yaml\n" + GOOD,
        "Here:\n```yaml\n" + GOOD + "\n````",
        "Here:\n  ```yaml\n" + "\n".join("  " + line for line in GOOD.splitlines()) + "\n  ```",
    ],
)
def test_compile_accepts_valid_reply_forms(project, reply):
    ask = replies(reply)
    prompts = compile_prompts(project, ask)
    assert len(ask.prompts) == 1 and prompts.classes[0].sam3 == ["pothole"]


def test_compile_keeps_inline_backticks_in_unquoted_last_field(project):
    yaml_text = GOOD.replace('"Cracks, patches, shadows."', "background with ``` ticks")
    prompts = compile_prompts(project, replies("Here:\n```yaml\n" + yaml_text + "\n```"))
    assert prompts.other == "background with ``` ticks"


def test_inline_code_with_text_after_backticks_is_not_a_fence(project):
    from anno_sam3.compile import BadReply

    reply = "```code``` example\n" + GOOD
    with pytest.raises(BadReply):
        compile_prompts(project, replies(*[reply] * 3))


def test_closing_fence_with_trailing_prose_is_bad_reply(project):
    from anno_sam3.compile import BadReply

    reply = f"Here:\n```yaml\n{GOOD}\n``` trailing prose\n"
    with pytest.raises(BadReply):
        compile_prompts(project, replies(*[reply] * 3))


def test_four_backtick_fence_is_not_closed_by_three(project):
    yaml_text = GOOD.replace('"Cracks, patches, shadows."', "|\n  first\n  ```\n  second")
    prompts = compile_prompts(project, replies("Here:\n````yaml\n" + yaml_text + "\n````"))
    assert prompts.other == "first\n```\nsecond\n"


def test_compile_first_valid_block_wins(project):
    first = GOOD.replace('"Cracks, patches, shadows."', '"first"')
    second = GOOD.replace('"Cracks, patches, shadows."', '"second"')
    prompts = compile_prompts(project, replies(f"```yaml\n{first}\n```\n```yaml\n{second}\n```"))
    assert prompts.other == "first"


def test_compile_bad_reply_carries_last_candidate_error(project):
    from anno_sam3.compile import BadReply

    no_other = GOOD.replace('other: "Cracks, patches, shadows."', 'other: ""')
    no_describe = GOOD.replace('describe: "Material is lost."', 'describe: ""')
    reply = f"Intro:\n```yaml\n{no_other}\n```\n```yaml\n{no_describe}\n```"
    with pytest.raises(BadReply, match="missing describe for class pothole") as err:
        compile_prompts(project, replies(*[reply] * 3))
    assert "other must be" not in str(err.value)


@pytest.mark.parametrize("mode", ["absent", "null", "blank"])
def test_compile_requires_describe(project, mode):
    from anno_sam3.compile import BadReply

    data = yaml.safe_load(GOOD)
    if mode == "absent":
        del data["classes"][0]["describe"]
    elif mode == "null":
        data["classes"][0]["describe"] = None
    else:
        data["classes"][0]["describe"] = " "
    text = yaml.safe_dump(data)
    ask = replies(*[text] * 3)
    with pytest.raises(BadReply, match="describe"):
        compile_prompts(project, ask)
    assert len(ask.prompts) == 3

    if mode in ("absent", "null"):
        project.prompts_yaml.write_text(text)
        assert load_prompts(project).classes[0].describe == ""


@pytest.mark.parametrize(
    "reply_kind, offset_mode",
    [
        ("stderr", "old_500_tail"),
        ("stderr", "new_300_head"),
        ("stderr", "new_500_tail"),
        ("bad_reply", "old_200_head"),
        ("bad_reply", "new_300_head"),
        ("bad_reply", "new_500_tail"),
    ],
)
def test_compile_masks_secret_across_limits(project, monkeypatch, capsys, reply_kind, offset_mode):
    secret = "FAKE_BOUNDARY_KEY_987654"
    monkeypatch.setenv("BOUNDARY_KEY", secret)
    monkeypatch.chdir(project.root)
    prefix = (
        "fake exited with code 7: "
        if reply_kind == "stderr"
        else "unusable reply (prompts.yaml needs a classes section): "
    )
    if offset_mode == "old_500_tail":
        body = "a" * 100 + secret + "b" * 490
    elif offset_mode == "old_200_head":
        body = "a" * 190 + secret + "b" * 400
    elif offset_mode == "new_300_head":
        body = "a" * (300 - len(prefix) - 10) + secret + "b" * 600
    else:
        body = "a" * 600 + secret + "b" * 490
    if reply_kind == "stderr":
        use_command(project, f"import sys; print({body!r}, file=sys.stderr); sys.exit(7)")
    else:
        use_command(project, f"print({body!r})")
    assert cli.main(["compile"]) == 1
    captured = capsys.readouterr()
    combined = captured.out + captured.err
    for i in range(len(secret) - 5):
        assert secret[i : i + 6] not in combined


def test_long_agent_error_is_shortened_keeping_exit_code_and_tail(project, monkeypatch, capsys):
    monkeypatch.chdir(project.root)
    body = "H" * 2000 + "M" * 2980 + "END_OF_STDERR_MARKER"
    assert len(body) == 5000
    use_command(project, f"import sys; print({body!r}, file=sys.stderr); sys.exit(7)")
    assert cli.main(["compile"]) == 1
    err = capsys.readouterr().err
    assert len(err) < 1000 and "code 7" in err and "END_OF_STDERR_MARKER" in err


@pytest.mark.parametrize(
    "reply_kind",
    [
        "invalid_api_key",
        "bad_flow",
        "good_then_login",
    ],
)
def test_compile_yaml_error_does_not_leak_key_excerpt(project, monkeypatch, capsys, reply_kind):
    secret = "FAKE_test_1234567890_abcdefghijk98765432"
    assert len(secret) == 40
    if reply_kind == "invalid_api_key":
        reply = f"Error: Invalid API key: {secret}"
    elif reply_kind == "bad_flow":
        reply = f"bad: [{secret}}}"
    else:
        reply = GOOD + f"Logged in with key {secret} (from environment)"
    monkeypatch.setenv("GEMINI_API_KEY", secret)
    monkeypatch.chdir(project.root)
    use_command(project, f"import sys; sys.stdout.write({reply!r})")
    assert cli.main(["compile"]) == 1
    captured = capsys.readouterr()
    combined = captured.out + captured.err
    assert "line " in captured.err and "column " in captured.err
    for i in range(len(secret) - 5):
        assert secret[i : i + 6] not in combined


@pytest.mark.parametrize(
    "content",
    [
        "export GEMINI_API_KEY=dotenv_gem\n",
        "\ufeffGEMINI_API_KEY=dotenv_gem\n",
    ],
)
def test_export_and_bom_dotenv_key_is_hidden_from_agent(project, tmp_path, monkeypatch, content):
    import os

    dump = tmp_path / "env_subset.json"
    dump_code = (
        "import json, os, pathlib; "
        f"pathlib.Path({str(dump)!r}).write_text(json.dumps({{"
        "'GEMINI_API_KEY': os.environ.get('GEMINI_API_KEY'), "
        "'has_PATH': 'PATH' in os.environ"
        "})); "
    )
    use_command(project, dump_code + f"print({GOOD!r})")
    (project.root / ".env").write_bytes(content.encode("utf-8"))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.chdir(project.root)
    try:
        assert cli.main(["compile", "--force"]) == 0
        assert os.environ.get("GEMINI_API_KEY") == "dotenv_gem"
        assert json.loads(dump.read_text()) == {"GEMINI_API_KEY": None, "has_PATH": True}
    finally:
        os.environ.pop("GEMINI_API_KEY", None)


def test_legacy_jev_key_env_is_hidden_in_compile_and_migrated_by_init(project, tmp_path, monkeypatch):
    import os

    from anno_sam3 import setup

    dump = tmp_path / "env_legacy.json"
    dump_code = (
        "import json, os, pathlib; "
        f"pathlib.Path({str(dump)!r}).write_text(json.dumps({{"
        "'MY_LEGACY_CRED': os.environ.get('MY_LEGACY_CRED'), "
        "'has_PATH': 'PATH' in os.environ"
        "})); "
    )
    cfg = {
        "sam3": {"device": "cuda"},
        "jev": {"key_env": "MY_LEGACY_CRED"},
        "compile": {
            "engine": "fake",
            "timeout": 20,
            "retries": 0,
            "commands": {"fake": [sys.executable, "-c", dump_code + f"print({GOOD!r})", "{prompt}"]},
        },
    }
    write_config(project, cfg)
    (project.root / ".env").write_text("MY_LEGACY_CRED=legacy_val\n", encoding="utf-8")
    monkeypatch.delenv("MY_LEGACY_CRED", raising=False)
    monkeypatch.chdir(project.root)
    try:
        assert cli.main(["compile", "--force"]) == 0
        assert json.loads(dump.read_text()) == {"MY_LEGACY_CRED": None, "has_PATH": True}
        setup.run_init(project.root, None, "none", None, False, say=lambda *a: None)
        migrated = json.loads(project.config_path.read_text())
        assert "jev" not in migrated and migrated["judge"]["jev"]["key_env"] == "MY_LEGACY_CRED"
    finally:
        os.environ.pop("MY_LEGACY_CRED", None)


def test_timeout_stops_agent_grandchild(project, tmp_path):
    import os
    import signal
    import time

    pid_file = tmp_path / "grandchild.pid"
    child_code = (
        "import pathlib, subprocess, sys, time; "
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid)); "
        "time.sleep(60)"
    )
    use_command(project, child_code, timeout=1)
    with pytest.raises(AgentError, match="longer than"):
        agent.ask(config.compile_config(project), "x", hide=())
    pid = int(pid_file.read_text())

    def alive(p):
        try:
            with open(f"/proc/{p}/stat", encoding="utf-8") as f:
                return f.read().rsplit(")", 1)[1].split()[0] != "Z"
        except (FileNotFoundError, ProcessLookupError):
            return False

    try:
        deadline = time.monotonic() + 2.0
        while alive(pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not alive(pid), f"grandchild {pid} survived timeout"
    finally:
        if alive(pid):
            os.kill(pid, signal.SIGKILL)
