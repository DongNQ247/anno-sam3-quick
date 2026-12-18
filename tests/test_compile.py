import json
import sys

import pytest
import yaml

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
    project.config_path.write_text(json.dumps(cfg))
    project.__dict__.pop("config", None)  # cached_property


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
    assert agent.ask(config.compile_config(project), "hello").strip() == "hello []"


@pytest.mark.parametrize("code, message", [("import sys; sys.exit('not logged in')", "not logged in"),
                                           ("import time; time.sleep(30)", "longer than")])
def test_agent_failures_are_reported(project, code, message):
    use_command(project, code, timeout=1)
    with pytest.raises(AgentError, match=message):
        agent.ask(config.compile_config(project), "x")


def test_missing_cli_and_unknown_engine(project):
    use_command(project, "", commands={"fake": ["no-such-cli-xyz", "{prompt}"]})
    with pytest.raises(AgentError, match="no-such-cli-xyz"):
        agent.ask(config.compile_config(project), "x")
    use_command(project, "", engine="gpt")
    with pytest.raises(ValueError, match="gpt"):
        agent.ask(config.compile_config(project), "x")


def test_unknown_engine_message_names_the_right_section():
    cfg = {"engine": "gpt", "timeout": 1, "commands": {}}
    with pytest.raises(ValueError, match="judge.agent.commands"):
        agent.ask(cfg, "x", section="judge")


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
    out = agent.ask(config.compile_config(project), "hi", {"sheet.png": b"x"})
    assert "['sheet.png']" in out and "hi" in out


def test_image_placeholder_is_the_first_attachment_name(project):
    use_command(project, "import sys; print(sys.argv[1])")
    cfg = config.compile_config(project)
    cfg["commands"]["fake"] = cfg["commands"]["fake"][:-1] + ["{image}|{prompt}"]
    assert agent.ask(cfg, "{image}", {"sheet.png": b"x"}).strip() == "sheet.png|{image}"
