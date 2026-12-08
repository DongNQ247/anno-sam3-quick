import pytest
import yaml

from anno_sam3 import cli, config
from anno_sam3.compile import compile_prompts
from anno_sam3.config import load_prompts, parse_prompts

GOOD = """
classes:
  0: {name: pothole, sam3: [pothole], jev: "Material is lost."}
  3: {name: unsure, sam3: [], jev: "Cannot be judged."}
ignore_classes: [3]
other: "Cracks, patches, shadows."
"""
CLASSES = {0: "pothole", 3: "unsure"}
MISSING_CLASS = 'classes:\n  0: {name: pothole, sam3: [pothole], jev: x}\nignore_classes: []\nother: y\n'
FIVE_PHRASES = GOOD.replace("sam3: [pothole]", "sam3: [a, b, c, d, e]")
UNKNOWN_IGNORE = GOOD.replace("ignore_classes: [3]", "ignore_classes: [7]")
EMPTY_OTHER = GOOD.replace('other: "Cracks, patches, shadows."', 'other: ""')
WRONG_NAME = GOOD.replace("name: pothole", "name: hole")
EMPTY_PHRASE = GOOD.replace("sam3: [pothole]", 'sam3: [" "]')


def test_compile_writes_valid_yaml_and_sends_no_image(project, fake_client):
    client = fake_client(["```yaml\n" + GOOD + "\n```"])
    prompts = compile_prompts(project, client, sleep=lambda s: None)
    assert prompts.classes[0].sam3 == ["pothole"] and project.prompts_yaml.exists()
    assert load_prompts(project) == prompts
    content = client.requests[0]["messages"][0]["content"]
    assert isinstance(content, str) and "Gán ổ gà." in content and "3: unsure" in content


def test_compile_retries_then_fails(project, fake_client):
    client = fake_client(["nonsense"] * 3)
    with pytest.raises(ValueError):
        compile_prompts(project, client, sleep=lambda s: None)
    assert len(client.requests) == 3 and not project.prompts_yaml.exists()


def test_compile_keeps_existing_without_force(project, fake_client):
    project.prompts_yaml.write_text("mine")
    with pytest.raises(FileExistsError):
        compile_prompts(project, fake_client([GOOD]), sleep=lambda s: None)
    assert project.prompts_yaml.read_text() == "mine"
    compile_prompts(project, fake_client([GOOD]), force=True, sleep=lambda s: None)
    assert project.prompts_yaml.read_text() != "mine"


@pytest.mark.parametrize("bad", [MISSING_CLASS, FIVE_PHRASES, UNKNOWN_IGNORE, EMPTY_OTHER, WRONG_NAME, EMPTY_PHRASE])
def test_parse_rejects(bad):
    with pytest.raises(ValueError):
        parse_prompts(yaml.safe_load(bad), CLASSES)


def test_parse_rejects_class_named_other():
    with pytest.raises(ValueError):
        parse_prompts(yaml.safe_load(GOOD.replace("name: pothole", "name: other")), {0: "other", 3: "unsure"})


def test_cli_compile_without_key_fails(project, monkeypatch, capsys):
    monkeypatch.chdir(project.root)
    monkeypatch.delenv("SHOPDONK_API_KEY", raising=False)
    assert cli.main(["compile"]) == 1
    assert "SHOPDONK_API_KEY" in capsys.readouterr().err


def test_cli_compile_reports_classes_without_phrases(project, monkeypatch, capsys, fake_client):
    monkeypatch.chdir(project.root)
    monkeypatch.setenv("SHOPDONK_API_KEY", "test")
    monkeypatch.setattr("anno_sam3.compile.client", lambda cfg: fake_client([GOOD]))
    assert cli.main(["compile"]) == 0
    assert "unsure" in capsys.readouterr().out
    assert config.Project(project.root).prompts_yaml.exists()
