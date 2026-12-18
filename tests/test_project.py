import pytest
import yaml
from conftest import PROMPTS_YAML

from anno_sam3 import cli, config, files
from anno_sam3.config import parse_prompts


def test_init_creates_then_keeps(tmp_path):
    created, kept = config.init(tmp_path)
    assert {"config.json", "label.md", "datasets/data.yaml"} <= set(created) and not kept
    assert (tmp_path / "datasets/images").is_dir() and (tmp_path / "models").is_dir()
    assert config.init(tmp_path)[0] == []
    assert config.Project(tmp_path).config["judge"]["engine"] == "none"


def test_duplicate_stem_is_an_error(tmp_path):
    (tmp_path / "a.jpg").touch()
    (tmp_path / "a.png").touch()
    with pytest.raises(ValueError, match="a.jpg.*a.png"):
        files.images(tmp_path)


@pytest.mark.parametrize("names", ["names: [pothole, unsure]", "names: {0: pothole, 1: unsure}"])
def test_classes_from_list_or_dict(tmp_path, names):
    config.init(tmp_path)
    (tmp_path / "datasets/data.yaml").write_text(names)
    assert config.Project(tmp_path).classes == {0: "pothole", 1: "unsure"}


def test_write_new_keeps_existing(tmp_path):
    assert files.write_new(tmp_path / "x.txt", "one")
    assert not files.write_new(tmp_path / "x.txt", "two")
    assert (tmp_path / "x.txt").read_text() == "one" and len(list(tmp_path.iterdir())) == 1


def test_cli_init_prints_created_and_kept(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["init"]) == 0
    assert "created config.json" in capsys.readouterr().out
    assert cli.main(["init"]) == 0
    assert "kept config.json" in capsys.readouterr().out


@pytest.mark.parametrize("text", ["names: [", "other: 1\n", "names: pothole\n", "[]\n", ""])
def test_unusable_data_yaml_is_one_line_error(project, text):
    project.data_yaml.write_text(text)
    with pytest.raises(ValueError, match="cannot read datasets/data.yaml") as e:
        _ = project.classes
    assert "\n" not in str(e.value)


def test_config_that_is_not_an_object_is_an_error(project):
    project.config_path.write_text("[]")
    with pytest.raises(ValueError, match="config.json"):
        _ = project.config


@pytest.mark.parametrize("ignore", ["[[0]]", "[{a: 1}]", "[true]", "['0']"])
def test_non_integer_ignore_class_is_a_value_error(ignore):
    text = PROMPTS_YAML.replace("ignore_classes: [3]", f"ignore_classes: {ignore}")
    with pytest.raises(ValueError, match="ignore_classes"):
        parse_prompts(yaml.safe_load(text), {0: "pothole", 3: "unsure"})


def test_written_files_get_normal_permissions_without_mktemp(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.mktemp", lambda *a, **k: pytest.fail("mktemp is deprecated"))
    (tmp_path / "plain").write_text("x")
    files.write(tmp_path / "a", "x")
    assert files.write_new(tmp_path / "b", "x")
    assert {(tmp_path / n).stat().st_mode for n in ("a", "b")} == {(tmp_path / "plain").stat().st_mode}
    assert sorted(f.name for f in tmp_path.iterdir()) == ["a", "b", "plain"]


def test_bad_encoding_data_yaml_names_the_file(project):
    project.data_yaml.write_bytes("names: [pothole]\n".encode("utf-16"))
    with pytest.raises(ValueError, match="cannot read datasets/data.yaml") as e:
        _ = project.classes
    assert "\n" not in str(e.value)


def test_long_filename_within_previous_limit_can_be_written(tmp_path):
    target = tmp_path / ("a" * 235)
    files.write(target, "ok")
    assert target.read_text() == "ok"
