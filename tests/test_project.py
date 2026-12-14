import pytest

from anno_sam3 import cli, config, files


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
