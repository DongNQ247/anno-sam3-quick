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


@pytest.mark.parametrize("text", ["names: [", "other: 1\n", "names: pothole\n", "[]\n", "", "names: {[0]: cat}\n"])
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


@pytest.mark.parametrize(
    "names",
    [
        "{cat: pothole}",
        '{"0": pothole}',
        "{-1: pothole}",
        "{true: pothole}",
        "{false: cat}",
        "{0.0: cat}",
        "{0: cat, false: dog}",
        "{1: a, 1.0: b}",
        "{0: cat, 0: dog}",
        '{0: ""}',
        "{0: 5}",
        "{0: null}",
        "{0: other}",
        "{0: pothole, 1: pothole}",
    ],
)
def test_bad_classes_are_explained(project, names):
    project.data_yaml.write_text(f"names: {names}\n")
    with pytest.raises(ValueError, match="datasets/data.yaml"):
        _ = project.classes


def test_gapped_class_ids_still_load(project):
    project.data_yaml.write_text("names: {0: pothole, 3: unsure}\n")
    assert project.classes == {0: "pothole", 3: "unsure"}


@pytest.mark.parametrize(
    "text, expected",
    [
        ("defaults: &d {train: train/images, val: val/images}\n<<: *d\ntrain: local/train\nnames: [cat]\n", {0: "cat"}),
        ("base: &base {0: cat, 1: dog}\nnames: {<<: *base, 1: bird}\n", {0: "cat", 1: "bird"}),
        ("base: &base {0: cat}\nnames: {<<: *base, 0: dog}\n", {0: "dog"}),
        ("a: &a {0: cat}\nb: &b {<<: *a, 1: dog}\nnames: *b\nz: {<<: *b}\n", None),
        ("a: &a {0: cat}\nb: &b {<<: *a, 0: bird, 1: dog}\nnames: {<<: *b, 1: fish}\n", None),
        ("train: a\ntrain: b\nnames: [cat]\n", {0: "cat"}),
        ("names: {0: cat, 0: dog}\nnames: {0: bird}\n", {0: "bird"}),
    ],
)
def test_data_yaml_allows_merges_and_non_names_duplicates(project, text, expected):
    project.data_yaml.write_text(text)
    if expected is None:
        expected = yaml.safe_load(text)["names"]
    assert project.classes == expected


@pytest.mark.parametrize(
    "text",
    [
        "base: &b {0: cat, false: dog}\nnames: *b\n",
        "base: &b {1: a, 1.0: b}\nnames: *b\n",
        "base: &b {0: cat, 0: dog}\nnames: *b\n",
        "base: &b {0: cat, false: dog}\nnames: {<<: *b}\n",
        "base: &b {1: a, 1.0: b}\nnames: {<<: *b}\n",
        "base: &b {0: cat, 0: dog}\nnames: {<<: *b}\n",
        "base: &b {2: fish}\nnames: {<<: *b, 0: cat, false: dog}\n",
        "base: &b {2: fish}\nnames: {<<: *b, 1: a, 1.0: b}\n",
        "base: &b {2: fish}\nnames: {<<: *b, 0: cat, 0: dog}\n",
        "base: &base {0: cat}\nnames: {<<: *base, false: dog}\n",
        "base: &base {0: cat}\nnames: {<<: *base, 0.0: dog}\n",
        "base: &base {0: cat}\nnames: {<<: *base, -1: dog}\n",
        'base: &base {0: cat}\nnames: {<<: *base, "0": dog}\n',
        "defaults: &d {names: {0: cat, 0: dog}}\n<<: *d\n",
        "a: &a {0: cat}\nb: &b {1: bird, 1: dog}\nnames: {<<: [*a, *b]}\n",
        "names: {0: cat}\nnames: {0: bird, 0: dog}\n",
    ],
)
def test_bad_names_duplicates_via_alias_or_merge(project, text):
    project.data_yaml.write_text(text)
    with pytest.raises(ValueError, match="datasets/data.yaml"):
        _ = project.classes


def test_self_merging_mapping_does_not_hang_or_traceback(project):
    project.data_yaml.write_text("&r\n<<: *r\n")
    with pytest.raises(ValueError, match="cannot read datasets/data.yaml") as exc:
        _ = project.classes
    assert "\n" not in str(exc.value)

    project.__dict__.pop("classes", None)
    project.data_yaml.write_text("names: &n {<<: *n, 0: cat}\n")
    assert project.classes == {0: "cat"}


@pytest.mark.parametrize(
    "field, value",
    [
        ("ignore_classes", "0"),
        ("ignore_classes", "false"),
        ("ignore_classes", '""'),
        ("describe", "false"),
        ("describe", "0"),
        ("describe", "[]"),
    ],
)
def test_wrong_types_are_not_defaults(field, value):
    data = yaml.safe_load(PROMPTS_YAML)
    if field == "ignore_classes":
        data["ignore_classes"] = yaml.safe_load(value)
    else:
        data["classes"][0]["describe"] = yaml.safe_load(value)
    with pytest.raises(ValueError, match=field):
        parse_prompts(data, {0: "pothole", 3: "unsure"})


def test_absent_or_null_ignore_and_describe_use_defaults():
    for val in ("absent", None):
        data = yaml.safe_load(PROMPTS_YAML)
        if val == "absent":
            del data["ignore_classes"]
            del data["classes"][0]["describe"]
        else:
            data["ignore_classes"] = None
            data["classes"][0]["describe"] = None
        parsed = parse_prompts(data, {0: "pothole", 3: "unsure"})
        assert parsed.ignore == [] and parsed.classes[0].describe == ""


def test_bool_class_key_in_prompts_is_rejected_in_load_and_compile(project):
    from anno_sam3.compile import BadReply, compile_prompts

    text = PROMPTS_YAML.replace("  0: {name: pothole", "  false: {name: pothole")
    project.prompts_yaml.write_text(text)
    with pytest.raises(ValueError, match="class ids"):
        config.load_prompts(project)
    project.prompts_yaml.unlink()
    with pytest.raises(BadReply, match="class ids"):
        compile_prompts(project, lambda prompt: text)


def test_float_class_key_in_prompts_is_rejected_in_load_and_compile(project):
    from anno_sam3.compile import BadReply, compile_prompts

    text = PROMPTS_YAML.replace("  0: {name: pothole", "  0.0: {name: pothole")
    project.prompts_yaml.write_text(text)
    with pytest.raises(ValueError, match="class ids"):
        config.load_prompts(project)
    project.prompts_yaml.unlink()
    with pytest.raises(BadReply, match="class ids"):
        compile_prompts(project, lambda prompt: text)


def test_unreadable_dotenv_is_one_line_error(project, monkeypatch, capsys):
    (project.root / ".env").write_bytes("A=1\n".encode("utf-16"))
    monkeypatch.chdir(project.root)
    assert cli.main(["doctor"]) == 1
    err = capsys.readouterr().err
    assert ".env" in err and "Traceback" not in err and len(err.strip().splitlines()) == 1
