import json

import pytest

from anno_sam3 import cli, env, setup


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in ("SAM3_CHECKPOINT", "GEMINI_API_KEY", "TYPESAFE_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def boom(*args):
    raise AssertionError("must not ask")


def quiet(*args):
    pass


def first_run(root):
    ckpt = root / "sam3.pt"
    ckpt.write_bytes(b"x")
    answers = iter(["claude", "gemini", str(ckpt)])
    setup.run_init(root, None, None, None, True, ask=lambda q: next(answers), secret=lambda q: "KEY1", say=quiet)


def config_of(root):
    return json.loads((root / "config.json").read_text())


def test_interactive_writes_config_env_gitignore(tmp_path):
    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"x")
    answers = iter(["codex", "gemini", str(ckpt)])
    setup.run_init(tmp_path, None, None, None, True, ask=lambda q: next(answers), secret=lambda q: "KEY1", say=quiet)
    cfg = config_of(tmp_path)
    assert cfg["compile"]["engine"] == "codex" and cfg["judge"]["engine"] == "gemini"
    assert env.read(tmp_path) == {"GEMINI_API_KEY": "KEY1", "SAM3_CHECKPOINT": str(ckpt)}
    lines = (tmp_path / ".gitignore").read_text().splitlines()
    assert ".env" in lines and "work/" in lines


def test_rerun_keeps_everything_else(tmp_path):
    first_run(tmp_path)
    cfg = config_of(tmp_path)
    cfg["compile"]["commands"]["claude"] = ["mine"]
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    env.save(tmp_path, {"OTHER": "z"})
    setup.run_init(tmp_path, None, None, None, True, ask=lambda q: "", secret=lambda q: "", say=quiet)
    assert config_of(tmp_path)["compile"]["commands"]["claude"] == ["mine"]
    assert config_of(tmp_path)["judge"]["engine"] == "gemini"  # Enter keeps the current choice
    kept = env.read(tmp_path)
    assert kept["OTHER"] == "z" and kept["GEMINI_API_KEY"] == "KEY1"
    assert (tmp_path / ".gitignore").read_text().count(".env") == 1


def test_no_input_uses_flags_and_never_asks(tmp_path):
    setup.run_init(tmp_path, "agy", "none", None, False, ask=boom, secret=boom, say=quiet)
    assert config_of(tmp_path)["compile"]["engine"] == "agy"


def test_no_input_without_flags_uses_defaults(tmp_path):
    setup.run_init(tmp_path, None, None, None, False, ask=boom, secret=boom, say=quiet)
    cfg = config_of(tmp_path)
    assert cfg["compile"]["engine"] == "claude" and cfg["judge"]["engine"] == "none"


def test_unknown_engine_no_input_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="gpt"):
        setup.run_init(tmp_path, "gpt", None, None, False, ask=boom, secret=boom, say=quiet)


def test_unknown_answer_is_asked_again(tmp_path):
    answers = iter(["gpt", "claude", "none", ""])
    said = []
    setup.run_init(tmp_path, None, None, None, True, ask=lambda q: next(answers), secret=boom, say=said.append)
    assert config_of(tmp_path)["compile"]["engine"] == "claude" and any("gpt" in str(m) for m in said)


def test_existing_key_is_not_asked_again(tmp_path):
    env.save(tmp_path, {"GEMINI_API_KEY": "old"})
    setup.run_init(tmp_path, "claude", "gemini", None, False, ask=boom, secret=boom, say=quiet)
    assert env.read(tmp_path)["GEMINI_API_KEY"] == "old"


def test_key_in_real_environment_is_not_asked_either(tmp_path, monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "real")
    answers = iter(["claude", "jev", ""])
    setup.run_init(tmp_path, None, None, None, True, ask=lambda q: next(answers), secret=boom, say=quiet)
    assert "TYPESAFE_API_KEY" not in env.read(tmp_path)


def test_empty_key_is_skipped_with_a_reminder(tmp_path):
    said = []
    answers = iter(["claude", "gemini", ""])
    setup.run_init(tmp_path, None, None, None, True, ask=lambda q: next(answers), secret=lambda q: "", say=said.append)
    assert "GEMINI_API_KEY" not in env.read(tmp_path) and any("init" in str(m) for m in said)


def test_secret_prompt_never_echoes_value_into_say(tmp_path):
    said = []
    answers = iter(["claude", "gemini", ""])
    setup.run_init(tmp_path, None, None, None, True, ask=lambda q: next(answers), secret=lambda q: "TOPSECRET",
                   say=said.append)
    assert "TOPSECRET" not in " ".join(map(str, said))


def test_missing_checkpoint_is_asked_again_until_it_exists(tmp_path):
    ckpt = tmp_path / "real.pt"
    ckpt.write_bytes(b"x")
    answers = iter(["claude", "none", str(tmp_path / "nope.pt"), str(ckpt)])
    setup.run_init(tmp_path, None, None, None, True, ask=lambda q: next(answers), secret=boom, say=quiet)
    assert env.read(tmp_path)["SAM3_CHECKPOINT"] == str(ckpt)


def test_checkpoint_not_asked_when_default_file_exists(tmp_path):
    (tmp_path / "models").mkdir()
    (tmp_path / "models/sam3.pt").write_bytes(b"x")
    answers = iter(["claude", "none"])
    setup.run_init(tmp_path, None, None, None, True, ask=lambda q: next(answers), secret=boom, say=quiet)
    assert "SAM3_CHECKPOINT" not in env.read(tmp_path)


def test_no_input_missing_checkpoint_is_noted_not_asked(tmp_path):
    said = []
    setup.run_init(tmp_path, None, None, str(tmp_path / "nope.pt"), False, ask=boom, secret=boom, say=said.append)
    assert env.read(tmp_path)["SAM3_CHECKPOINT"] == str(tmp_path / "nope.pt") and any("doctor" in str(m) for m in said)


def test_gitignore_keeps_existing_lines_without_duplicates(tmp_path):
    (tmp_path / ".gitignore").write_text(".venv/\nwork/")
    setup.run_init(tmp_path, None, None, None, False, ask=boom, secret=boom, say=quiet)
    assert (tmp_path / ".gitignore").read_text().splitlines() == [".venv/", "work/", ".env"]


def test_old_project_gets_judge_section_and_loses_jev(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"jev": {"enabled": False}, "sam3": {"device": "cuda"}}))
    setup.run_init(tmp_path, None, "none", None, False, ask=boom, secret=boom, say=quiet)
    cfg = config_of(tmp_path)
    assert "jev" not in cfg and cfg["judge"]["engine"] == "none" and cfg["compile"]["engine"] == "claude"


def test_key_is_not_a_cli_option():
    with pytest.raises(SystemExit):
        cli.main(["init", "--gemini-key", "x"])


def test_cli_init_flags_and_no_input(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["init", "--compile", "codex", "--judge", "none", "--no-input"]) == 0
    assert config_of(tmp_path)["compile"]["engine"] == "codex"


def test_cli_init_unknown_engine_is_an_error_message(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["init", "--judge", "gpt", "--no-input"]) == 1
    assert "gpt" in capsys.readouterr().err
