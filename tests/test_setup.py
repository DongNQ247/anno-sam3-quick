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


def test_key_in_real_environment_is_kept_on_enter(tmp_path, monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "real")
    answers = iter(["claude", "jev", ""])
    setup.run_init(tmp_path, None, None, None, True, ask=lambda q: next(answers), secret=lambda q: "", say=quiet)
    assert "TYPESAFE_API_KEY" not in env.read(tmp_path)  # Enter keeps what the environment already has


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


def test_checkpoint_enter_keeps_the_default_file(tmp_path):
    (tmp_path / "models").mkdir()
    (tmp_path / "models/sam3.pt").write_bytes(b"x")
    answers = iter(["claude", "none", ""])
    asked = []
    setup.run_init(tmp_path, None, None, None, True, ask=lambda q: (asked.append(q), next(answers))[1],
                   secret=boom, say=quiet)
    assert "SAM3_CHECKPOINT" not in env.read(tmp_path) and "models/sam3.pt" in asked[-1]


def test_no_input_without_checkpoint_flag_is_noted_not_asked(tmp_path):
    said = []
    setup.run_init(tmp_path, None, None, None, False, ask=boom, secret=boom, say=said.append)
    assert "SAM3_CHECKPOINT" not in env.read(tmp_path) and any("doctor" in str(m) for m in said)


def test_checkpoint_flag_must_exist(tmp_path):
    with pytest.raises(ValueError, match="nope.pt"):
        setup.run_init(tmp_path, None, None, str(tmp_path / "nope.pt"), False, ask=boom, secret=boom, say=quiet)
    assert not (tmp_path / "config.json").exists()  # nothing was written


def test_existing_checkpoint_is_asked_with_the_old_value_as_default(tmp_path):
    old = tmp_path / "old.pt"
    new = tmp_path / "new.pt"
    old.write_bytes(b"x")
    new.write_bytes(b"x")
    env.save(tmp_path, {"SAM3_CHECKPOINT": str(old)})
    asked = []
    answers = iter(["claude", "none", str(new)])
    setup.run_init(tmp_path, None, None, None, True, ask=lambda q: (asked.append(q), next(answers))[1],
                   secret=boom, say=quiet)
    assert str(old) in asked[-1] and env.read(tmp_path)["SAM3_CHECKPOINT"] == str(new)


def test_existing_key_is_asked_hidden_enter_keeps_and_new_value_replaces(tmp_path):
    env.save(tmp_path, {"GEMINI_API_KEY": "OLDKEY99"})
    prompts, said = [], []

    def secret(question):
        prompts.append(question)
        return ""

    answers = iter(["claude", "gemini", ""])
    setup.run_init(tmp_path, None, None, None, True, ask=lambda q: next(answers), secret=secret, say=said.append)
    assert env.read(tmp_path)["GEMINI_API_KEY"] == "OLDKEY99"
    assert "OLDKEY99" not in " ".join(prompts + list(map(str, said)))
    answers = iter(["claude", "gemini", ""])
    setup.run_init(tmp_path, None, None, None, True, ask=lambda q: next(answers), secret=lambda q: "NEWKEY11",
                   say=said.append)
    assert env.read(tmp_path)["GEMINI_API_KEY"] == "NEWKEY11" and "NEWKEY11" not in " ".join(map(str, said))


def test_interactive_bad_checkpoint_flag_is_asked_again(tmp_path):
    good = tmp_path / "g.pt"
    good.write_bytes(b"x")
    answers = iter(["claude", "none", str(good)])
    setup.run_init(tmp_path, None, None, str(tmp_path / "nope.pt"), True, ask=lambda q: next(answers),
                   secret=boom, say=quiet)
    assert env.read(tmp_path)["SAM3_CHECKPOINT"] == str(good)


def test_rerun_fills_missing_parts_of_a_hand_written_judge_section(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"compile": {"engine": "claude"}, "judge": {"engine": "gemini"},
                                                       "sam3": {}}))
    setup.run_init(tmp_path, None, None, None, False, ask=boom, secret=boom, say=quiet)
    cfg = config_of(tmp_path)
    assert cfg["judge"]["gemini"]["model"] and cfg["judge"]["agent"]["commands"] and cfg["compile"]["commands"]


def test_gitignore_keeps_existing_lines_without_duplicates(tmp_path):
    (tmp_path / ".gitignore").write_text(".venv/\nwork/")
    setup.run_init(tmp_path, None, None, None, False, ask=boom, secret=boom, say=quiet)
    assert (tmp_path / ".gitignore").read_text().splitlines() == [".venv/", "work/", ".env"]


def test_old_project_gets_judge_section_and_loses_jev(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"jev": {"enabled": False}, "sam3": {"device": "cuda"}}))
    setup.run_init(tmp_path, None, "none", None, False, ask=boom, secret=boom, say=quiet)
    cfg = config_of(tmp_path)
    assert "jev" not in cfg and cfg["judge"]["engine"] == "none" and cfg["compile"]["engine"] == "claude"


def test_init_preserves_legacy_jev_key_env_without_overwriting_new(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "jev": {"key_env": "OLD_JEV"},
                "judge": {"engine": "jev", "jev": {"key_env": "NEW_JEV"}},
                "sam3": {"device": "cuda"},
            }
        )
    )
    setup.run_init(tmp_path, None, None, None, False, ask=boom, secret=boom, say=quiet)
    cfg = config_of(tmp_path)
    assert "jev" not in cfg and cfg["judge"]["jev"]["key_env"] == "NEW_JEV"


@pytest.mark.parametrize(
    "env_content",
    [
        "OLD_JEV=fake_old_secret\nNEW_JEV=fake_new_secret\n",
        "\ufeffexport OLD_JEV=fake_old_secret\nNEW_JEV=fake_new_secret\n",
        "OLD_JEV=fake_old_secret\n",
    ],
)
def test_init_stops_on_legacy_jev_conflict_with_old_name_in_dotenv(tmp_path, env_content):
    cfg_bytes = json.dumps(
        {
            "jev": {"key_env": "OLD_JEV"},
            "judge": {"engine": "jev", "jev": {"key_env": "NEW_JEV"}},
            "sam3": {"device": "cuda"},
        }
    ).encode("utf-8")
    env_bytes = env_content.encode("utf-8")
    (tmp_path / "config.json").write_bytes(cfg_bytes)
    (tmp_path / ".env").write_bytes(env_bytes)

    with pytest.raises(ValueError) as exc:
        setup.run_init(tmp_path, None, None, None, False, ask=boom, secret=boom, say=quiet)

    msg = str(exc.value)
    assert "OLD_JEV" in msg and "fake_old_secret" not in msg and "fake_new_secret" not in msg
    assert ".env" in msg and "remove OLD_JEV from .env" in msg
    assert "or remove" not in msg.lower() and "remove the old jev" not in msg.lower()
    assert (tmp_path / "config.json").read_bytes() == cfg_bytes
    assert (tmp_path / ".env").read_bytes() == env_bytes
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")) == [".env", "config.json"]


def test_init_after_removing_legacy_jev_key_hides_keys_from_compile_child(tmp_path):
    import os
    import subprocess
    import sys

    dump = tmp_path / "env.json"
    good_yaml = (
        "classes:\n"
        '  0: {name: pothole, sam3: [pothole], describe: "Hole."}\n'
        "ignore_classes: []\n"
        'other: "Background."\n'
    )
    dump_code = (
        "import json, os, pathlib; "
        f"pathlib.Path({str(dump)!r}).write_text(json.dumps({{"
        "'OLD_JEV': os.environ.get('OLD_JEV'), "
        "'NEW_JEV': os.environ.get('NEW_JEV'), "
        "'has_PATH': 'PATH' in os.environ"
        "})); "
        f"print({good_yaml!r})"
    )
    (tmp_path / "datasets").mkdir()
    (tmp_path / "datasets/data.yaml").write_text("names: {0: pothole}\n", encoding="utf-8")
    (tmp_path / "label.md").write_text("Label potholes.\n", encoding="utf-8")
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "jev": {"key_env": "OLD_JEV"},
                "judge": {"engine": "jev", "jev": {"key_env": "NEW_JEV"}},
                "sam3": {"device": "cpu"},
                "compile": {
                    "engine": "fake",
                    "timeout": 20,
                    "retries": 0,
                    "commands": {"fake": [sys.executable, "-c", dump_code, "{prompt}"]},
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / ".env").write_text("OLD_JEV=fake_old_secret\nNEW_JEV=fake_new_secret\n", encoding="utf-8")
    child_env = {k: v for k, v in os.environ.items() if k not in ("OLD_JEV", "NEW_JEV")}

    refused = subprocess.run(
        [sys.executable, "-m", "anno_sam3.cli", "init", "--no-input"],
        cwd=tmp_path,
        env=child_env,
        capture_output=True,
        text=True,
    )
    assert refused.returncode == 1
    assert "OLD_JEV" in refused.stderr and ".env" in refused.stderr
    assert "or remove" not in refused.stderr.lower() and "remove the old jev" not in refused.stderr.lower()
    assert "fake_old_secret" not in refused.stderr and "fake_new_secret" not in refused.stderr

    (tmp_path / ".env").write_text("NEW_JEV=fake_new_secret\n", encoding="utf-8")
    migrated = subprocess.run(
        [sys.executable, "-m", "anno_sam3.cli", "init", "--no-input"],
        cwd=tmp_path,
        env=child_env,
        capture_output=True,
        text=True,
    )
    assert migrated.returncode == 0
    cfg = config_of(tmp_path)
    assert "jev" not in cfg and cfg["judge"]["jev"]["key_env"] == "NEW_JEV"

    compiled = subprocess.run(
        [sys.executable, "-m", "anno_sam3.cli", "compile"],
        cwd=tmp_path,
        env=child_env,
        capture_output=True,
        text=True,
    )
    assert compiled.returncode == 0, compiled.stderr
    assert json.loads(dump.read_text(encoding="utf-8")) == {"OLD_JEV": None, "NEW_JEV": None, "has_PATH": True}


@pytest.mark.parametrize(
    "cfg_data, env_content, expected_key_env",
    [
        (
            {
                "jev": {"key_env": "OLD_JEV"},
                "judge": {"engine": "jev", "jev": {"key_env": "NEW_JEV"}},
                "sam3": {"device": "cuda"},
            },
            "NEW_JEV=fake_new\n",
            "NEW_JEV",
        ),
        (
            {
                "jev": {"key_env": "SAME_JEV"},
                "judge": {"engine": "jev", "jev": {"key_env": "SAME_JEV"}},
                "sam3": {"device": "cuda"},
            },
            "SAME_JEV=fake_same\n",
            "SAME_JEV",
        ),
        (
            {
                "jev": {"key_env": "OLD_JEV"},
                "sam3": {"device": "cuda"},
            },
            "OLD_JEV=fake_old\n",
            "OLD_JEV",
        ),
    ],
)
def test_init_migrates_legacy_jev_without_dotenv_conflict(tmp_path, cfg_data, env_content, expected_key_env):
    (tmp_path / "config.json").write_text(json.dumps(cfg_data), encoding="utf-8")
    (tmp_path / ".env").write_text(env_content, encoding="utf-8")
    setup.run_init(tmp_path, None, "none", None, False, ask=boom, secret=boom, say=quiet)
    cfg = config_of(tmp_path)
    assert "jev" not in cfg and cfg["judge"]["jev"]["key_env"] == expected_key_env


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


def test_init_fills_nested_keys_without_overwriting(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "compile": {"engine": "codex"},
                "sam3": None,
                "judge": {"engine": "gemini", "gemini": {"model": "mine"}, "jev": None},
            }
        )
    )
    setup.run_init(tmp_path, None, None, None, False, ask=boom, secret=boom, say=quiet)
    cfg = config_of(tmp_path)
    assert cfg["judge"]["gemini"]["model"] == "mine" and cfg["judge"]["gemini"]["key_env"] == "GEMINI_API_KEY"
    assert cfg["judge"]["jev"]["model"] and cfg["sam3"]["device"] == "cuda"


@pytest.mark.parametrize("section", ["compile", "judge"])
def test_bad_saved_engine_no_input_is_an_error_and_changes_nothing(tmp_path, section):
    first_run(tmp_path)
    cfg = config_of(tmp_path)
    cfg[section]["engine"] = "gpt"
    text = json.dumps(cfg)
    (tmp_path / "config.json").write_text(text)
    with pytest.raises(ValueError, match="gpt"):
        setup.run_init(tmp_path, None, None, None, False, ask=boom, secret=boom, say=quiet)
    assert (tmp_path / "config.json").read_text() == text


def test_bad_saved_engine_is_asked_until_replaced(tmp_path):
    first_run(tmp_path)
    cfg = config_of(tmp_path)
    cfg["judge"]["engine"] = "gpt"
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    said, answers = [], iter(["", "", "none", ""])
    setup.run_init(tmp_path, None, None, None, True, ask=lambda q: next(answers), secret=boom, say=said.append)
    assert config_of(tmp_path)["judge"]["engine"] == "none" and any("gpt" in str(m) for m in said)


def test_hand_added_compile_engine_is_kept(tmp_path):
    first_run(tmp_path)
    cfg = config_of(tmp_path)
    cfg["compile"]["engine"] = "mine"
    cfg["compile"]["commands"]["mine"] = ["mine", "{prompt}"]
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    setup.run_init(tmp_path, None, None, None, False, ask=boom, secret=boom, say=quiet)
    assert config_of(tmp_path)["compile"]["engine"] == "mine"


@pytest.mark.parametrize("by_flag", [True, False])
def test_compile_engine_added_in_commands_can_be_chosen(tmp_path, by_flag):
    first_run(tmp_path)
    cfg = config_of(tmp_path)
    cfg["compile"]["commands"]["mine"] = ["mine", "{prompt}"]
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    answers = iter(["", ""] if by_flag else ["mine", "", ""])
    flag = "mine" if by_flag else None
    setup.run_init(tmp_path, flag, None, None, True, ask=lambda q: next(answers), secret=lambda q: "", say=quiet)
    assert config_of(tmp_path)["compile"]["engine"] == "mine"


def test_init_again_keeps_the_judge_command_of_an_old_project(tmp_path):
    first_run(tmp_path)
    old = ["claude", "-p", "{prompt}", "--allowedTools", "Read"]
    cfg = config_of(tmp_path)
    cfg["judge"]["agent"]["commands"]["claude"] = old
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    setup.run_init(tmp_path, None, None, None, False, ask=boom, secret=boom, say=quiet)
    assert config_of(tmp_path)["judge"]["agent"]["commands"]["claude"] == old


@pytest.mark.parametrize("text", ["[]", "null", '"x"', "123"])
def test_cli_init_non_object_config_is_one_line_error_and_leaves_file(tmp_path, monkeypatch, capsys, text):
    (tmp_path / "config.json").write_text(text)
    monkeypatch.chdir(tmp_path)
    assert cli.main(["init", "--no-input"]) == 1
    err = capsys.readouterr().err
    assert err.strip() == "error: cannot read config.json: expected a JSON object"
    assert (tmp_path / "config.json").read_text() == text


@pytest.mark.parametrize("section", ["compile", "judge"])
def test_non_string_saved_engine_no_input_is_value_error_not_type_error(tmp_path, section):
    first_run(tmp_path)
    cfg = config_of(tmp_path)
    cfg[section]["engine"] = []
    text = json.dumps(cfg)
    (tmp_path / "config.json").write_text(text)
    with pytest.raises(ValueError, match="invalid"):
        setup.run_init(tmp_path, None, None, None, False, ask=boom, secret=boom, say=quiet)
    assert (tmp_path / "config.json").read_text() == text


def test_init_tightens_an_existing_env_file(tmp_path, monkeypatch):
    import os
    import stat

    env_path = tmp_path / ".env"
    env_path.write_text("GEMINI_API_KEY=existing\n")
    env_path.chmod(0o644)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    try:
        assert cli.main(["init", "--no-input"]) == 0
    finally:
        os.environ.pop("GEMINI_API_KEY", None)
    assert stat.S_IMODE(env_path.stat().st_mode) == 0o600
    assert env_path.read_text() == "GEMINI_API_KEY=existing\n"


def test_ctrl_d_ends_init(tmp_path, monkeypatch):
    import io
    import sys

    class EofTty(io.StringIO):
        def isatty(self):
            return True

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "stdin", EofTty(""))
    assert cli.main(["init"]) == 130
