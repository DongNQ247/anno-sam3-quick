import os
import stat
from pathlib import Path

import pytest

from anno_sam3 import config, env


def test_read_handles_quotes_equals_comments(tmp_path):
    (tmp_path / ".env").write_text("# c\n\nA=1\nB=\"x y\"\nC=k=v==\nD='q'\n")
    assert env.read(tmp_path) == {"A": "1", "B": "x y", "C": "k=v==", "D": "q"}


def test_read_without_file_is_empty(tmp_path):
    assert env.read(tmp_path) == {}


def test_save_keeps_other_lines_and_mode(tmp_path):
    (tmp_path / ".env").write_text("# keep\nA=1\nB=2\n")
    env.save(tmp_path, {"B": "3", "C": "4"})
    assert (tmp_path / ".env").read_text() == "# keep\nA=1\nB=3\nC=4\n"
    assert stat.S_IMODE((tmp_path / ".env").stat().st_mode) == 0o600


def test_save_creates_file_with_mode(tmp_path):
    env.save(tmp_path, {"A": "x=y"})
    assert env.read(tmp_path) == {"A": "x=y"}
    assert stat.S_IMODE((tmp_path / ".env").stat().st_mode) == 0o600


def test_apply_never_overrides_real_environment(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("X=file\nY=file\n")
    monkeypatch.setenv("X", "real")
    monkeypatch.delenv("Y", raising=False)
    try:
        added = env.apply(tmp_path)
        assert added == {"Y"}
        assert os.environ["X"] == "real" and os.environ["Y"] == "file"
    finally:
        os.environ.pop("Y", None)


def test_mask_survives_a_broken_config(project):
    project.config_path.write_text("{")
    assert config.key_names(project) == {"TYPESAFE_API_KEY", "GEMINI_API_KEY"}
    project.config_path.unlink()
    assert config.key_names(project) == {"TYPESAFE_API_KEY", "GEMINI_API_KEY"}


def test_save_removes_duplicate_lines(tmp_path):
    env_path = tmp_path / ".env"
    env_path.write_text("A=1\n# c\nB=2\nA=3\n")
    env.save(tmp_path, {"A": "9"})
    lines = env_path.read_text().splitlines()
    assert sum(line.startswith("A=") for line in lines) == 1
    assert env.read(tmp_path)["A"] == "9"
    assert "# c" in lines and "B=2" in lines


def test_mask_hides_longer_key_containing_shorter_key(monkeypatch):
    monkeypatch.setenv("SHORT_KEY", "SECRET123")
    monkeypatch.setenv("LONG_KEY", "PREFIX_SECRET123_SUFFIX")
    assert env.mask("saw PREFIX_SECRET123_SUFFIX and SECRET123") == "saw *** and ***"


def test_mask_shortens_long_message_after_masking(monkeypatch):
    secret = "FAKE_BOUNDARY_KEY_987654"
    monkeypatch.setenv("BOUNDARY_KEY", secret)
    head = "exit code 7: " + "a" * (300 - len("exit code 7: ") - 10)
    tail = "b" * (500 - 10 - len("END_STDERR")) + "END_STDERR"
    raw = head + secret + "m" * 4200 + secret + tail
    masked = env.mask(raw)
    assert len(masked) < 1000
    assert masked.startswith("exit code 7:") and masked.endswith("END_STDERR")
    for i in range(len(secret) - 5):
        assert secret[i : i + 6] not in masked


@pytest.mark.parametrize(
    "content",
    [
        "export GEMINI_API_KEY=old\n",
        "\ufeffGEMINI_API_KEY=old\n",
        "\ufeffexport GEMINI_API_KEY=old\n",
    ],
)
def test_read_and_save_handle_export_and_bom(tmp_path, content):
    env_path = tmp_path / ".env"
    env_path.write_bytes(content.encode("utf-8"))
    assert env.read(tmp_path) == {"GEMINI_API_KEY": "old"}
    env.save(tmp_path, {"GEMINI_API_KEY": "new"})
    assert env_path.read_text(encoding="utf-8").splitlines() == ["GEMINI_API_KEY=new"]
    assert env.read(tmp_path) == {"GEMINI_API_KEY": "new"}


def test_read_keeps_export_prefix_in_variable_name(tmp_path):
    (tmp_path / ".env").write_text("export_FOO=bar\n", encoding="utf-8")
    assert env.read(tmp_path) == {"export_FOO": "bar"}


def test_read_handles_export_tab(tmp_path):
    (tmp_path / ".env").write_text("export\tNAME=x\n", encoding="utf-8")
    assert env.read(tmp_path) == {"NAME": "x"}


def test_legacy_jev_key_env_is_hidden_when_judge_section_exists(project):
    import json

    project.config_path.write_text(
        json.dumps(
            {
                "jev": {"key_env": "OLD_JEV"},
                "judge": {"engine": "jev", "jev": {"key_env": "NEW_JEV"}},
                "sam3": {"device": "cuda"},
            }
        ),
        encoding="utf-8",
    )
    p = config.Project(project.root, ("OLD_JEV", "NEW_JEV"))
    assert config.hidden_keys(p) == {"OLD_JEV", "NEW_JEV"}


def test_mask_keeps_exact_head_300_and_tail_500():
    head = "".join(chr(ord("a") + i % 26) for i in range(300))
    tail = "".join(chr(ord("A") + i % 26) for i in range(500))
    masked = env.mask(head + "0" * 200 + tail)
    assert masked == f"{head}...{tail}"


def test_checkpoint_path(project, monkeypatch):
    monkeypatch.delenv("SAM3_CHECKPOINT", raising=False)
    assert config.checkpoint_path(project) == project.root / "models/sam3.pt"
    monkeypatch.setenv("SAM3_CHECKPOINT", "~/m/sam3.pt")
    assert config.checkpoint_path(project) == Path.home() / "m/sam3.pt"
    monkeypatch.setenv("SAM3_CHECKPOINT", "rel/sam3.pt")
    assert config.checkpoint_path(project) == project.root / "rel/sam3.pt"
