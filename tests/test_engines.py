import ast
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import set_engine

from anno_sam3 import config, engines, judge


def test_make_none_gives_no_judge_and_missing_key_is_explained(project, prompts, monkeypatch):
    assert engines.make(project, prompts) is None
    set_engine(project, "gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        engines.make(project, prompts)


def test_make_unknown_engine_is_explained(project, prompts):
    set_engine(project, "gpt")
    with pytest.raises(ValueError, match="gpt"):
        engines.make(project, prompts)


@pytest.mark.parametrize("engine", list(config.HTTP_JUDGES))
def test_every_http_judge_in_the_table_is_built(project, prompts, monkeypatch, engine):
    set_engine(project, engine)
    section = config.judge_config(project)[engine]
    monkeypatch.setenv(section["key_env"], "k")
    assert type(engines.make(project, prompts)).__module__ == f"anno_sam3.{engine}"


def test_no_judge_does_not_load_the_typesafe_sdk():
    code = "import sys, anno_sam3.cli; sys.exit('typesafe_sdk' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_judge_does_not_import_the_engines():
    tree = ast.parse(Path(judge.__file__).read_text(encoding="utf-8"))
    imported = {
        name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for name in [node.module, *(f"{node.module}.{a.name}" for a in node.names)]
    }
    assert not imported & {f"anno_sam3.{m}" for m in ("agent", "agent_judge", "engines", "gemini", "jev")}
