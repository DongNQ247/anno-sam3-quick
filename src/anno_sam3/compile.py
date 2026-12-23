"""One agent CLI call that turns label.md into prompts.yaml."""

import io
import re
from collections.abc import Callable
from dataclasses import asdict

import yaml

from anno_sam3 import config, files
from anno_sam3.config import Project, Prompts

_FENCE = re.compile(
    r"^[ \t]*(`{3,})[^\n`]*\r?\n(.*?)(?:^[ \t]*\1`*[ \t]*\r?$|\Z)",
    re.DOTALL | re.MULTILINE,
)


class BadReply(ValueError):
    """The agent answered with something that cannot be used."""


def _parse(text: str, classes: dict[int, str]) -> Prompts:
    last_error: Exception = ValueError("empty reply")
    last_text = text
    for candidate in [text, *(m.group(2) for m in _FENCE.finditer(text))]:
        last_text = candidate
        try:
            prompts = config.parse_prompts(yaml.safe_load(io.StringIO(candidate)), classes)
            missing = [c.name for c in prompts.classes.values() if not c.describe.strip()]
            if missing:
                raise ValueError(f"missing describe for class {', '.join(missing)}")
            return prompts
        except (yaml.YAMLError, ValueError) as e:
            last_error = e
    raise BadReply(f"unusable reply ({last_error}): {last_text.strip()}") from last_error


def compile_prompts(p: Project, ask: Callable[[str], str], force: bool = False) -> Prompts:
    if p.prompts_yaml.exists() and not force:
        raise FileExistsError(f"{p.prompts_yaml.name} already exists; use --force to make it again")
    classes = "\n".join(f"{i}: {name}" for i, name in p.classes.items())
    content = config.template("compile.md").replace("{classes}", classes)
    content = content.replace("{label}", p.label_md.read_text(encoding="utf-8"))
    retries = config.compile_config(p)["retries"]
    for attempt in range(retries + 1):  # only a bad answer is retried; a failing CLI stops at once
        try:
            prompts = _parse(ask(content), p.classes)
            break
        except BadReply:
            if attempt == retries:
                raise
    data = {
        "classes": {i: asdict(c) for i, c in prompts.classes.items()},
        "ignore_classes": prompts.ignore,
        "other": prompts.other,
    }
    files.write(p.prompts_yaml, yaml.safe_dump(data, allow_unicode=True, sort_keys=False, width=120))
    return prompts
