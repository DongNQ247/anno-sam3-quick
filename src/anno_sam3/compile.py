"""One agent CLI call that turns label.md into prompts.yaml."""

import os
import signal
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import yaml

from anno_sam3 import config, files
from anno_sam3.config import Project, Prompts


class BadReply(ValueError):
    """The agent answered with something that cannot be used."""


class AgentError(RuntimeError):
    """The agent CLI is missing, failed or timed out."""


class AgentNotFound(AgentError):
    """The agent CLI executable was not found in PATH."""


def ask_agent(cfg: dict, images: dict[str, bytes] | None = None) -> Callable[[str], str]:
    """`prompt -> reply` through the configured CLI, run in a directory that holds only `images` (name -> bytes);
    only its stdout is the reply. `{image}` in the command becomes the name of the first image."""
    engine = cfg["engine"]
    if engine not in cfg["commands"]:
        raise ValueError(f"compile.engine '{engine}' is not in compile.commands: {', '.join(cfg['commands'])}")
    command, seconds = cfg["commands"][engine], cfg["timeout"]

    def ask(prompt: str) -> str:
        first = next(iter(images or {}), "")
        argv = [part.replace("{image}", first).replace("{prompt}", prompt) for part in command]
        with tempfile.TemporaryDirectory() as empty:
            for name, data in (images or {}).items():
                Path(empty, name).write_bytes(data)
            try:
                proc = subprocess.Popen(
                    argv, cwd=empty, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    encoding="utf-8", errors="replace", start_new_session=True,
                )
            except FileNotFoundError as e:
                raise AgentNotFound(f"command not found: {argv[0]}") from e
            try:
                out, err = proc.communicate(timeout=seconds)
            except subprocess.TimeoutExpired as e:
                raise AgentError(f"{engine} took longer than {seconds} s") from e
            finally:
                if proc.poll() is None:  # timeout or Ctrl+C: the agent has its own session, stop all of it
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
        if proc.returncode:
            raise AgentError(f"{engine} exited with code {proc.returncode}: {(err or out).strip()[-500:]}")
        return out

    return ask


def _parse(text: str, classes: dict[int, str]) -> Prompts:
    if "```" in text:
        text = text.split("```")[1].removeprefix("yaml").removeprefix("yml")
    try:
        return config.parse_prompts(yaml.safe_load(text), classes)
    except (yaml.YAMLError, ValueError) as e:
        raise BadReply(f"unusable reply ({e}): {text.strip()[:200]}") from e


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
