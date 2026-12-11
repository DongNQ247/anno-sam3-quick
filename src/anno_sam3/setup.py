"""`init`: create the project files, then ask for the engines, the API key and the SAM3 checkpoint."""

import getpass
import json
import os
from collections.abc import Callable
from pathlib import Path

from anno_sam3 import config, env, files
from anno_sam3.judge import ENGINES

COMPILE_ENGINES = ("claude", "codex", "agy")
IGNORED = (".env", "work/")


def _choose(
    label: str, flag: str | None, current: str, options: tuple[str, ...], interactive: bool, ask, say
) -> str:
    if flag is not None:
        if flag not in options:
            raise ValueError(f"invalid {label} '{flag}': choose one of {', '.join(options)}")
        return flag
    while interactive:
        answer = ask(f"{label} ({'/'.join(options)}) [{current}]: ").strip()
        if not answer:
            return current
        if answer in options:
            return answer
        say(f"invalid choice '{answer}': choose one of {', '.join(options)}")
    return current


def _exists(root: Path, value: str) -> bool:
    return (root / Path(value).expanduser()).is_file()


def _checkpoint(root: Path, flag: str | None, saved: dict, interactive: bool, ask, say) -> str | None:
    """The SAM3_CHECKPOINT to write, or None to leave it alone. A path that is written exists."""
    if flag is not None and _exists(root, flag):
        return flag
    current = os.environ.get("SAM3_CHECKPOINT") or saved.get("SAM3_CHECKPOINT")
    if not current and (root / "models/sam3.pt").is_file():
        current = "models/sam3.pt"
    if not interactive:
        if flag is None:
            say("no SAM3 checkpoint chosen: set SAM3_CHECKPOINT in .env or run init again; doctor will remind you")
        return None
    if flag is not None:
        say(f"no such file: {flag}")
    while True:
        shown = f" [{current}]" if current else ""
        answer = ask(f"Path to the sam3.pt checkpoint{shown} (Enter to {'keep' if current else 'skip'}): ").strip()
        if not answer:
            if not current:
                say("no SAM3 checkpoint: set SAM3_CHECKPOINT in .env or run anno-sam3 init again")
            elif not _exists(root, current):
                say(f"kept {current}, but the file is missing: anno-sam3 doctor will report it")
            return None
        if _exists(root, answer):
            return answer
        say(f"no such file: {answer}")


def _gitignore(root: Path) -> None:
    path = root / ".gitignore"
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    present = {line.strip() for line in text.splitlines()}
    add = [line for line in IGNORED if line not in present]
    if add:
        files.write(path, text + ("\n" if text and not text.endswith("\n") else "") + "\n".join(add) + "\n")


def run_init(
    root: Path,
    compile_engine: str | None,
    judge_engine: str | None,
    checkpoint: str | None,
    interactive: bool,
    ask: Callable[[str], str] = input,
    secret: Callable[[str], str] = getpass.getpass,
    say: Callable[..., None] = print,
) -> None:
    root = Path(root)
    if checkpoint is not None and not interactive and not _exists(root, checkpoint):
        raise ValueError(f"--checkpoint {checkpoint}: no such file")
    created, kept = config.init(root)
    for name in created:
        say(f"created {name}")
    for name in kept:
        say(f"kept {name}")
    path = root / "config.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    template = json.loads(config.template("config.json"))
    saved = env.read(root)
    changed = False
    for section in ("compile", "judge"):  # a project made before these sections existed gets the template's
        if not isinstance(cfg.get(section), dict):
            cfg[section], changed = template[section], True
        for key, value in template[section].items():  # and a hand-written one gets the parts it lacks
            if key not in cfg[section]:
                cfg[section][key], changed = value, True
    if "jev" in cfg:
        del cfg["jev"]
        changed = True

    compile_now = _choose("Agent for compile", compile_engine, cfg["compile"].get("engine", "claude"),
                          COMPILE_ENGINES, interactive, ask, say)
    judge_now = _choose("Box judge", judge_engine, cfg["judge"].get("engine", "none"), ENGINES, interactive, ask, say)
    if cfg["compile"].get("engine") != compile_now or cfg["judge"].get("engine") != judge_now:
        cfg["compile"]["engine"], cfg["judge"]["engine"], changed = compile_now, judge_now, True
    if changed:
        files.write(path, json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")

    updates: dict[str, str] = {}
    if judge_now in ("jev", "gemini"):
        key_env = cfg["judge"].get(judge_now, template["judge"][judge_now])["key_env"]
        have = bool(os.environ.get(key_env) or saved.get(key_env))
        value = ""
        if interactive:  # hidden input: Enter keeps what exists
            value = secret(f"{key_env} (hidden, Enter to {'keep the current value' if have else 'skip'}): ").strip()
        if value:
            updates[key_env] = value
        elif not have:
            say(f"{key_env} is not set: put it in .env or run anno-sam3 init again")
    ckpt = _checkpoint(root, checkpoint, saved, interactive, ask, say)
    if ckpt is not None:
        updates["SAM3_CHECKPOINT"] = ckpt
    if updates:
        env.save(root, updates)
    _gitignore(root)
