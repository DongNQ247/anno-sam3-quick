"""`init`: create the project files, then ask for the engines, the API key and the SAM3 checkpoint."""

import copy
import getpass
import json
import os
from collections.abc import Callable
from pathlib import Path

from anno_sam3 import config, env, files

IGNORED = (".env", "work/")


def _fill(cfg: dict, template: dict) -> bool:
    """Add keys missing from `cfg` recursively from `template`; return whether anything changed."""
    changed = False
    for key, value in template.items():
        if isinstance(value, dict):
            if not isinstance(cfg.get(key), dict):
                cfg[key], changed = copy.deepcopy(value), True
            elif _fill(cfg[key], value):
                changed = True
        elif key not in cfg:
            cfg[key], changed = copy.deepcopy(value), True
    return changed


def _choose(
    label: str,
    flag: str | None,
    current: str,
    options: tuple[str, ...],
    interactive: bool,
    ask,
    say,
    current_ok: bool = True,
) -> str:
    if flag is not None:
        if flag not in options:
            raise ValueError(f"invalid {label} '{flag}': choose one of {', '.join(options)}")
        return flag
    if not interactive:
        if not current_ok:
            raise ValueError(f"invalid {label} '{current}' in config.json: choose one of {', '.join(options)}")
        return current
    if not current_ok:
        say(f"invalid {label} '{current}' in config.json: choose one of {', '.join(options)}")
    while True:
        shown = f" [{current}]" if current_ok else ""
        answer = ask(f"{label} ({'/'.join(options)}){shown}: ").strip()
        if not answer:
            if current_ok:
                return current
            say(f"please choose one of {', '.join(options)}")
            continue
        if answer in options:
            return answer
        say(f"invalid choice '{answer}': choose one of {', '.join(options)}")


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
    path = root / "config.json"
    saved = env.read(root)
    existing = config.Project(root).config if path.is_file() else None
    if existing is not None:
        legacy_jev = existing.get("jev")
        judge_cfg = existing.get("judge")
        judge_jev = judge_cfg.get("jev") if isinstance(judge_cfg, dict) else None
        legacy_key_env = legacy_jev.get("key_env") if isinstance(legacy_jev, dict) else None
        new_key_env = judge_jev.get("key_env") if isinstance(judge_jev, dict) else None
        if (
            isinstance(legacy_key_env, str)
            and legacy_key_env
            and isinstance(new_key_env, str)
            and new_key_env
            and legacy_key_env != new_key_env
            and legacy_key_env in saved
        ):
            raise ValueError(
                f"config.json has both jev.key_env ({legacy_key_env}) and judge.jev.key_env ({new_key_env}), "
                f"and .env still sets {legacy_key_env}; remove {legacy_key_env} from .env, then run init again "
                "(without the old jev section, the agent CLI would receive that key)"
            )
    created, kept = config.init(root)
    for name in created:
        say(f"created {name}")
    for name in kept:
        say(f"kept {name}")
    cfg = existing if existing is not None else config.Project(root).config
    template = json.loads(config.template("config.json"))
    changed = False
    legacy_jev = cfg.get("jev")
    if isinstance(legacy_jev, dict):
        legacy_key_env = legacy_jev.get("key_env")
        if isinstance(legacy_key_env, str) and legacy_key_env:
            if not isinstance(cfg.get("judge"), dict):
                cfg["judge"] = {}
            if not isinstance(cfg["judge"].get("jev"), dict):
                cfg["judge"]["jev"] = {}
            if not (isinstance(cfg["judge"]["jev"].get("key_env"), str) and cfg["judge"]["jev"]["key_env"]):
                cfg["judge"]["jev"]["key_env"] = legacy_key_env
                changed = True
    if _fill(cfg, {s: template[s] for s in ("sam3", "compile", "judge")}):
        changed = True
    if "jev" in cfg:
        del cfg["jev"]
        changed = True

    compile_saved = cfg["compile"].get("engine", "claude")
    compile_engines = tuple(dict.fromkeys([*config.AGENT_ENGINES, *cfg["compile"]["commands"]]))
    compile_ok = isinstance(compile_saved, str) and compile_saved in compile_engines
    compile_now = _choose(
        "Agent for compile", compile_engine, compile_saved, compile_engines, interactive, ask, say, compile_ok
    )
    judge_saved = cfg["judge"].get("engine", "none")
    judge_now = _choose(
        "Box judge",
        judge_engine,
        judge_saved,
        config.JUDGE_ENGINES,
        interactive,
        ask,
        say,
        isinstance(judge_saved, str) and judge_saved in config.JUDGE_ENGINES,
    )
    if cfg["compile"].get("engine") != compile_now or cfg["judge"].get("engine") != judge_now:
        cfg["compile"]["engine"], cfg["judge"]["engine"], changed = compile_now, judge_now, True
    if changed:
        files.write(path, json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")

    updates: dict[str, str] = {}
    if judge_now in config.HTTP_JUDGES:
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
    elif (root / ".env").is_file():
        (root / ".env").chmod(0o600)
    _gitignore(root)
