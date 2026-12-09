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
            raise ValueError(f"{label} '{flag}' không hợp lệ: chọn một trong {', '.join(options)}")
        return flag
    while interactive:
        answer = ask(f"{label} ({'/'.join(options)}) [{current}]: ").strip()
        if not answer:
            return current
        if answer in options:
            return answer
        say(f"'{answer}' không hợp lệ: chọn một trong {', '.join(options)}")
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
            say("Chưa chọn checkpoint SAM3: đặt SAM3_CHECKPOINT trong .env hoặc chạy lại init; doctor sẽ nhắc")
        return None
    if flag is not None:
        say(f"Không có file {flag}")
    while True:
        shown = f" [{current}]" if current else ""
        answer = ask(f"Đường dẫn checkpoint sam3.pt{shown} (Enter để {'giữ' if current else 'bỏ qua'}): ").strip()
        if not answer:
            if not current:
                say("Chưa có checkpoint SAM3: đặt SAM3_CHECKPOINT trong .env hoặc chạy lại anno-sam3 init")
            elif not _exists(root, current):
                say(f"Giữ {current} nhưng chưa thấy file: anno-sam3 doctor sẽ báo")
            return None
        if _exists(root, answer):
            return answer
        say(f"Không có file {answer}")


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
        raise ValueError(f"--checkpoint {checkpoint}: không có file này")
    created, kept = config.init(root)
    for name in created:
        say(f"tạo {name}")
    for name in kept:
        say(f"giữ {name}")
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

    compile_now = _choose("Agent cho compile", compile_engine, cfg["compile"].get("engine", "claude"),
                          COMPILE_ENGINES, interactive, ask, say)
    judge_now = _choose("Bộ lọc box", judge_engine, cfg["judge"].get("engine", "none"), ENGINES, interactive, ask, say)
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
            value = secret(f"{key_env} (nhập ẩn, Enter để {'giữ giá trị cũ' if have else 'bỏ qua'}): ").strip()
        if value:
            updates[key_env] = value
        elif not have:
            say(f"Chưa có {key_env}: đặt trong .env hoặc chạy lại anno-sam3 init")
    ckpt = _checkpoint(root, checkpoint, saved, interactive, ask, say)
    if ckpt is not None:
        updates["SAM3_CHECKPOINT"] = ckpt
    if updates:
        env.save(root, updates)
    _gitignore(root)
