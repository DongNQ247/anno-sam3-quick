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
    """The SAM3_CHECKPOINT to write, or None to leave it alone."""
    if flag is not None:
        if not _exists(root, flag):
            say(f"Chưa thấy file {flag}: anno-sam3 doctor sẽ báo nếu vẫn thiếu")
        return flag
    if os.environ.get("SAM3_CHECKPOINT") or "SAM3_CHECKPOINT" in saved or (root / "models/sam3.pt").is_file():
        return None
    while interactive:
        answer = ask("Đường dẫn checkpoint sam3.pt (Enter để bỏ qua): ").strip()
        if not answer:
            break
        if _exists(root, answer):
            return answer
        say(f"Không có file {answer}")
    say("Chưa có checkpoint SAM3: đặt SAM3_CHECKPOINT trong .env hoặc chạy lại anno-sam3 init; doctor sẽ nhắc")
    return None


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
        if section not in cfg:
            cfg[section], changed = template[section], True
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
        if not os.environ.get(key_env) and not saved.get(key_env):
            value = secret(f"{key_env} (nhập ẩn, Enter để bỏ qua): ").strip() if interactive else ""
            if value:
                updates[key_env] = value
            else:
                say(f"Chưa có {key_env}: đặt trong .env hoặc chạy lại anno-sam3 init")
    ckpt = _checkpoint(root, checkpoint, saved, interactive, ask, say)
    if ckpt is not None:
        updates["SAM3_CHECKPOINT"] = ckpt
    if updates:
        env.save(root, updates)
    _gitignore(root)
