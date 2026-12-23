"""The project's .env: machine-specific values and secrets (never committed, mode 0600)."""

import os
import tempfile
from collections.abc import Iterable
from pathlib import Path


def _split(line: str) -> tuple[str, str] | None:
    line = line.strip()
    if not line or line.startswith("#") or "=" not in line:
        return None
    key, value = line.split("=", 1)
    key = key.strip()
    if key.startswith(("export ", "export\t")):
        key = key[6:].strip()
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1]
    return key, value


def read(root: Path) -> dict[str, str]:
    path = Path(root) / ".env"
    if not path.is_file():
        return {}
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (UnicodeDecodeError, OSError) as e:
        reason = " ".join(str(e).split())
        raise ValueError(f"cannot read .env: {reason}") from None
    pairs = (_split(line) for line in text.splitlines())
    return dict(pair for pair in pairs if pair)


def apply(root: Path) -> set[str]:
    """Put the .env values into the process environment; a variable that is already set wins."""
    added: set[str] = set()
    for key, value in read(root).items():
        if key not in os.environ:
            os.environ[key] = value
            added.add(key)
    return added


HEAD = 300
TAIL = 500


def mask(text: str, names: Iterable[str] = ()) -> str:
    """Hide values of env vars in `names` and those ending in _KEY, _TOKEN or _SECRET (length >= 4), then shorten."""
    extra = set(names)
    values = {
        value
        for name, value in os.environ.items()
        if value and len(value) >= 4 and (name in extra or name.endswith(("_KEY", "_TOKEN", "_SECRET")))
    }
    for value in sorted(values, key=len, reverse=True):
        text = text.replace(value, "***")
    if len(text) > HEAD + TAIL:
        text = f"{text[:HEAD]}...{text[-TAIL:]}"
    return text


def save(root: Path, updates: dict[str, str]) -> None:
    """Update or add keys; every other line (comments included) stays as it was."""
    path = Path(root) / ".env"
    lines = path.read_text(encoding="utf-8-sig").splitlines() if path.is_file() else []
    pending = dict(updates)
    out: list[str] = []
    for line in lines:
        pair = _split(line)
        if pair and pair[0] in updates:
            if pair[0] in pending:
                out.append(f"{pair[0]}={pending.pop(pair[0])}")
            continue
        out.append(line)
    out += [f"{key}={value}" for key, value in pending.items()]
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".env.", suffix=".tmp", dir=path.parent)  # mkstemp creates it as 0600
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write("\n".join(out) + "\n")
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)
