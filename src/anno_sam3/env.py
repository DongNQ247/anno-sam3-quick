"""The project's .env: machine-specific values and secrets (never committed, mode 0600)."""

import os
import tempfile
from pathlib import Path


def _split(line: str) -> tuple[str, str] | None:
    line = line.strip()
    if not line or line.startswith("#") or "=" not in line:
        return None
    key, value = line.split("=", 1)
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1]
    return key.strip(), value


def read(root: Path) -> dict[str, str]:
    path = Path(root) / ".env"
    if not path.is_file():
        return {}
    pairs = (_split(line) for line in path.read_text(encoding="utf-8").splitlines())
    return dict(pair for pair in pairs if pair)


def apply(root: Path) -> None:
    """Put the .env values into the process environment; a variable that is already set wins."""
    for key, value in read(root).items():
        os.environ.setdefault(key, value)


def save(root: Path, updates: dict[str, str]) -> None:
    """Update or add keys; every other line (comments included) stays as it was."""
    path = Path(root) / ".env"
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    pending = dict(updates)
    for n, line in enumerate(lines):
        pair = _split(line)
        if pair and pair[0] in pending:
            lines[n] = f"{pair[0]}={pending.pop(pair[0])}"
    lines += [f"{key}={value}" for key, value in pending.items()]
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".env.", suffix=".tmp", dir=path.parent)  # mkstemp creates it as 0600
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)
