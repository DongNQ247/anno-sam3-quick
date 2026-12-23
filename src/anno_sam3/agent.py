"""Run an agent CLI in an isolated directory with optional attached image files."""

import errno
import os
import signal
import subprocess
import tempfile
from collections.abc import Iterable
from pathlib import Path

TRANSIENT_LAUNCH_ERRNOS = {errno.EAGAIN, errno.ENOMEM, errno.EMFILE}


class AgentError(RuntimeError):
    """The agent CLI is missing, failed or timed out."""


class AgentNotFound(AgentError):
    """The agent CLI executable was not found or could not be launched."""


def command(cfg: dict, section: str = "compile") -> list[str]:
    """The command line of `cfg["engine"]`, or a ValueError naming the missing section."""
    engine = cfg["engine"]
    commands = cfg["commands"]
    if not isinstance(engine, str) or engine not in commands:
        engine_key, commands_key = (
            ("judge.engine", "judge.agent.commands") if section == "judge" else ("compile.engine", "compile.commands")
        )
        raise ValueError(f"{engine_key} '{engine}' is not in {commands_key}: {', '.join(commands)}")
    return list(commands[engine])


def ask(
    cfg: dict,
    prompt: str,
    images: dict[str, bytes] | None = None,
    section: str = "compile",
    *,
    hide: Iterable[str],
) -> str:
    """Run the configured CLI in a directory holding only `images` (name -> bytes); return its stdout.

    `{image}` in the command becomes the name of the first image; `{prompt}` becomes `prompt`."""
    cmd, seconds = command(cfg, section), cfg["timeout"]
    engine = cfg["engine"]
    first = next(iter(images or {}), "")
    argv = [part.replace("{image}", first).replace("{prompt}", prompt) for part in cmd]
    hidden = set(hide)
    child_env = {k: v for k, v in os.environ.items() if k not in hidden}
    with tempfile.TemporaryDirectory() as empty:
        for name, data in (images or {}).items():
            Path(empty, name).write_bytes(data)
        try:
            proc = subprocess.Popen(
                argv,
                cwd=empty,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=child_env,
                encoding="utf-8",
                errors="replace",
                start_new_session=True,
            )
        except FileNotFoundError as e:
            raise AgentNotFound(f"command not found: {argv[0]}") from e
        except OSError as e:
            error = AgentError if e.errno in TRANSIENT_LAUNCH_ERRNOS else AgentNotFound
            raise error(f"cannot run {argv[0]}: {e}") from e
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
