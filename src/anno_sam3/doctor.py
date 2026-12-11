"""`doctor`: what is missing or wrong in this project, without printing a key and offline unless asked."""

import os
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from PIL import Image

from anno_sam3 import compile, config, files, judge, run
from anno_sam3.config import Project

Status = Literal["ok", "warn", "fail"]
MIN_GIB = 4


@dataclass
class Check:
    name: str
    status: Status
    message: str


@dataclass
class Probes:
    """The things that touch the machine or the network, so tests can replace them."""

    cuda: Callable[[], tuple[bool, int]]  # (CUDA available, GiB of the first card)
    which: Callable[[str], str | None]
    ping_judge: Callable[[], None]
    ping_agent: Callable[[str], None]


def _mask(text: str) -> str:
    for name, value in os.environ.items():
        if value and len(value) >= 4 and name.endswith(("_KEY", "_TOKEN", "_SECRET")):
            text = text.replace(value, "***")
    return text


def default_probes(p: Project) -> Probes:
    def cuda() -> tuple[bool, int]:
        try:
            import torch
        except ImportError:
            return False, 0
        if not torch.cuda.is_available():
            return False, 0
        return True, round(torch.cuda.get_device_properties(0).total_memory / 2**30)

    def ping_judge() -> None:
        made = judge.make(p, config.load_prompts(p))
        if made is None:
            return
        with tempfile.TemporaryDirectory() as tmp:  # a scratch project, so nothing lands in work/cache
            image = Path(tmp, "images", "ping.png")
            image.parent.mkdir()
            Image.new("RGB", (64, 64), "white").save(image)
            made.ask(Project(Path(tmp)), image, [(8.0, 8.0, 56.0, 56.0)])

    def ping_agent(engine: str) -> None:
        cfg = {**config.compile_config(p), "engine": engine}
        if not compile.ask_agent(cfg)("Reply with exactly one word: OK").strip():
            raise RuntimeError(f"{engine} gave no reply")

    return Probes(cuda, shutil.which, ping_judge, ping_agent)


def _engines(p: Project) -> tuple[str, str]:
    return config.compile_config(p)["engine"], config.judge_config(p)["engine"]


def _command(cfg: dict, engine: str) -> str:
    return cfg.get("commands", {}).get(engine, [engine])[0]


def _gpu(p, probes):
    available, gib = probes.cuda()
    if not available:
        return "fail", "no CUDA: SAM3 needs an NVIDIA GPU"
    if gib < MIN_GIB:
        return "warn", f"GPU {gib} GiB, under {MIN_GIB} GiB: SAM3 may run out of memory"
    return "ok", f"CUDA, {gib} GiB"


def _checkpoint(p, probes):
    path = config.checkpoint_path(p)
    if path.is_file():
        return "ok", str(path)
    return "fail", f"no file {path}: run anno-sam3 init or set SAM3_CHECKPOINT"


def _config(p, probes):
    if "jev" in p.config:
        return "fail", (
            "config.json has the old jev section: replace it with judge as in the template, or run anno-sam3 init again"
        )
    compile_engine, judge_engine = _engines(p)  # judge_config explains a project that has no judge section
    if compile_engine not in judge.AGENTS:
        return "fail", f"invalid compile.engine '{compile_engine}', choose one of {', '.join(judge.AGENTS)}"
    if judge_engine not in judge.ENGINES:
        return "fail", f"invalid judge.engine '{judge_engine}', choose one of {', '.join(judge.ENGINES)}"
    return "ok", f"compile.engine {compile_engine}, judge.engine {judge_engine}"


def _compile_cli(p, probes):
    cfg = config.compile_config(p)
    command = _command(cfg, cfg["engine"])
    if probes.which(command) is None:
        return "fail", f"command {command} not found in PATH (compile.engine {cfg['engine']})"
    return "ok", f"{command}"


def _judge_key(p, probes):
    engine = config.judge_config(p)["engine"]
    if engine not in ("jev", "gemini"):
        return "ok", "the chosen judge needs no key"
    name = config.judge_config(p)[engine]["key_env"]
    if os.environ.get(name):
        return "ok", f"{name} is set"
    return "fail", f"{name} is not set: run anno-sam3 init or put it in .env"


def _judge_cli(p, probes):
    section = config.judge_config(p)
    engine = section["engine"]
    if engine not in judge.AGENTS:
        return "ok", "the chosen judge uses no agent CLI"
    command = _command(section["agent"], engine)
    if probes.which(command) is None:
        return "fail", f"command {command} not found in PATH (judge.engine {engine})"
    return "ok", command


def _label(p, probes):
    if not p.label_md.is_file() or not p.label_md.read_text(encoding="utf-8").strip():
        return "fail", "label.md is empty or missing: write the labeling rules there"
    return "ok", "has content"


def _data(p, probes):
    return "ok", f"{len(p.classes)} class{'' if len(p.classes) == 1 else 'es'}"


def _images(p, probes):
    count = len(files.images(p.images)) if p.images.is_dir() else 0
    return ("ok", f"{count} images") if count else ("warn", "no images in datasets/images yet")


def _samples(p, probes):
    found = files.images(p.samples_images) if p.samples_images.is_dir() else []
    labeled = [f for f in found if files.label(p.samples_labels, f.name).exists()]
    if not labeled:
        return "warn", "no labeled sample images in samples/ yet: calibrate will fail"
    return "ok", f"{len(labeled)} labeled sample images"


def _prompts(p, probes):
    if not p.prompts_yaml.exists():
        return "warn", "no prompts.yaml yet: run anno-sam3 compile"
    try:
        config.load_prompts(p)
    except ValueError as e:
        return "fail", str(e)
    return "ok", "valid"


def _calibration(p, probes):
    if not p.calibration_yaml.exists():
        return "warn", "no calibration.yaml yet: run anno-sam3 calibrate"
    try:
        prompts = config.load_prompts(p)
        run.plan(p, prompts)
    except ValueError as e:  # run and preview refuse the same file
        return "fail", str(e)
    except (yaml.YAMLError, AttributeError, TypeError):
        return "fail", "cannot read calibration.yaml: run anno-sam3 calibrate again"
    return "ok", "matches prompts.yaml"


def _ping_judge(p, probes):
    probes.ping_judge()
    return "ok", "the judge replied"


def _ping_agent(engine):
    def ping(p, probes):
        probes.ping_agent(engine)
        return "ok", f"{engine} replied"

    return ping


CHECKS = [
    ("gpu", _gpu), ("checkpoint", _checkpoint), ("config", _config), ("compile-cli", _compile_cli),
    ("judge-key", _judge_key), ("judge-cli", _judge_cli), ("label.md", _label), ("data.yaml", _data),
    ("images", _images), ("samples", _samples), ("prompts", _prompts), ("calibration", _calibration),
]  # fmt: skip


def check(p: Project, online: bool = False, probes: Probes | None = None) -> list[Check]:
    """Every check, in order; one that raises becomes a failed Check instead of stopping the rest."""
    probes = probes or default_probes(p)
    todo = list(CHECKS)
    if online:
        try:
            compile_engine, judge_engine = _engines(p)
        except Exception as e:  # noqa: BLE001 - the `config` check reports the same problem
            todo += [("ping-judge", _failing(e)), ("ping-agent", _failing(e))]
        else:
            if judge_engine != "none":
                todo.append(("ping-judge", _ping_judge))
            todo.append(("ping-agent", _ping_agent(compile_engine)))
    out = []
    for name, fn in todo:
        try:
            status, message = fn(p, probes)
        except Exception as e:  # noqa: BLE001 - a broken check must not hide the others
            status, message = "fail", f"could not check: {e}"
        out.append(Check(name, status, _mask(message)))
    return out


def _failing(error: Exception):
    def fail(p, probes):
        raise RuntimeError(f"cannot read the configuration: {error}")

    return fail
