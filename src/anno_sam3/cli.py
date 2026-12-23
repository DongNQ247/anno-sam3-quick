"""Commands."""

import argparse
import pickle
import sys
from pathlib import Path

from anno_sam3 import agent, compile, config, detect, doctor, engines, env, judge, run, setup
from anno_sam3.config import Project, Prompts, load_prompts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="anno-sam3")
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init", help="create project files; ask for engines, API key and checkpoint")
    init.add_argument("--compile", help=f"agent for compile: {', '.join(config.AGENT_ENGINES)}")
    init.add_argument("--judge", help=f"box judge: {', '.join(config.JUDGE_ENGINES)}")
    init.add_argument("--checkpoint", help="path to sam3.pt")
    init.add_argument("--no-input", action="store_true", help="never ask; use flags, existing values or defaults")
    commands.add_parser("doctor", help="check the project and the environment").add_argument(
        "--online", action="store_true", help="also call the judge and the agent once (a few tokens)"
    )
    commands.add_parser("compile", help="turn label.md into prompts.yaml").add_argument(
        "--force", action="store_true", help="overwrite prompts.yaml"
    )
    preview = commands.add_parser("preview", help="draw boxes of the first N images, no labels")
    preview.add_argument("n", type=_positive)
    label = commands.add_parser("run", help="label every image that has no label file")
    for command in (preview, label):
        command.add_argument(
            "--threshold", type=_threshold, default=run.THRESHOLD, help=f"lowest score kept (default {run.THRESHOLD})"
        )
    args = parser.parse_args(argv)
    p = Project(Path.cwd())
    try:
        p = Project(Path.cwd(), env.apply(p.root))
        return _command(args, p)
    except KeyboardInterrupt:
        return 130
    except EOFError as e:
        if args.command == "init":
            return 130
        message = str(e) or "unexpected end of file (damaged file, such as sam3.pt)"
        print(f"error: {env.mask(message, config.key_names(p))}", file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError, KeyError, judge.JudgeError, pickle.PickleError) as e:
        print(f"error: {env.mask(str(e), config.key_names(p))}", file=sys.stderr)
        return 1


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _threshold(text: str) -> float:
    value = float(text)
    if not detect.FLOOR <= value <= 1:
        raise argparse.ArgumentTypeError(f"must be between {detect.FLOOR} and 1")
    return value


def _init(p: Project, args: argparse.Namespace) -> int:
    interactive = sys.stdin.isatty() and not args.no_input
    setup.run_init(p.root, args.compile, args.judge, args.checkpoint, interactive)
    return 0


def _doctor(p: Project, online: bool) -> int:
    labels = {"ok": "[ok]", "warn": "[warn]", "fail": "[fail]"}
    results = doctor.check(p, online=online)
    for c in results:
        print(f"{labels[c.status]} {c.name}: {c.message}")
    return 1 if any(c.status == "fail" for c in results) else 0


def _compile(p: Project, force: bool) -> int:
    cfg = config.compile_config(p)
    print(f"asking {cfg['engine']}...", flush=True)
    prompts = compile.compile_prompts(p, lambda prompt: agent.ask(cfg, prompt, hide=config.hidden_keys(p)), force=force)
    print(f"wrote {p.prompts_yaml.name}")
    for c in prompts.classes.values():
        if not c.sam3:
            print(f"class {c.name}: no SAM3 phrases, it will not be labeled")
    return 0


def _models(p: Project, prompts: Prompts) -> tuple[detect.Sam3, judge.Judge | None]:
    """SAM3, which loads on first use, and the box filter when `judge.engine` is not none."""
    return detect.Sam3(config.sam3_config(p), config.checkpoint_path(p)), engines.make(p, prompts)


def _command(args: argparse.Namespace, p: Project) -> int:
    if args.command == "init":
        return _init(p, args)
    if args.command == "doctor":
        return _doctor(p, args.online)
    if args.command == "compile":
        return _compile(p, args.force)
    prompts = load_prompts(p)
    models = _models(p, prompts)
    if args.command == "preview":
        return run.preview(p, *models, prompts, args.n, args.threshold)
    return run.run(p, *models, prompts, args.threshold)


if __name__ == "__main__":
    sys.exit(main())
