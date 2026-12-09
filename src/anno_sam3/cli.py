"""Commands."""

import argparse
import sys
from pathlib import Path

from anno_sam3 import calibrate, compile, config, detect, doctor, env, judge, run, setup
from anno_sam3.config import Project, Prompts, load_prompts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="anno-sam3")
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init", help="tạo thư mục và file mẫu, hỏi engine, khoá API và checkpoint")
    init.add_argument("--compile", help="agent cho compile: claude, codex, agy")
    init.add_argument("--judge", help="bộ lọc box: none, jev, gemini, claude, codex, agy")
    init.add_argument("--checkpoint", help="đường dẫn sam3.pt")
    init.add_argument("--no-input", action="store_true", help="không hỏi; dùng cờ, giá trị cũ hoặc mặc định")
    commands.add_parser("doctor", help="kiểm tra cấu hình và môi trường").add_argument(
        "--online", action="store_true", help="gọi thử bộ lọc và agent (tốn ít token)"
    )
    commands.add_parser("compile", help="đổi label.md thành prompts.yaml").add_argument(
        "--force", action="store_true", help="ghi đè prompts.yaml"
    )
    commands.add_parser("calibrate", help="chọn cấu hình từng lớp trên ảnh mẫu")
    commands.add_parser("preview", help="vẽ box của N ảnh đầu, không ghi nhãn").add_argument("n", type=int)
    commands.add_parser("run", help="gán nhãn mọi ảnh chưa có file nhãn")
    args = parser.parse_args(argv)
    env.apply(Path.cwd())
    try:
        return _command(args, Project(Path.cwd()))
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError, KeyError, judge.JudgeError) as e:
        print(f"Lỗi: {e}", file=sys.stderr)
        return 1


def _init(p: Project, args: argparse.Namespace) -> int:
    interactive = sys.stdin.isatty() and not args.no_input
    setup.run_init(p.root, args.compile, args.judge, args.checkpoint, interactive)
    return 0


def _doctor(p: Project, online: bool) -> int:
    labels = {"ok": "[ok]", "warn": "[cảnh báo]", "fail": "[lỗi]"}
    results = doctor.check(p, online=online)
    for c in results:
        print(f"{labels[c.status]} {c.name}: {c.message}")
    return 1 if any(c.status == "fail" for c in results) else 0


def _compile(p: Project, force: bool) -> int:
    cfg = config.compile_config(p)
    print(f"Gọi {cfg['engine']}...", flush=True)
    prompts = compile.compile_prompts(p, compile.ask_agent(cfg), force=force)
    print(f"Đã ghi {p.prompts_yaml.name}")
    for c in prompts.classes.values():
        if not c.sam3:
            print(f"Lớp {c.name}: không có cụm cho SAM3, sẽ không được gán")
    return 0


def _models(p: Project, prompts: Prompts) -> tuple:
    """SAM3, which loads on first use, and the box filter when `judge.engine` is not none."""
    return detect.Sam3(p.config["sam3"], config.checkpoint_path(p)), judge.make(p, prompts)


def _command(args: argparse.Namespace, p: Project) -> int:
    if args.command == "init":
        return _init(p, args)
    if args.command == "doctor":
        return _doctor(p, args.online)
    if args.command == "compile":
        return _compile(p, args.force)
    prompts = load_prompts(p)
    models = _models(p, prompts)
    if args.command == "calibrate":
        calibrate.calibrate(p, *models)
        return 0
    if args.command == "preview":
        return run.preview(p, *models, prompts, args.n)
    return run.run(p, *models, prompts)


if __name__ == "__main__":
    sys.exit(main())
