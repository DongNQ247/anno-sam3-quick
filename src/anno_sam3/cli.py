"""Commands."""

import argparse
import os
import sys
from pathlib import Path

from anno_sam3 import calibrate, compile, config, detect, env, jev, run
from anno_sam3.config import Project, Prompts, load_prompts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="anno-sam3")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="tạo thư mục và file mẫu")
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
    except (OSError, ValueError, RuntimeError, jev.JevError) as e:
        print(f"Lỗi: {e}", file=sys.stderr)
        return 1


def _has_key(cfg: dict) -> bool:
    if os.environ.get(cfg["key_env"]):
        return True
    print(f"Thiếu biến môi trường {cfg['key_env']}", file=sys.stderr)
    return False


def _init(p: Project) -> int:
    created, kept = config.init(p.root)
    for name in created:
        print(f"tạo {name}")
    for name in kept:
        print(f"giữ {name}")
    return 0


def _compile(p: Project, force: bool) -> int:
    cfg = config.compile_config(p)
    print(f"Gọi {cfg['engine']}...", flush=True)
    prompts = compile.compile_prompts(p, compile.ask_agent(cfg), force=force)
    print(f"Đã ghi {p.prompts_yaml.name}")
    for c in prompts.classes.values():
        if not c.sam3:
            print(f"Lớp {c.name}: không có cụm cho SAM3, sẽ không được gán")
    return 0


def _models(p: Project, prompts: Prompts) -> tuple | None:
    """SAM3, which loads on first use, and Jev only when enabled; None when the Jev key is missing."""
    sam = detect.Sam3(p.config["sam3"], config.checkpoint_path(p))
    section = config.judge_config(p)
    if section["engine"] == "none":
        return sam, None
    cfg = section["jev"]
    if not _has_key(cfg):
        return None
    return sam, jev.Jev(cfg, prompts)


def _command(args: argparse.Namespace, p: Project) -> int:
    if args.command == "init":
        return _init(p)
    if args.command == "compile":
        return _compile(p, args.force)
    prompts = load_prompts(p)
    models = _models(p, prompts)
    if models is None:
        return 1
    if args.command == "calibrate":
        calibrate.calibrate(p, *models)
        return 0
    if args.command == "preview":
        return run.preview(p, *models, prompts, args.n)
    return run.run(p, *models, prompts)


if __name__ == "__main__":
    sys.exit(main())
