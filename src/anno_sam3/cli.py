"""Commands."""

import argparse
import sys
from pathlib import Path

from anno_sam3 import config
from anno_sam3.config import Project


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="anno-sam3")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="tạo thư mục và file mẫu")
    args = parser.parse_args(argv)
    try:
        return _command(args, Project(Path.cwd()))
    except KeyboardInterrupt:
        return 130


def _command(args: argparse.Namespace, p: Project) -> int:
    created, kept = config.init(p.root)
    for name in created:
        print(f"tạo {name}")
    for name in kept:
        print(f"giữ {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
