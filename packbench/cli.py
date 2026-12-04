"""Command line entry point."""

from __future__ import annotations

import argparse
import sys

from . import __version__, config


def cmd_doctor(_: argparse.Namespace) -> int:
    p = config.paths()
    ok = True

    def line(label: str, good: bool, detail: str) -> None:
        nonlocal ok
        ok = ok and good
        print(f"[{'ok' if good else 'NG'}] {label}: {detail}")

    inside = config.is_inside_repo(p.data)
    line("data dir", p.data.is_dir() and not inside,
         f"{p.data}" + (" (inside the repo!)" if inside else "" if p.data.is_dir() else " (missing)"))
    line(config.TOKEN_ENV, config.token() is not None, "set" if config.token() else "not set")
    print(f"[--] base url: {config.BASE_URL}")
    print(f"[--] request cap: {config.max_requests()}")
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="packbench", description=__doc__)
    parser.add_argument("--version", action="version", version=f"packbench {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("doctor", help="check the data dir and the API token")
    p.set_defaults(func=cmd_doctor)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
