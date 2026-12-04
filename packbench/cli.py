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


def dataset_path(m: int, seed: int, profile: str):
    return config.paths().work / f"emails-{profile}-seed{seed}-m{m}.jsonl"


def cmd_gen(args: argparse.Namespace) -> int:
    from . import dataset

    emails = dataset.generate(args.m, seed=args.seed, profile=args.profile)
    out = dataset_path(args.m, args.seed, args.profile)
    dataset.save(emails, out)
    chars = sum(len(e.body) for e in emails)
    print(f"{len(emails)} emails, {chars} chars (avg {chars // max(len(emails), 1)}) -> {out}")
    print(f"sha256 {dataset.digest(emails)}")
    return 0


def cmd_judge(args: argparse.Namespace) -> int:
    from . import judge

    if not args.selftest:
        print("judging saved runs arrives with the runner; use --selftest for now")
        return 2
    ok = True
    for name, passed, detail in judge.selftest():
        ok = ok and passed
        print(f"[{'ok' if passed else 'NG'}] {name} ({detail})")
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="packbench", description=__doc__)
    parser.add_argument("--version", action="version", version=f"packbench {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("doctor", help="check the data dir and the API token")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("gen", help="generate fictional emails (no API calls)")
    p.add_argument("--m", type=int, default=200, help="number of emails")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--profile", default="normal", choices=["short", "normal", "long"])
    p.set_defaults(func=cmd_gen)

    p = sub.add_parser("judge", help="judge responses against the ground truth")
    p.add_argument("--selftest", action="store_true", help="feed known-broken answers to the judge")
    p.set_defaults(func=cmd_judge)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
