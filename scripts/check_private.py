"""Fail if raw runs, drafts, the article or secrets are tracked by git.

Run from the repository root: python scripts/check_private.py
Only aggregated results (csv/json/png under results/) may be published.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

BLOCKED_DIRS = {"runs", "article", "work", "raw", "data"}
BLOCKED_NAMES = {".env"}
RESULT_SUFFIXES = {".csv", ".json", ".png", ".md"}
# Keys that only appear in raw API responses or prompts, never in aggregated results.
RAW_KEYS = {"choices", "messages", "content", "body"}
MAX_BYTES = 200_000


def _has_raw_keys(obj: object) -> bool:
    if isinstance(obj, dict):
        return any(k in RAW_KEYS or _has_raw_keys(v) for k, v in obj.items())
    if isinstance(obj, list):
        return any(_has_raw_keys(v) for v in obj)
    return False


def problems_for(names: list[str], root: Path = Path(".")) -> list[str]:
    problems = []
    for name in names:
        path = Path(name)
        parts = path.parts
        full = root / path
        if any(part in BLOCKED_DIRS or part.endswith("-private") for part in parts[:-1]):
            problems.append(f"{name}: lives in a private data directory")
        elif path.name in BLOCKED_NAMES or path.name.startswith(".env."):
            problems.append(f"{name}: secrets file")
        elif parts and parts[0] == "results" and path.suffix.lower() not in RESULT_SUFFIXES:
            problems.append(f"{name}: results/ only takes csv/json/png/md")
        elif full.is_file() and full.stat().st_size > MAX_BYTES:
            problems.append(f"{name}: larger than {MAX_BYTES} bytes")
        elif parts and parts[0] == "results" and path.suffix.lower() == ".json" and full.is_file():
            try:
                if _has_raw_keys(json.loads(full.read_text(encoding="utf-8"))):
                    problems.append(f"{name}: looks like a raw API response")
            except json.JSONDecodeError:
                problems.append(f"{name}: invalid json")
    return problems


def main() -> int:
    out = subprocess.run(["git", "ls-files", "-z"], capture_output=True, check=True).stdout
    names = [n for n in out.decode("utf-8").split("\0") if n]
    problems = problems_for(names)
    for p in problems:
        print(p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
