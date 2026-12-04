"""Settings and where data lives. Raw runs and drafts always stay outside the repository."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

BASE_URL = os.environ.get("PACKBENCH_BASE_URL", "https://api.ai.sakura.ad.jp/v1")
TOKEN_ENV = "SAKURA_AI_TOKEN"
DEFAULT_MAX_REQUESTS = 1500  # half of the 3,000/month free quota stays untouched


@dataclass(frozen=True)
class Paths:
    data: Path

    @property
    def runs(self) -> Path:
        return self.data / "runs"

    @property
    def work(self) -> Path:
        return self.data / "work"

    @property
    def article(self) -> Path:
        return self.data / "article"

    @property
    def ledger(self) -> Path:
        return self.data / "ledger.jsonl"


def data_dir() -> Path:
    """PACKBENCH_DATA_DIR, or ../packbench-private next to the repository."""
    env = os.environ.get("PACKBENCH_DATA_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return (REPO_ROOT.parent / "packbench-private").resolve()


def paths() -> Paths:
    return Paths(data_dir())


def is_inside_repo(path: Path) -> bool:
    try:
        path.resolve().relative_to(REPO_ROOT)
        return True
    except ValueError:
        return False


def token() -> str | None:
    """The API token from the environment. Never print or log it."""
    value = os.environ.get(TOKEN_ENV, "").strip()
    return value or None


def max_requests() -> int:
    raw = os.environ.get("PACKBENCH_MAX_REQUESTS")
    return int(raw) if raw else DEFAULT_MAX_REQUESTS
