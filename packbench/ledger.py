"""Append-only request ledger with a hard cap.

Every attempt is written down *before* it is sent ("sent"), and its outcome after
("done"). The cap counts "sent" lines in the current month (JST), so a crash between
the two never lets the budget leak. Retries count too: the free plan may count them.
"""

from __future__ import annotations

import datetime as dt
import json
import uuid
from collections import Counter
from pathlib import Path

JST = dt.timezone(dt.timedelta(hours=9))


class BudgetExceeded(RuntimeError):
    pass


def _now() -> dt.datetime:
    return dt.datetime.now(JST)


class Ledger:
    def __init__(self, path: Path, cap: int, now=_now):
        self.path = path
        self.cap = cap
        self._now = now

    def _lines(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(x) for x in self.path.read_text(encoding="utf-8").splitlines() if x.strip()]

    def _append(self, row: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def month(self) -> str:
        return self._now().strftime("%Y-%m")

    def used(self, month: str | None = None) -> int:
        month = month or self.month()
        return sum(1 for r in self._lines() if r.get("kind") == "sent" and r.get("month") == month)

    def remaining(self) -> int:
        return max(self.cap - self.used(), 0)

    def reserve(self, model: str, phase: str = "", note: str = "") -> str:
        if self.used() >= self.cap:
            raise BudgetExceeded(f"request cap reached: {self.used()}/{self.cap} this month")
        rid = uuid.uuid4().hex[:12]
        now = self._now()
        self._append({"kind": "sent", "id": rid, "ts": now.isoformat(timespec="seconds"),
                      "month": now.strftime("%Y-%m"), "model": model, "phase": phase, "note": note})
        return rid

    def done(self, rid: str, **outcome) -> None:
        self._append({"kind": "done", "id": rid, **outcome})

    def summary(self) -> dict:
        rows = self._lines()
        sent = [r for r in rows if r.get("kind") == "sent"]
        done = {r["id"]: r for r in rows if r.get("kind") == "done"}
        by_month = Counter(r["month"] for r in sent)
        this_month = [r for r in sent if r["month"] == self.month()]
        return {
            "month": self.month(),
            "used": len(this_month),
            "cap": self.cap,
            "by_month": dict(by_month),
            "by_phase": dict(Counter(r.get("phase") or "-" for r in this_month)),
            "by_model": dict(Counter(r["model"] for r in this_month)),
            "by_outcome": dict(Counter(done.get(r["id"], {}).get("error_kind", "unknown") for r in this_month)),
        }
