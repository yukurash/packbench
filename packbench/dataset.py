"""Deterministic generator of fictional customer-support emails with embedded ground truth.

No LLM is involved, so generating data never uses the API quota, and the same seed
always gives the same emails (see `digest`).

What makes an email hard on purpose:
- 2-4 decoy numbers that look like order numbers (a previous order, an invoice,
  a near-miss number in a quoted earlier thread). Only the context tells which is current.
- Mixed signals: words of another category ("返金" in an exchange request).
- Urgency has to be computed from two dates written in the body.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from . import templates as T

TAG_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
KANA = "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわ"

PROFILES = {
    "short": (200, 400),
    "normal": (250, 650),
    "long": (900, 2000),
}

RECEIVED_FROM = dt.date(2026, 11, 16)
RECEIVED_DAYS = 18


@dataclass
class Truth:
    order_no: str
    category: str
    urgency: str
    keywords: list[str]
    fingerprint: str
    decoys: list[str]
    deadline_days: int | None


@dataclass
class Email:
    index: int
    tag: str
    customer: str
    received_at: str
    body: str
    new_part: str
    quoted_part: str
    truth: Truth

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Email":
        truth = Truth(**d["truth"])
        rest = {k: v for k, v in d.items() if k != "truth"}
        return Email(**rest, truth=truth)


def urgency_for(deadline_days: int | None) -> str:
    """Rule given to the model too: <=3 days high, 4-7 medium, otherwise low."""
    if deadline_days is None or deadline_days >= 8:
        return "low"
    return "high" if deadline_days <= 3 else "medium"


def _jp_date(d: dt.date) -> str:
    return f"{d.month}月{d.day}日（{T.WEEKDAYS[d.weekday()]}）"


class _Unique:
    """Draws values that were never drawn before."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.used: set[str] = set()

    def draw(self, make) -> str:
        for _ in range(10_000):
            value = make(self.rng)
            if value not in self.used:
                self.used.add(value)
                return value
        raise RuntimeError("ran out of unique values")


def _near_miss(order_no: str, rng: random.Random) -> str:
    digits = list(order_no[4:])
    i = rng.randrange(len(digits))
    digits[i] = str((int(digits[i]) + rng.randint(1, 9)) % 10)
    return "ORD-" + "".join(digits)


def _make_email(i: int, rng: random.Random, uniq: _Unique, profile: str) -> Email:
    lo, hi = PROFILES[profile]
    target = rng.randint(lo, hi)

    tag = uniq.draw(lambda r: "".join(r.choice(TAG_ALPHABET) for _ in range(4)))
    order_no = uniq.draw(lambda r: f"ORD-{r.randint(100000, 999999)}")
    prev_order = uniq.draw(lambda r: f"ORD-{r.randint(100000, 999999)}")
    invoice = uniq.draw(lambda r: f"INV-{r.randint(100000, 999999)}")
    nickname = uniq.draw(lambda r: "".join(r.choice(KANA) for _ in range(3)))

    customer = rng.choice(T.SURNAMES) + " " + rng.choice(T.GIVEN_NAMES)
    product, parts, places = rng.choice(T.PRODUCTS)
    part, place = rng.choice(parts), rng.choice(places)
    symptom = rng.choice(T.SYMPTOMS)
    category = rng.choice(T.CATEGORIES)
    other_product = rng.choice([p for p, _, _ in T.PRODUCTS if p != product])

    received = RECEIVED_FROM + dt.timedelta(days=rng.randrange(RECEIVED_DAYS))
    received_at = f"{received.isoformat()} {rng.randint(7, 23):02d}:{rng.choice([0, 15, 30, 45]):02d}"
    purchased = received - dt.timedelta(days=rng.randint(3, 40))
    deadline_days = rng.randint(1, 10) if rng.random() < 0.8 else None

    request = rng.choice(T.REQUESTS[category]).format(
        product=product, order=order_no, part=part, symptom=symptom
    )
    if rng.random() < 0.5 and category in T.MISLEADING:
        request = T.MISLEADING[category] + request
    fingerprint = f"{place}で使っている{product}には「{nickname}」と書いたシールを貼って区別しています。"

    lines: list[str] = [rng.choice(T.GREETINGS)]
    context: list[str] = [
        request,
        fingerprint,
        f"{purchased.month}月に買った{other_product}（{prev_order}）のほうは問題なく使えています。",
        f"手元の請求書には {invoice} と書かれています。",
        f"{_jp_date(purchased)}に注文しました。",
    ]
    if deadline_days is not None:
        deadline = received + dt.timedelta(days=deadline_days)
        context.append(rng.choice([
            f"{_jp_date(deadline)}までに対応していただけると助かります。",
            f"{_jp_date(deadline)}に使う予定があるので、それまでに何とかしてほしいです。",
        ]))
    # The request stays first among the facts, the rest is shuffled.
    rest = context[1:]
    rng.shuffle(rest)
    lines += [context[0]] + rest

    fillers = T.FILLERS[:]
    rng.shuffle(fillers)
    signature = rng.choice(T.SIGNATURES).format(name=customer)
    disclaimer = rng.choice(T.DISCLAIMERS) if rng.random() < 0.4 else ""

    quoted = ""
    if rng.random() < 0.5:
        q_date = received - dt.timedelta(days=rng.randint(5, 30))
        quoted = (
            f"> {q_date.isoformat()} サポート窓口 wrote:\n"
            f"> ご注文 {_near_miss(order_no, rng)} の件につきまして、確認いたしました。\n"
            f"> 引き続きよろしくお願いいたします。"
        )

    header = f"件名: {rng.choice([product + 'について', '注文の件', 'お問い合わせ', '至急ご確認ください'])}\n" \
             f"受信日時: {received_at}\n差出人: {customer}\n"

    def small_talk() -> str:
        return (f"{rng.choice(T.TALK_WHEN)}には{rng.choice(T.TALK_WHO)}も{rng.choice(T.TALK_HOW)}"
                f"この{product}を使っていて、{rng.choice(T.TALK_FEEL)}。")

    extra: list[str] = []
    new_part = "\n".join(lines)
    while len(header) + len(new_part) + len(quoted) < target:
        extra.insert(rng.randrange(len(extra) + 1), fillers.pop() if fillers else small_talk())
        new_part = "\n".join(lines + extra)
    new_part = new_part + "\n" + signature + ("\n" + disclaimer if disclaimer else "")
    if rng.random() < 0.15:
        new_part = new_part.replace("\n", rng.choice(T.HTML_JUNK) + "\n", 1)

    body = header + "\n" + new_part + ("\n\n" + quoted if quoted else "")
    decoys = [prev_order, invoice] + ([quoted.split("ご注文 ")[1].split(" ")[0]] if quoted else [])
    truth = Truth(
        order_no=order_no,
        category=category,
        urgency=urgency_for(deadline_days),
        keywords=[product],
        fingerprint=fingerprint,
        decoys=decoys,
        deadline_days=deadline_days,
    )
    return Email(i, tag, customer, received_at, body, new_part, quoted, truth)


def generate(m: int, seed: int = 42, profile: str = "normal") -> list[Email]:
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; choose from {sorted(PROFILES)}")
    rng = random.Random(f"packbench:{seed}:{profile}")
    uniq = _Unique(rng)
    return [_make_email(i, rng, uniq, profile) for i in range(m)]


def to_jsonl(emails: list[Email]) -> str:
    return "".join(json.dumps(e.to_dict(), ensure_ascii=False, sort_keys=True) + "\n" for e in emails)


def digest(emails: list[Email]) -> str:
    return hashlib.sha256(to_jsonl(emails).encode("utf-8")).hexdigest()


def save(emails: list[Email], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(to_jsonl(emails), encoding="utf-8")


def load(path: Path) -> list[Email]:
    return [Email.from_dict(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line]


def rotate(emails: list[Email], rep: int, reps: int = 3) -> list[Email]:
    """Cyclic shift so each email visits the front, middle and back across repetitions."""
    if not emails or reps <= 1:
        return list(emails)
    k = (len(emails) * (rep % reps)) // reps
    return emails[k:] + emails[:k]
