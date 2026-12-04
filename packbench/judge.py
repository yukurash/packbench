"""Judge one packed response against the ground truth. No LLM and no human grading.

Per email (in input order):
- present / missing. Missing ones are split into "cut" (nothing after them came
  back and the output was cut off), "stopped" (nothing after them came back although
  the output ended normally: the model gave up early) and "skipped" (later emails did
  come back).
- order_no: ok / decoy (a decoy number of the same email) / swapped (the order
  number of another email in the same request) / wrong / empty.
- category, urgency: correct or not.
- quote: own (in the email's own new part) / own_quoted (from its quoted thread) /
  other (only found in another email of the request = mix-up) / none (fabricated).
- summary: length and whether it names the product.
- shift: the answer for email k carries the order number of email k-1 or k+1.
  Three or more in a row with the same offset count as a "shift run".

Per request: valid_json, salvaged, truncated, timeout, empty, extra items, duplicates.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field

from .dataset import Email
from .parse import ParseResult

_DROP = re.compile(r"[\s「」『』（）()、。,.!！?？・:：\"'“”‘’<>＜＞-]")


def norm(text: str) -> str:
    return _DROP.sub("", unicodedata.normalize("NFKC", text or ""))


def _trigrams(s: str) -> set[str]:
    return {s[i:i + 3] for i in range(len(s) - 2)}


def contains(haystack: str, needle: str, threshold: float = 0.9) -> bool:
    n, h = norm(needle), norm(haystack)
    if not n:
        return False
    if n in h:
        return True
    grams = _trigrams(n)
    if len(grams) < 5:
        return False
    return len(grams & _trigrams(h)) / len(grams) >= threshold


@dataclass
class ItemJudgement:
    position: int
    tag: str
    present: bool = False
    order: str = "missing"
    category_ok: bool = False
    urgency_ok: bool | None = None
    quote: str | None = None
    summary_len: int | None = None
    summary_keyword: bool | None = None
    neighbor: int | None = None  # +1 / -1 when the order number belongs to a neighbor
    missing_kind: str | None = None  # cut / stopped / skipped

    @property
    def all_ok(self) -> bool:
        ok = self.present and self.order == "ok" and self.category_ok
        if self.urgency_ok is not None:
            ok = ok and self.urgency_ok and self.quote == "own"
        return ok


@dataclass
class RequestJudgement:
    n: int
    valid_json: bool
    salvaged: bool
    truncated: bool
    timeout: bool
    empty: bool
    extra_items: int
    duplicates: int
    shift_runs: int
    items: list[ItemJudgement] = field(default_factory=list)

    def summary(self) -> dict:
        n = max(self.n, 1)
        items = self.items

        def rate(pred) -> float:
            return round(sum(1 for i in items if pred(i)) / n, 4)

        out = {
            "n": self.n,
            "valid_json": self.valid_json,
            "salvaged": self.salvaged,
            "truncated": self.truncated,
            "timeout": self.timeout,
            "empty": self.empty,
            "extra_items": self.extra_items,
            "duplicates": self.duplicates,
            "shift_runs": self.shift_runs,
            "present": rate(lambda i: i.present),
            "missing_cut": rate(lambda i: i.missing_kind == "cut"),
            "missing_stopped": rate(lambda i: i.missing_kind == "stopped"),
            "missing_skipped": rate(lambda i: i.missing_kind == "skipped"),
            "order_ok": rate(lambda i: i.order == "ok"),
            "order_decoy": rate(lambda i: i.order == "decoy"),
            "order_swapped": rate(lambda i: i.order == "swapped"),
            "category_ok": rate(lambda i: i.category_ok),
            "all_ok": rate(lambda i: i.all_ok),
        }
        if any(i.urgency_ok is not None for i in items):
            out |= {
                "urgency_ok": rate(lambda i: bool(i.urgency_ok)),
                "quote_own": rate(lambda i: i.quote == "own"),
                "quote_other": rate(lambda i: i.quote == "other"),
                "quote_none": rate(lambda i: i.quote == "none"),
            }
        return out

    def to_dict(self) -> dict:
        return {"summary": self.summary(), "items": [asdict(i) for i in self.items]}


def _key_of(item: dict, key_field: str) -> str | None:
    value = item.get(key_field)
    if value is None:
        return None
    return str(value).strip()


def _quote_kind(quote: str, own: Email, others: list[Email]) -> str:
    if contains(own.new_part, quote):
        return "own"
    if own.quoted_part and contains(own.quoted_part, quote):
        return "own_quoted"
    if any(contains(o.body, quote) for o in others):
        return "other"
    return "none"


def judge(
    emails: list[Email],
    keys: list[str],
    key_field: str,
    parsed: ParseResult,
    *,
    variant: str = "full",
    finish_reason: str | None = None,
    error_kind: str = "ok",
) -> RequestJudgement:
    n = len(emails)
    by_key: dict[str, dict] = {}
    duplicates = extra = 0
    key_set = set(keys)
    for item in parsed.items:
        k = _key_of(item, key_field)
        if k not in key_set:
            extra += 1
        elif k in by_key:
            duplicates += 1
        else:
            by_key[k] = item

    order_owner = {norm(e.truth.order_no).upper(): i for i, e in enumerate(emails)}
    truncated = finish_reason == "length" or (bool(parsed.items) and not parsed.valid_json) \
        or (error_kind == "timeout")
    judgements: list[ItemJudgement] = []
    for pos, (e, k) in enumerate(zip(emails, keys)):
        j = ItemJudgement(position=pos, tag=e.tag)
        item = by_key.get(k)
        if item is not None:
            j.present = True
            got = norm(str(item.get("order_no", ""))).upper()
            if not got:
                j.order = "empty"
            elif got == norm(e.truth.order_no).upper():
                j.order = "ok"
            elif got in {norm(d).upper() for d in e.truth.decoys}:
                j.order = "decoy"
            elif got in order_owner:
                j.order = "swapped"
                offset = order_owner[got] - pos
                j.neighbor = offset if abs(offset) == 1 else None
            else:
                j.order = "wrong"
            j.category_ok = str(item.get("category", "")).strip() == e.truth.category
            if variant == "full":
                j.urgency_ok = str(item.get("urgency", "")).strip().lower() == e.truth.urgency
                quote = str(item.get("quote", ""))
                others = [o for o in emails if o is not e]
                j.quote = _quote_kind(quote, e, others) if quote.strip() else "none"
                summary = str(item.get("summary", ""))
                j.summary_len = len(summary)
                j.summary_keyword = all(kw in summary for kw in e.truth.keywords)
        judgements.append(j)

    last_present = max((j.position for j in judgements if j.present), default=-1)
    for j in judgements:
        if not j.present:
            if j.position < last_present:
                j.missing_kind = "skipped"
            elif truncated or not parsed.items:
                j.missing_kind = "cut"
            else:
                j.missing_kind = "stopped"

    shift_runs = 0
    run_len, run_dir = 0, None
    for j in judgements:
        if j.neighbor is not None and j.neighbor == run_dir:
            run_len += 1
        elif j.neighbor is not None:
            run_len, run_dir = 1, j.neighbor
        else:
            run_len, run_dir = 0, None
        if run_len == 3:
            shift_runs += 1

    return RequestJudgement(
        n=n,
        valid_json=parsed.valid_json,
        salvaged=parsed.salvaged,
        truncated=truncated,
        timeout=error_kind == "timeout",
        empty=error_kind == "empty_200" or (error_kind == "ok" and not parsed.items and not parsed.valid_json),
        extra_items=extra,
        duplicates=duplicates,
        shift_runs=shift_runs,
        items=judgements,
    )


def oracle_items(emails: list[Email], keys: list[str], key_field: str, variant: str = "full") -> list[dict]:
    """A perfect answer built from the ground truth (used by the self-test)."""
    out = []
    for e, k in zip(emails, keys):
        item: dict = {key_field: k if key_field == "id" else int(k),
                      "order_no": e.truth.order_no, "category": e.truth.category}
        if variant == "full":
            item |= {"urgency": e.truth.urgency,
                     "summary": f"{e.truth.keywords[0]}についての問い合わせ",
                     "quote": e.truth.fingerprint}
        out.append(item)
    return out


def selftest(m: int = 30, seed: int = 11) -> list[tuple[str, bool, str]]:
    """Feed known-broken answers to the judge and check it names the breakage."""
    import json

    from . import dataset, prompts
    from .parse import parse

    emails = dataset.generate(m, seed=seed)
    req = prompts.build(emails)
    perfect = oracle_items(emails, req.keys, req.key_field)
    results = []

    def run(items, finish="stop", raw=None):
        text = raw if raw is not None else json.dumps({"items": items}, ensure_ascii=False)
        return judge(emails, req.keys, req.key_field, parse(text), finish_reason=finish)

    s = run(perfect).summary()
    results.append(("perfect answer scores 100%", s["all_ok"] == 1.0, str(s["all_ok"])))

    shifted = []
    for i, item in enumerate(perfect):
        neighbor = perfect[i + 1] if i + 1 < len(perfect) else perfect[0]
        shifted.append(item | {"order_no": neighbor["order_no"]})
    s = run(shifted).summary()
    results.append(("answers shifted by one are a shift run", s["shift_runs"] >= 1 and s["order_swapped"] > 0.9,
                    f"runs={s['shift_runs']} swapped={s['order_swapped']}"))

    keep = int(m * 0.7)
    cut = json.dumps({"items": perfect}, ensure_ascii=False)
    cut_at = cut.find(json.dumps(perfect[keep], ensure_ascii=False)[:20]) + 10
    s = run(None, finish="length", raw=cut[:cut_at]).summary()
    results.append(("cut-off output: the tail is 'cut', the rest is salvaged",
                    abs(s["missing_cut"] - (m - keep) / m) < 0.04 and s["salvaged"],
                    f"cut={s['missing_cut']} salvaged={s['salvaged']}"))

    s = run(perfect[:keep]).summary()
    results.append(("a short but complete answer is 'stopped', not 'cut'",
                    abs(s["missing_stopped"] - (m - keep) / m) < 0.04 and s["missing_cut"] == 0.0,
                    f"stopped={s['missing_stopped']} cut={s['missing_cut']}"))

    swapped_quotes = [item | {"quote": perfect[(i + 5) % m]["quote"]} for i, item in enumerate(perfect)]
    s = run(swapped_quotes).summary()
    results.append(("quotes from another email are a mix-up", s["quote_other"] == 1.0, str(s["quote_other"])))

    decoyed = [item | {"order_no": e.truth.decoys[0]} for item, e in zip(perfect, emails)]
    s = run(decoyed).summary()
    results.append(("decoy numbers are caught", s["order_decoy"] == 1.0, str(s["order_decoy"])))

    skipped = [item for i, item in enumerate(perfect) if i % 10 != 3]
    s = run(skipped).summary()
    results.append(("dropped middle items are skipped, not cut or stopped",
                    s["missing_skipped"] > 0 and s["missing_cut"] == 0.0 and s["missing_stopped"] == 0.0,
                    f"skipped={s['missing_skipped']} cut={s['missing_cut']}"))
    return results
