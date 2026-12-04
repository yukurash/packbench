"""Build one packed request from N emails.

Prompt tricks that can be switched on and off (the ablation factors):
- t1 ID tags: each email is wrapped in <mail id="K7Q2">. Off: separated by '-----',
  and the model returns the 1-based position as "index".
- t2 output schema: a JSON schema in the prompt and as response_format. Off: fields in prose.
- t3 count and self-check: the prompt states N (and the IDs); the output carries
  "count" and "missing_ids".
- t4 sandwich: the key instructions and the expected order are repeated after the data.

Output variants: "full" (all fields) and "light" (id, order_no, category only).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from . import templates as T
from .dataset import Email

VARIANTS = ("full", "light")


@dataclass(frozen=True)
class Tricks:
    t1: bool = True
    t2: bool = True
    t3: bool = True
    t4: bool = True

    @staticmethod
    def parse(spec: str) -> "Tricks":
        """'all', 'none', or a comma list like 't1,t3'; '-t2' means all but t2."""
        spec = spec.strip()
        if spec in ("all", ""):
            return Tricks()
        if spec == "none":
            return Tricks(False, False, False, False)
        if spec.startswith("-"):
            off = {s.strip() for s in spec[1:].split(",")}
            return Tricks(**{k: k not in off for k in ("t1", "t2", "t3", "t4")})
        on = {s.strip() for s in spec.split(",")}
        return Tricks(**{k: k in on for k in ("t1", "t2", "t3", "t4")})

    def label(self) -> str:
        on = [k for k in ("t1", "t2", "t3", "t4") if getattr(self, k)]
        return "all" if len(on) == 4 else "none" if not on else "+".join(on)


@dataclass
class PackedRequest:
    messages: list[dict]
    response_format: dict | None
    keys: list[str]  # what the model should use to refer to each email, in input order
    key_field: str  # "id" or "index"
    variant: str
    tricks: Tricks
    meta: dict = field(default_factory=dict)


def item_schema(variant: str, key_field: str) -> dict:
    props: dict = {
        key_field: {"type": "string"} if key_field == "id" else {"type": "integer"},
        "order_no": {"type": "string"},
        "category": {"type": "string", "enum": T.CATEGORIES},
    }
    if variant == "full":
        props |= {
            "urgency": {"type": "string", "enum": T.URGENCIES},
            "summary": {"type": "string"},
            "quote": {"type": "string"},
        }
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def output_schema(variant: str, key_field: str, t3: bool) -> dict:
    props: dict = {}
    if t3:
        props["count"] = {"type": "integer"}
        props["missing_ids"] = {"type": "array", "items": {"type": "string"}}
    props["items"] = {"type": "array", "items": item_schema(variant, key_field)}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def _field_rules(variant: str, key_field: str) -> str:
    key_rule = (
        "- id: メールに付いている id をそのまま"
        if key_field == "id"
        else "- index: そのメールが何通目か（1から数える）"
    )
    rules = [
        key_rule,
        "- order_no: 今回の問い合わせの対象になっている注文番号（ORD-から始まる）。"
        "以前の注文、請求書番号、引用された過去のやり取りに出てくる番号は対象外",
        "- category: 次から1つ。お客様が本当に求めていることで選ぶ（文中に出てくる言葉ではなく）: "
        + "、".join(T.CATEGORIES),
    ]
    if variant == "full":
        rules += [
            "- urgency: 受信日時の日付から、お客様が書いた期限までの日数で決める。"
            "3日以内なら high、4〜7日なら medium、8日以上か期限が書かれていなければ low",
            "- summary: 何が起きていて何を求めているかを60字以内の日本語で",
            "- quote: 本文から、この問い合わせだけに当てはまる一文を、一字一句変えずに引用（40字以内）。"
            "引用された過去のやり取り（> で始まる行）からは選ばない",
        ]
    return "\n".join(rules)


def _system(variant: str, key_field: str, tricks: Tricks, n: int) -> str:
    parts = [
        "あなたはネットショップのサポート窓口の担当者です。",
        f"これから届く{n}通の問い合わせメールを読み、1通ごとに次の項目を取り出してください。",
        _field_rules(variant, key_field),
    ]
    if tricks.t2:
        schema = output_schema(variant, key_field, tricks.t3)
        parts.append("出力は次の JSON Schema に従う JSON オブジェクト1つだけにしてください。\n"
                     + json.dumps(schema, ensure_ascii=False))
    else:
        shape = '{"items": [ ... ]}'
        if tricks.t3:
            shape = '{"count": 件数, "missing_ids": [...], "items": [ ... ]}'
        parts.append(f"出力は {shape} の形の JSON だけにしてください。items には1通につき1つ、上の項目を持つオブジェクトを入れます。")
    if tricks.t3:
        parts.append(f"items は必ず{n}件にしてください。最後に count に件数を入れ、"
                     "取り出せなかったメールがあれば missing_ids にその id（または index）を入れてください。")
    parts.append("説明やコードブロックは付けないでください。")
    return "\n\n".join(parts)


def _render_mail(e: Email, key: str, t1: bool) -> str:
    if t1:
        return f'<mail id="{key}">\n{e.body}\n</mail>'
    return f"-----\n{e.body}"


def build(emails: list[Email], tricks: Tricks = Tricks(), variant: str = "full") -> PackedRequest:
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    n = len(emails)
    key_field = "id" if tricks.t1 else "index"
    keys = [e.tag for e in emails] if tricks.t1 else [str(i + 1) for i in range(n)]

    user_parts = []
    if tricks.t3:
        head = f"全{n}通です。"
        if tricks.t1:
            head += "id の一覧: " + ", ".join(keys)
        user_parts.append(head)
    user_parts.append("\n\n".join(_render_mail(e, k, tricks.t1) for e, k in zip(emails, keys)))
    if not tricks.t1:
        user_parts[-1] += "\n-----"
    if tricks.t4:
        tail = (f"以上の{n}通について、最初に示した項目を1通ずつ取り出してください。"
                "order_no は今回の対象の注文番号だけ、category はお客様が本当に求めていることで選びます。")
        tail += f" items は上から順に{n}件。" + ("id の順番: " + ", ".join(keys) if tricks.t1 else "")
        user_parts.append(tail)

    messages = [
        {"role": "system", "content": _system(variant, key_field, tricks, n)},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]
    response_format = None
    if tricks.t2:
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": "extraction", "strict": True,
                            "schema": output_schema(variant, key_field, tricks.t3)},
        }
    return PackedRequest(messages, response_format, keys, key_field, variant, tricks,
                         meta={"n": n, "tags": [e.tag for e in emails]})


def prompt_chars(req: PackedRequest) -> int:
    return sum(len(m["content"]) for m in req.messages)
