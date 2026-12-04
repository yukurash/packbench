"""Read the model's JSON, including the broken kinds packed requests tend to produce.

- Code fences and chatter around the JSON are tolerated.
- When the output was cut off (max_tokens, timeout), complete objects inside the
  "items" array are salvaged and the last, unfinished one is dropped.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```\s*$")


@dataclass
class ParseResult:
    items: list[dict] = field(default_factory=list)
    valid_json: bool = False
    salvaged: bool = False
    count: int | None = None
    missing_ids: list | None = None


def _strip(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = _FENCE.sub("", text)
    return text.strip()


def _objects_in_array(text: str, start: int) -> list[dict]:
    """Complete top-level {...} objects in the array that opens at text[start] == '['."""
    out: list[dict] = []
    depth = 0
    in_str = False
    escape = False
    obj_start = None
    for i in range(start + 1, len(text)):
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                obj_start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and obj_start is not None:
                try:
                    obj = json.loads(text[obj_start:i + 1])
                    if isinstance(obj, dict):
                        out.append(obj)
                except json.JSONDecodeError:
                    pass
                obj_start = None
        elif ch == "]" and depth == 0:
            break
    return out


def _from_obj(obj) -> ParseResult | None:
    if isinstance(obj, list):
        return ParseResult(items=[x for x in obj if isinstance(x, dict)], valid_json=True)
    if isinstance(obj, dict) and isinstance(obj.get("items"), list):
        count = obj.get("count")
        missing = obj.get("missing_ids")
        return ParseResult(
            items=[x for x in obj["items"] if isinstance(x, dict)],
            valid_json=True,
            count=count if isinstance(count, int) else None,
            missing_ids=missing if isinstance(missing, list) else None,
        )
    return None


def parse(text: str | None) -> ParseResult:
    if not text:
        return ParseResult()
    body = _strip(text)
    # 1) the whole thing, 2) the outermost {...} or [...]
    candidates = [body]
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        a, b = body.find(open_ch), body.rfind(close_ch)
        if a != -1 and b > a:
            candidates.append(body[a:b + 1])
    for cand in candidates:
        try:
            result = _from_obj(json.loads(cand))
        except json.JSONDecodeError:
            continue
        if result is not None:
            return result
    # 3) salvage complete items from a cut-off array
    m = re.search(r'"items"\s*:\s*\[', body)
    start = m.end() - 1 if m else body.find("[")
    if start == -1:
        return ParseResult()
    items = _objects_in_array(body, start)
    return ParseResult(items=items, valid_json=False, salvaged=bool(items))
