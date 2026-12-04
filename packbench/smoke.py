"""Day-0 checks against the real API. Each check costs a handful of requests.

basic   text comes back and usage is reported (with and without reasoning_effort)
maxout  largest max_tokens the model accepts (descending until one is accepted)
speed   output tokens per second on a long answer, and how long one request may run
schema  whether response_format json_schema is honored
temp    whether temperature=0 gives the same answer twice
"""

from __future__ import annotations

import json
import time

from .client import ChatResult, Client

CHECKS = ("basic", "maxout", "speed", "schema", "temp")
MAXOUT_STEPS = (131072, 65536, 32768, 16384, 8192)


def _row(check: str, model: str, res: ChatResult, **extra) -> dict:
    return {
        "check": check, "model": model, "error_kind": res.error_kind, "status": res.status,
        "finish_reason": res.finish_reason, "usage": res.usage, "elapsed": round(res.elapsed, 2),
        "attempts": res.attempts, "content_head": res.content[:200], "error": res.error[:300], **extra,
    }


def basic(client: Client, model: str) -> list[dict]:
    msgs = [{"role": "user", "content": '次のJSONだけを返してください: {"ok": true}'}]
    rows = [_row("basic", model, client.chat(model, msgs, max_tokens=2048, phase="smoke"))]
    if model.startswith("gpt-oss"):
        res = client.chat(model, msgs, max_tokens=2048, reasoning_effort="low", phase="smoke")
        rows.append(_row("basic", model, res, reasoning_effort="low"))
    return rows


def maxout(client: Client, model: str) -> list[dict]:
    msgs = [{"role": "user", "content": "「はい」とだけ答えてください。"}]
    rows = []
    for limit in MAXOUT_STEPS:
        res = client.chat(model, msgs, max_tokens=limit, phase="smoke")
        rows.append(_row("maxout", model, res, max_tokens=limit))
        if res.error_kind != "http_4xx":
            break
    return rows


def speed(client: Client, model: str, target_tokens: int = 8000) -> list[dict]:
    msgs = [{"role": "user", "content": "1から3000までの整数を、半角カンマ区切りで1行に省略せずすべて書いてください。ほかには何も書かないでください。"}]
    res = client.chat(model, msgs, max_tokens=target_tokens + 4000, phase="smoke")
    out_tokens = res.usage.get("completion_tokens") or 0
    tps = round(out_tokens / res.elapsed, 1) if res.elapsed else None
    return [_row("speed", model, res, tokens_per_sec=tps)]


SCHEMA = {
    "type": "object",
    "properties": {"color": {"type": "string", "enum": ["赤", "青", "緑"]}, "n": {"type": "integer"}},
    "required": ["color", "n"],
    "additionalProperties": False,
}


def schema(client: Client, model: str) -> list[dict]:
    # The prompt pulls away from the schema on purpose: only an enforced schema keeps "青".
    msgs = [{"role": "user", "content": "空の色を英語で、ついでに好きな数字を文章で教えてください。"}]
    rows = []
    for fmt in ({"type": "json_schema", "json_schema": {"name": "t", "strict": True, "schema": SCHEMA}},
                {"type": "json_object"}):
        res = client.chat(model, msgs, max_tokens=4096, response_format=fmt, phase="smoke")
        conforms = False
        try:
            obj = json.loads(res.content)
            conforms = set(obj) == {"color", "n"} and obj["color"] in ("赤", "青", "緑") and isinstance(obj["n"], int)
        except (json.JSONDecodeError, TypeError):
            pass
        rows.append(_row("schema", model, res, response_format=fmt["type"], conforms=conforms))
    return rows


def temp(client: Client, model: str) -> list[dict]:
    msgs = [{"role": "user", "content": "架空のカフェの名前を3つ、改行区切りで考えてください。"}]
    a = client.chat(model, msgs, max_tokens=2048, temperature=0, phase="smoke")
    b = client.chat(model, msgs, max_tokens=2048, temperature=0, phase="smoke")
    same = a.ok and b.ok and a.content.strip() == b.content.strip()
    return [_row("temp", model, a), _row("temp", model, b, identical=same)]


def run(client: Client, model: str, check: str) -> list[dict]:
    fn = {"basic": basic, "maxout": maxout, "speed": speed, "schema": schema, "temp": temp}[check]
    rows = fn(client, model)
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    for r in rows:
        r["at"] = stamp
    return rows
