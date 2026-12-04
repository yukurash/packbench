import datetime as dt
import json

import httpx
import pytest

from packbench import smoke
from packbench.client import Client
from packbench.ledger import JST, BudgetExceeded, Ledger

TOKEN = "test-token-not-real"


def ok_body(content='{"ok": true}', finish="stop", usage=None):
    return {"choices": [{"message": {"content": content}, "finish_reason": finish}],
            "usage": usage or {"prompt_tokens": 10, "completion_tokens": 5}}


def make_client(tmp_path, handler, cap=100, **kw):
    calls = []

    def wrapped(request: httpx.Request):
        calls.append(request)
        return handler(request, len(calls))

    ledger = Ledger(tmp_path / "ledger.jsonl", cap)
    client = Client(TOKEN, base_url="https://api.example/v1", ledger=ledger,
                    transport=httpx.MockTransport(wrapped), sleep=lambda s: None, min_interval=0, **kw)
    return client, calls, ledger


def test_ok_call_sends_auth_and_records_usage(tmp_path):
    client, calls, ledger = make_client(tmp_path, lambda r, n: httpx.Response(200, json=ok_body()))
    res = client.chat("gpt-oss-120b", [{"role": "user", "content": "hi"}], max_tokens=10, phase="t")
    assert res.ok and res.content == '{"ok": true}' and res.usage["completion_tokens"] == 5
    assert calls[0].headers["authorization"] == f"Bearer {TOKEN}"
    body = json.loads(calls[0].content)
    assert body == {"model": "gpt-oss-120b", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 10}
    assert ledger.used() == 1
    assert TOKEN not in (tmp_path / "ledger.jsonl").read_text(encoding="utf-8")
    assert TOKEN not in repr(client) and TOKEN not in json.dumps(res.to_dict())


def test_empty_200_is_its_own_kind(tmp_path):
    client, _, _ = make_client(tmp_path, lambda r, n: httpx.Response(200, json=ok_body(content="")))
    assert client.chat("m", []).error_kind == "empty_200"


def test_429_then_success_retries_and_counts_both(tmp_path):
    def handler(r, n):
        return httpx.Response(429, headers={"retry-after": "3"}) if n == 1 else httpx.Response(200, json=ok_body())

    client, calls, ledger = make_client(tmp_path, handler)
    res = client.chat("m", [])
    assert res.ok and res.attempts == 2 and len(calls) == 2
    assert ledger.used() == 2  # retries may count against the free plan too


def test_5xx_gives_up_after_max_retries(tmp_path):
    client, calls, _ = make_client(tmp_path, lambda r, n: httpx.Response(503, text="busy"), max_retries=2)
    res = client.chat("m", [])
    assert res.error_kind == "5xx" and len(calls) == 3


def test_4xx_is_not_retried(tmp_path):
    client, calls, _ = make_client(tmp_path, lambda r, n: httpx.Response(400, text="max_tokens too large"))
    res = client.chat("m", [], max_tokens=10**6)
    assert res.error_kind == "http_4xx" and "max_tokens" in res.error and len(calls) == 1


def test_timeout_is_not_retried(tmp_path):
    def handler(r, n):
        raise httpx.ReadTimeout("slow", request=r)

    client, calls, ledger = make_client(tmp_path, handler)
    res = client.chat("m", [])
    assert res.error_kind == "timeout" and len(calls) == 1 and ledger.used() == 1


def test_cap_stops_before_sending(tmp_path):
    client, calls, _ = make_client(tmp_path, lambda r, n: httpx.Response(200, json=ok_body()), cap=1)
    client.chat("m", [])
    with pytest.raises(BudgetExceeded):
        client.chat("m", [])
    assert len(calls) == 1


def test_ledger_counts_per_month(tmp_path):
    t = [dt.datetime(2026, 11, 30, 23, 0, tzinfo=JST)]
    ledger = Ledger(tmp_path / "l.jsonl", 2, now=lambda: t[0])
    ledger.reserve("m")
    ledger.reserve("m")
    with pytest.raises(BudgetExceeded):
        ledger.reserve("m")
    t[0] = dt.datetime(2026, 12, 1, 0, 30, tzinfo=JST)
    assert ledger.used() == 0
    rid = ledger.reserve("m", phase="p2")
    ledger.done(rid, error_kind="ok")
    s = ledger.summary()
    assert s["by_month"] == {"2026-11": 2, "2026-12": 1} and s["by_phase"] == {"p2": 1}
    assert s["by_outcome"] == {"ok": 1}


def test_missing_token_fails_loudly(monkeypatch, tmp_path):
    monkeypatch.delenv("SAKURA_AI_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="SAKURA_AI_TOKEN"):
        Client(ledger=Ledger(tmp_path / "l.jsonl", 1))


def test_smoke_maxout_steps_down_until_accepted(tmp_path):
    def handler(r, n):
        limit = json.loads(r.content)["max_tokens"]
        return httpx.Response(400, text="too large") if limit > 32768 else httpx.Response(200, json=ok_body("はい"))

    client, calls, _ = make_client(tmp_path, handler)
    rows = smoke.run(client, "m", "maxout")
    assert [r["max_tokens"] for r in rows] == [131072, 65536, 32768]
    assert rows[-1]["error_kind"] == "ok"


def test_smoke_schema_detects_conformance(tmp_path):
    client, _, _ = make_client(tmp_path, lambda r, n: httpx.Response(200, json=ok_body('{"color": "青", "n": 7}')))
    rows = smoke.run(client, "m", "schema")
    assert [r["conforms"] for r in rows] == [True, True]
