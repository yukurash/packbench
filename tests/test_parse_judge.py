import json

import pytest

from packbench import dataset, judge, prompts
from packbench.parse import parse


@pytest.fixture(scope="module")
def setup():
    emails = dataset.generate(12, seed=5)
    req = prompts.build(emails)
    perfect = judge.oracle_items(emails, req.keys, req.key_field)
    return emails, req, perfect


def _judge(setup, text, **kw):
    emails, req, _ = setup
    return judge.judge(emails, req.keys, req.key_field, parse(text), **kw)


def test_parse_plain_fenced_and_chatty():
    obj = {"count": 1, "missing_ids": [], "items": [{"id": "A"}]}
    for text in (json.dumps(obj), "```json\n" + json.dumps(obj) + "\n```", "はい。\n" + json.dumps(obj) + "\n以上です"):
        r = parse(text)
        assert r.valid_json and r.items == [{"id": "A"}] and r.count == 1 and r.missing_ids == []


def test_parse_top_level_array():
    r = parse('[{"id": "A"}, {"id": "B"}]')
    assert r.valid_json and [i["id"] for i in r.items] == ["A", "B"]


def test_parse_salvages_cut_off_items():
    text = '{"items": [{"id": "A", "summary": "括弧 } と \\" を含む"}, {"id": "B"}, {"id": "C", "sum'
    r = parse(text)
    assert not r.valid_json and r.salvaged
    assert [i["id"] for i in r.items] == ["A", "B"]


def test_parse_empty_and_garbage():
    assert parse("").items == [] and not parse(None).valid_json
    assert parse("no json here").items == []


def test_contains_tolerates_spacing_and_width():
    assert judge.contains("リビングで使っている加湿器", "リビング で 使っている　加湿器")
    assert judge.contains("ＯＲＤ－１２３４５６", "ORD-123456")
    assert not judge.contains("まったく別の文です", "リビングで使っている加湿器")


def test_perfect_answer(setup):
    _, _, perfect = setup
    s = _judge(setup, json.dumps({"items": perfect}, ensure_ascii=False)).summary()
    assert s["all_ok"] == 1.0 and s["present"] == 1.0 and not s["truncated"]


def test_order_number_kinds(setup):
    emails, _, perfect = setup
    items = [dict(p) for p in perfect]
    items[0]["order_no"] = emails[0].truth.decoys[0]          # decoy
    items[1]["order_no"] = emails[5].truth.order_no           # another email's (not a neighbor)
    items[2]["order_no"] = "ORD-000000"                       # wrong
    items[3]["order_no"] = emails[3].truth.order_no.lower()   # case only: still ok
    r = _judge(setup, json.dumps({"items": items}, ensure_ascii=False))
    kinds = [i.order for i in r.items[:4]]
    assert kinds == ["decoy", "swapped", "wrong", "ok"]
    assert r.items[1].neighbor is None


def test_duplicates_and_extra_items(setup):
    _, _, perfect = setup
    items = perfect + [perfect[0], {"id": "ZZZZ", "order_no": "x", "category": "返金"}]
    r = _judge(setup, json.dumps({"items": items}, ensure_ascii=False))
    assert r.duplicates == 1 and r.extra_items == 1 and r.summary()["all_ok"] == 1.0


def test_index_keys_without_id_tags():
    emails = dataset.generate(4, seed=9)
    req = prompts.build(emails, prompts.Tricks.parse("none"), "light")
    items = judge.oracle_items(emails, req.keys, req.key_field, "light")
    assert items[0]["index"] == 1
    r = judge.judge(emails, req.keys, req.key_field, parse(json.dumps(items, ensure_ascii=False)), variant="light")
    s = r.summary()
    assert s["all_ok"] == 1.0 and "quote_own" not in s


def test_empty_response_and_timeout(setup):
    r = _judge(setup, "", error_kind="empty_200")
    assert r.empty and r.summary()["missing_cut"] == 1.0
    r = _judge(setup, '{"items": [', error_kind="timeout")
    assert r.timeout and r.truncated


def test_selftest_passes():
    assert all(passed for _, passed, _ in judge.selftest())


def test_missing_kinds(setup):
    _, _, perfect = setup
    middle = perfect[:3] + perfect[4:8]
    r = _judge(setup, json.dumps({"items": middle}, ensure_ascii=False), finish_reason="stop")
    kinds = [i.missing_kind for i in r.items]
    assert kinds[3] == "skipped" and kinds[8:] == ["stopped"] * 4
    r = _judge(setup, json.dumps({"items": middle}, ensure_ascii=False), finish_reason="length")
    assert [i.missing_kind for i in r.items][8:] == ["cut"] * 4
