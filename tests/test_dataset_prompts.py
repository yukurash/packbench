import datetime as dt
import json
import re

import pytest

from packbench import cli, dataset, prompts
from packbench import templates as T


@pytest.fixture(scope="module")
def emails():
    return dataset.generate(200, seed=42, profile="normal")


def test_same_seed_same_digest():
    a = dataset.digest(dataset.generate(50, seed=7))
    assert a == dataset.digest(dataset.generate(50, seed=7))
    assert a != dataset.digest(dataset.generate(50, seed=8))


def test_identifiers_are_unique(emails):
    for attr in ("tag", "body"):
        values = [getattr(e, attr) for e in emails]
        assert len(set(values)) == len(values)
    orders = [e.truth.order_no for e in emails]
    decoys = [d for e in emails for d in e.truth.decoys]
    assert len(set(orders)) == len(orders)
    assert not set(orders) & set(decoys)
    fps = [e.truth.fingerprint for e in emails]
    assert len(set(fps)) == len(fps)


def test_truth_is_in_the_new_part_and_decoys_are_present(emails):
    for e in emails:
        assert e.truth.order_no in e.new_part
        assert e.truth.fingerprint in e.new_part
        assert e.truth.fingerprint not in e.quoted_part
        assert 2 <= len(e.truth.decoys) <= 3
        for d in e.truth.decoys:
            assert d in e.body
        assert e.truth.category in T.CATEGORIES
        assert e.truth.keywords[0] in e.body


def test_urgency_matches_the_dates_in_the_body(emails):
    for e in emails:
        assert e.truth.urgency == dataset.urgency_for(e.truth.deadline_days)
        if e.truth.deadline_days is None:
            continue
        received = dt.date.fromisoformat(e.received_at[:10])
        deadline = received + dt.timedelta(days=e.truth.deadline_days)
        assert f"{deadline.month}月{deadline.day}日" in e.new_part


def test_lengths_follow_the_profile():
    for profile, (lo, hi) in dataset.PROFILES.items():
        es = dataset.generate(30, seed=1, profile=profile)
        assert all(len(e.body) >= lo * 0.8 for e in es), profile
        assert all(len(e.body) <= hi + 400 for e in es), profile


def test_rotate_moves_each_email_through_positions():
    es = dataset.generate(9, seed=3)
    tags = [e.tag for e in es]
    r1 = [e.tag for e in dataset.rotate(es, 1)]
    assert r1 == tags[3:] + tags[:3]
    assert [e.tag for e in dataset.rotate(es, 3)] == tags


def test_roundtrip(tmp_path, emails):
    path = tmp_path / "e.jsonl"
    dataset.save(emails[:5], path)
    assert dataset.digest(dataset.load(path)) == dataset.digest(emails[:5])


def test_tricks_parse():
    assert prompts.Tricks.parse("all") == prompts.Tricks()
    assert prompts.Tricks.parse("none").label() == "none"
    assert prompts.Tricks.parse("-t2") == prompts.Tricks(True, False, True, True)
    assert prompts.Tricks.parse("t1,t3") == prompts.Tricks(True, False, True, False)


def test_build_all_tricks(emails):
    es = emails[:3]
    req = prompts.build(es, prompts.Tricks(), "full")
    user = req.messages[1]["content"]
    system = req.messages[0]["content"]
    assert req.keys == [e.tag for e in es] and req.key_field == "id"
    assert all(f'<mail id="{e.tag}">' in user for e in es)
    assert user.startswith("全3通です。")
    assert "id の順番" in user  # t4 sandwich
    assert req.response_format["type"] == "json_schema"
    schema = req.response_format["json_schema"]["schema"]
    assert set(schema["properties"]) == {"count", "missing_ids", "items"}
    assert set(schema["properties"]["items"]["items"]["properties"]) == {
        "id", "order_no", "category", "urgency", "summary", "quote"}
    assert "JSON Schema" in system


def test_build_no_tricks_light(emails):
    es = emails[:3]
    req = prompts.build(es, prompts.Tricks.parse("none"), "light")
    user = req.messages[1]["content"]
    assert req.key_field == "index" and req.keys == ["1", "2", "3"]
    assert "<mail" not in user and user.count("-----") == 4
    assert req.response_format is None
    assert "全3通" not in user and "id の順番" not in user
    assert "summary" not in req.messages[0]["content"]


def test_gen_writes_outside_repo(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PACKBENCH_DATA_DIR", str(tmp_path))
    assert cli.main(["gen", "--m", "5", "--seed", "1"]) == 0
    out = capsys.readouterr().out
    assert re.search(r"sha256 [0-9a-f]{64}", out)
    files = list((tmp_path / "work").glob("emails-*.jsonl"))
    assert len(files) == 1
    assert len(files[0].read_text(encoding="utf-8").splitlines()) == 5
    json.loads(files[0].read_text(encoding="utf-8").splitlines()[0])
