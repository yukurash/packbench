import importlib.util
import json
from pathlib import Path

from packbench import cli, config

ROOT = Path(__file__).resolve().parent.parent


def _check_private():
    spec = importlib.util.spec_from_file_location("check_private", ROOT / "scripts" / "check_private.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_data_dir_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv("PACKBENCH_DATA_DIR", str(tmp_path))
    assert config.data_dir() == tmp_path.resolve()
    assert config.paths().runs == tmp_path.resolve() / "runs"


def test_default_data_dir_is_outside_repo(monkeypatch):
    monkeypatch.delenv("PACKBENCH_DATA_DIR", raising=False)
    assert not config.is_inside_repo(config.data_dir())
    assert config.is_inside_repo(Path(config.__file__))


def test_max_requests_default_and_override(monkeypatch):
    monkeypatch.delenv("PACKBENCH_MAX_REQUESTS", raising=False)
    assert config.max_requests() == 1500
    monkeypatch.setenv("PACKBENCH_MAX_REQUESTS", "20")
    assert config.max_requests() == 20


def test_doctor_reports_missing_token(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PACKBENCH_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("SAKURA_AI_TOKEN", raising=False)
    assert cli.main(["doctor"]) == 1
    assert "SAKURA_AI_TOKEN: not set" in capsys.readouterr().out


def test_doctor_never_prints_the_token(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PACKBENCH_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SAKURA_AI_TOKEN", "secret-value-123")
    assert cli.main(["doctor"]) == 0
    assert "secret-value-123" not in capsys.readouterr().out


def test_check_private_blocks_drafts_and_raw_data(tmp_path):
    mod = _check_private()
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "ok.json").write_text(json.dumps({"n": 5, "missing_rate": 0.1}), encoding="utf-8")
    (tmp_path / "results" / "raw.json").write_text(json.dumps({"choices": [{"message": {}}]}), encoding="utf-8")
    names = [
        "packbench/cli.py",
        "results/ok.json",
        "results/raw.json",
        "results/out.jsonl",
        "article/article.md",
        "runs/x/1.json",
        "packbench-private/a.md",
        ".env",
        ".env.local",
    ]
    bad = {p.split(":")[0] for p in mod.problems_for(names, tmp_path)}
    assert bad == {
        "results/raw.json",
        "results/out.jsonl",
        "article/article.md",
        "runs/x/1.json",
        "packbench-private/a.md",
        ".env",
        ".env.local",
    }


def test_repository_itself_is_clean():
    import subprocess

    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    names = [n for n in out.decode("utf-8").split("\0") if n]
    assert _check_private().problems_for(names, ROOT) == []
