"""A real node keeps its own files in presets/ and profiles/. Those folders may be empty or missing, and nothing in the tests may depend on them."""
import re
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from ainode.audit import AuditLog
from ainode.cli import main, run_doctor
from ainode.config import load_config
from ainode.presets import load_presets
from ainode.profiles import load_profiles
from ainode.server import build_app
from ainode.service import BadArguments, NodeService

from conftest import PORT, FakeExecutor, write_config

CASES = {
    "presets empty, profiles missing": ("empty", "missing"),
    "presets missing, profiles empty": ("missing", "empty"),
    "both empty": ("empty", "empty"),
    "both missing": ("missing", "missing"),
}


def folders(tmp_path, presets: str, profiles: str):
    paths = {}
    for name, state in (("live_presets", presets), ("live_profiles", profiles)):
        p = tmp_path / name
        if state == "empty":
            p.mkdir()
        paths[name] = str(p)
    return write_config(tmp_path, presets_dir=paths["live_presets"], profiles_dir=paths["live_profiles"])


@pytest.mark.parametrize("presets,profiles", CASES.values(), ids=CASES.keys())
def test_doctor_only_warns_for_empty_or_missing_folders(tmp_path, presets, profiles):
    checks = {c.name: c for c in run_doctor(str(folders(tmp_path, presets, profiles)), FakeExecutor(), check_port=False)}
    assert [c.name for c in checks.values() if c.status == "fail"] == []             # never a failure
    assert checks["presets"].status == "warn" and "0 preset(s)" in checks["presets"].detail
    assert checks["profiles"].status in ("ok", "warn") and checks["profiles"].detail.startswith("none")


@pytest.mark.parametrize("presets,profiles", CASES.values(), ids=CASES.keys())
def test_the_node_starts_with_nothing_to_load(tmp_path, monkeypatch, capsys, presets, profiles):
    import uvicorn
    started = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: started.update(app=app, **kw))     # do not really listen
    assert main(["serve", "--config", str(folders(tmp_path, presets, profiles))]) == 0
    assert started["host"] == "127.0.0.1" and "not starting" not in capsys.readouterr().err
    with TestClient(started["app"], base_url=f"http://127.0.0.1:{PORT}") as c:
        assert c.get("/health").json()["status"] == "alive"
        assert c.get("/api/preset_list").json()["result"] == []
        assert c.get("/api/profile_list").json()["result"] == []
        r = c.post("/api/preset_load_start", json={"preset": "anything", "gpu": "0"})
        assert r.status_code == 422 and "available: none" in r.json()["error"]


def test_loaders_return_nothing_for_empty_and_missing_folders(tmp_path):
    cfg = load_config(write_config(tmp_path, presets_dir=str(tmp_path / "nope"), profiles_dir=str(tmp_path / "nope2")))
    (tmp_path / "empty").mkdir()
    for d in (tmp_path / "nope", tmp_path / "empty"):
        assert load_presets(d) == {} and load_profiles(d, {}, cfg) == {}


def test_a_gitkeep_alone_is_not_a_preset(tmp_path):
    (tmp_path / ".gitkeep").write_text("")
    assert load_presets(tmp_path) == {}


def test_tests_never_read_the_repos_live_folders():
    """The examples live in examples/. A test that reads presets/ or profiles/ of the repo would break on a real node."""
    offenders = []
    for path in Path(__file__).parent.glob("test_*.py"):
        if path.name == Path(__file__).name:
            continue
        if re.search(r'REPO\s*/\s*"(presets|profiles)"', path.read_text(encoding="utf-8")):
            offenders.append(path.name)
    assert not offenders, f"point these at EXAMPLES: {offenders}"
