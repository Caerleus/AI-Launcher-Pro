"""The audit log over time: it does not grow without end, a line cut by a power loss hides nothing else, and a full disk never blocks the node."""
import errno
import json

import pytest

from ainode.audit import AuditLog
from ainode.config import ConfigError, load_config
from ainode.statefile import archive, archived, last_lines, write_json, write_text

from conftest import FakeExecutor, ok, write_config


def fill(log, first, count):
    for i in range(first, first + count):
        log.record(source="t", action=f"a{i}", args={}, ok=True)


def names(log, n=500):
    return [r["action"] for r in log.tail(n)]


def test_a_line_cut_by_a_power_loss_hides_only_itself(tmp_path):
    log = AuditLog(tmp_path / "audit.jsonl")
    fill(log, 0, 2)
    with log.path.open("ab") as f:
        f.write(b'{"ts": "2026-12-20T16:0')                              # the power went off here
    again = AuditLog(log.path)
    fill(again, 2, 2)
    assert names(again) == ["a0", "a1", "a2", "a3"]
    with log.path.open("ab") as f:
        f.write(b"\x00\x00\x00\n[1]\n")                                 # what a file system may leave behind
    assert names(again) == ["a0", "a1", "a2", "a3"]


def test_a_full_log_goes_to_the_archive_and_nothing_is_ever_lost(tmp_path):
    keep = tmp_path / "_archive"
    log = AuditLog(tmp_path / "audit.jsonl", max_bytes=400, archive_dir=keep)
    fill(log, 0, 40)
    files = archived(log.path, keep)
    assert len(files) > 5 and [f.name[:10] for f in files] == [f"audit-{n:04d}" for n in range(1, len(files) + 1)]
    assert names(log, 5) == [f"a{i}" for i in range(35, 40)]              # the tail goes on into the archive
    kept = [json.loads(x)["action"] for f in [*files, log.path] for x in f.read_text().splitlines()]
    assert kept == [f"a{i}" for i in range(40)]


def test_an_archive_that_cannot_be_used_does_not_stop_the_log(tmp_path):
    (tmp_path / "_archive").write_text("a file is in the way")
    log = AuditLog(tmp_path / "audit.jsonl", max_bytes=100, archive_dir=tmp_path / "_archive")
    fill(log, 0, 5)
    assert names(log) == [f"a{i}" for i in range(5)] and log.warnings() == []


def test_archive_numbers_go_on_and_ignore_other_files(tmp_path):
    keep, f = tmp_path / "a", tmp_path / "benchmarks.jsonl"
    keep.mkdir()
    for name in ("benchmarks-0009-2024-01-18.jsonl", "benchmarks-0002-2026-12-22.jsonl", "benchmarks.jsonl.bak-1", "audit-0050-2026-12-22.jsonl"):
        (keep / name).write_text("x")
    f.write_text("new")
    made = archive(f, keep)                                               # the date of number 9 is wrong (no battery): the number decides
    assert made.name.startswith("benchmarks-0010-") and made.read_text() == "new" and not f.exists()
    assert [p.name[11:15] for p in archived(f, keep)] == ["0002", "0009", "0010"]


def test_without_a_limit_nothing_is_set_aside(tmp_path):
    log = AuditLog(tmp_path / "audit.jsonl")
    fill(log, 0, 50)
    assert [p.name for p in tmp_path.iterdir()] == ["audit.jsonl"]


def test_the_end_of_a_big_file_is_read_without_reading_the_rest(tmp_path):
    f = tmp_path / "big"
    f.write_text("".join(f"line {i} " + "é" * 500 + "\n" for i in range(3000)), encoding="utf-8")
    assert [x.split(" é")[0] for x in last_lines(f, 300)] == [f"line {i}" for i in range(2700, 3000)]
    assert len(last_lines(f, 10_000)) == 3000 and last_lines(tmp_path / "none", 5) == []


def test_a_disk_that_is_full_warns_and_the_node_still_works(make_service, tmp_path, monkeypatch, caplog):
    pressed = {"docker": False}

    def docker(argv):
        if argv[:2] == ("docker", "ps"):
            return ok(argv, "ainode-example-model\n")
        if argv[:2] == ("docker", "inspect"):
            return ok(argv, "/ainode-example-model|running|\n")
        if argv[:3] == ("docker", "rm", "-f"):
            pressed["docker"] = True
            return ok(argv)
        return None
    svc = make_service(FakeExecutor(handler=docker))
    monkeypatch.setattr(svc.audit, "_append", lambda text: (_ for _ in ()).throw(OSError(errno.ENOSPC, "No space left on device")))
    svc.dispatch("preset_stop", {"preset": "example-model"}, "t")
    assert pressed["docker"] and "preset_stop" in caplog.text              # the line is in the node's own log
    assert any("audit log" in w and "No space left" in w for w in svc.node_status()["warnings"])
    monkeypatch.undo()
    svc.dispatch("node_peers", {}, "t")
    assert svc.audit.warnings() == []


def test_a_speed_test_is_not_blocked_for_ever_by_a_full_disk(make_service, monkeypatch):
    def docker(argv):
        if argv[:2] == ("docker", "ps"):
            return ok(argv, "ainode-example-model\n")
        return ok(argv, "/ainode-example-model|running|\n") if argv[:2] == ("docker", "inspect") else None
    svc = make_service(FakeExecutor(handler=docker), http_reader=lambda *a: None, http_poster=lambda *a: None)
    monkeypatch.setattr(svc.audit, "_append", lambda text: (_ for _ in ()).throw(OSError(errno.ENOSPC, "full")))
    job = svc.dispatch("node_benchmark_start", {"preset": "example-model"}, "t")["job_id"]
    assert svc.dispatch("job_result", {"job_id": job, "wait": 10}, "t")["state"] == "failed" and not svc._bench_lock.locked()


def test_the_settings_are_read_and_checked(tmp_path):
    cfg = load_config(write_config(tmp_path, audit_max_mb=0, benchmarks_max_rows=9, archive_dir="old"))
    assert (cfg.audit_max_mb, cfg.benchmarks_max_rows, cfg.archive_dir) == (0, 9, (tmp_path / "old").resolve())
    for bad in ({"audit_max_mb": -1}, {"audit_max_mb": True}, {"benchmarks_max_rows": -1}, {"benchmarks_max_rows": "3"}, {"archive_dir": ""}):
        with pytest.raises(ConfigError):
            load_config(write_config(tmp_path, **bad))


def test_the_page_reads_are_not_logged_and_everything_else_is(make_service):
    from starlette.testclient import TestClient

    from ainode.server import build_app
    svc = make_service()
    base = f"http://{svc.config.bind}:{svc.config.port}"
    client = TestClient(build_app(svc), base_url=base)
    assert client.get("/api/node_peers", headers={"X-AINode-UI": "1"}).status_code == 200 and svc.audit.tail(5) == []
    assert client.get("/api/job_result", params={"job_id": "x"}, headers={"X-AINode-UI": "1"}).status_code == 404
    assert client.get("/api/node_peers").status_code == 200
    assert [(r["action"], r["ok"]) for r in svc.audit.tail(5)] == [("job_result", False), ("node_peers", True)]


def test_a_write_that_fails_leaves_the_old_file_and_no_leftovers(tmp_path, monkeypatch):
    from ainode import statefile
    f = tmp_path / "s.json"
    write_json(f, {"a": 1})
    assert f.stat().st_mode & 0o777 == 0o600
    monkeypatch.setattr(statefile.os, "replace", lambda a, b: (_ for _ in ()).throw(OSError("full")))
    with pytest.raises(OSError):
        write_text(f, "new")
    assert json.loads(f.read_text()) == {"a": 1} and [p.name for p in tmp_path.iterdir()] == ["s.json"]
