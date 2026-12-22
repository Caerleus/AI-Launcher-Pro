"""The history of the node: everything is kept and can be asked for, and a file leaves the archive only when somebody agreed to it."""
import json

import pytest

from ainode.service import BadArguments, PermissionDenied
from ainode.statefile import archive


def line(ts, action, ok=True, source="mcp", **extra):
    return json.dumps({"ts": f"{ts}T10:00:00+0100", "source": source, "action": action, "args": {}, "ok": ok, **extra}) + "\n"


@pytest.fixture
def svc(make_service):
    s = make_service()
    old = s.config.archive_dir
    old.mkdir()
    (old / "audit-0001-2026-11-30.jsonl").write_text(line("2026-11-18", "preset_load_start", args={"preset": "gemma"}) + line("2026-11-18", "node_status") * 3
                                                     + line("2026-11-18", "preset_load_start.ab12", ok=False, source="job", error="out of memory") + '{"cut": "by a power lo')
    s.audit.path.write_text(line("2026-12-05", "preset_load_start", args={"preset": "Swift"}) + line("2026-12-06", "node_status", ok=False, error="boom") + line("2026-12-06", "node_shutdown"))
    return s


def ask(svc, **args):
    return svc.dispatch("audit_history", args, "test")


def test_the_history_goes_through_the_archive_and_counts_by_period(svc):
    out = ask(svc)
    assert out["counts"]["2026-11"] == {"preset_load_start": {"calls": 1, "failed": 0}, "preset_load_start (job)": {"calls": 1, "failed": 1}}
    assert out["counts"]["2026-12"] == {"preset_load_start": {"calls": 1, "failed": 0}, "node_status": {"calls": 1, "failed": 1}, "node_shutdown": {"calls": 1, "failed": 0}}
    assert out["matched"] == 5 and out["first"].startswith("2026-11-18") and [r["ts"][:10] for r in out["rows"]] == sorted(r["ts"][:10] for r in out["rows"])
    assert ask(svc, reads=True, until="2026-12-06")["matched"] == 8
    assert ask(svc, by="year", until="2026-12-06")["counts"].keys() == {"2026"}


@pytest.mark.parametrize("args,found", [({"since": "2026-12"}, 3), ({"until": "2026-11"}, 2), ({"since": "2026-12-06", "until": "2026-12-06"}, 2), ({"failed_only": True}, 2), ({"contains": "swift"}, 1),
                                        ({"action": "preset_load_start"}, 3), ({"action": "node_status"}, 4), ({"action": "preset_load"}, 0)])
def test_the_history_is_narrowed(svc, args, found):
    assert ask(svc, **{"until": "2026-12-06", **args})["matched"] == found


def test_only_the_newest_rows_come_back_and_wrong_questions_are_refused(svc):
    out = ask(svc, limit=1, until="2026-12-06")
    assert out["matched"] == 5 and [r["action"] for r in out["rows"]] == ["node_shutdown"]
    for bad in ({"by": "week"}, {"since": "yesterday"}, {"until": "12/2026"}):
        with pytest.raises(BadArguments):
            ask(svc, **bad)


def test_the_archive_is_listed_with_its_period(svc):
    out = svc.dispatch("archive_list", {}, "test")
    (f,) = out["files"]
    assert f["read"] is True
    (svc.config.archive_dir / "benchmarks.jsonl.bak-1").write_text("{}\n")
    assert [x["read"] for x in svc.dispatch("archive_list", {}, "test")["files"]] == [True, False]
    assert f["file"] == "audit-0001-2026-11-30.jsonl" and f["from"].startswith("2026-11-18") and f["to"].startswith("2026-11-18") and out["total_bytes"] == f["size_bytes"] and out["set_aside"] == []


def test_a_file_is_given_up_only_with_an_answer_and_it_is_moved_not_deleted(svc):
    name = "audit-0001-2026-11-30.jsonl"
    for args in ({"file": name}, {"file": name, "agreed": " "}):
        with pytest.raises(BadArguments):
            svc.dispatch("archive_trash", args, "test")
    text = (svc.config.archive_dir / name).read_text()
    out = svc.dispatch("archive_trash", {"file": name, "agreed": "si, novembre si puo' togliere"}, "test")
    aside = svc.config.archive_dir / "_to_delete" / name
    assert out["moved_to"] == str(aside) and aside.read_text() == text
    assert svc.audit.tail(1)[0]["args"]["agreed"].startswith("si, novembre") and "2026-11" not in ask(svc)["counts"]
    listed = svc.dispatch("archive_list", {}, "test")
    assert listed["files"] == [] and [f["file"] for f in listed["set_aside"]] == [name]
    assert archive(svc.audit.path, svc.config.archive_dir).name.startswith("audit-0002-")      # the number is not used again: the first one can come back


@pytest.mark.parametrize("name", ["", "..", "../config.yaml", "_to_delete", "/etc/passwd", "nope.jsonl", "link"])
def test_nothing_outside_the_archive_can_be_moved(svc, name):
    (svc.config.archive_dir / "_to_delete").mkdir()
    (svc.config.archive_dir / "link").symlink_to(svc.config.archive_dir / "audit-0001-2026-11-30.jsonl")
    with pytest.raises(BadArguments, match="not a file of the archive"):
        svc.dispatch("archive_trash", {"file": name, "agreed": "yes"}, "test")


def test_a_read_only_node_moves_nothing(make_service):
    with pytest.raises(PermissionDenied):
        make_service(mode="read_only").dispatch("archive_trash", {"file": "x", "agreed": "yes"}, "test")
