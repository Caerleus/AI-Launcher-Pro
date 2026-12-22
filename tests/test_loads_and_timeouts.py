"""Loads that fail leave nothing behind, a model that outlives the node keeps its port, a timeout stops the work and keeps its output, and no speed test is forgotten."""
import os
import time

import pytest

from ainode.benchmark import Results
from ainode.executor import CommandResult, SubprocessExecutor
from ainode.launcher import LaunchError
from ainode.service import ActionFailed, PermissionDenied

from conftest import FakeExecutor, ok

posix = pytest.mark.skipif(os.name == "nt", reason="process groups")


# ── speed tests ───────────────────────────────────────────────────────────────────────────────────
def test_every_speed_test_is_kept_and_read_back_from_the_archive(tmp_path):
    r = Results(tmp_path / "benchmarks.jsonl", max_rows=10, archive_dir=tmp_path / "_archive")
    for i in range(35):
        r.add({"preset": f"p{i}"})
    assert [x["preset"] for x in r.read()] == [f"p{i}" for i in range(35)]
    assert len(list((tmp_path / "_archive").iterdir())) == 3 and len(r.path.read_text().splitlines()) == 5
    big = Results(tmp_path / "one.jsonl")
    for i in range(600):
        big.add({"preset": f"p{i}"})
    assert len(big.read()) == 600                                          # it used to forget all but the last 500


def test_starting_a_test_already_made_says_so(make_service):
    def docker(argv):
        if argv[:2] == ("docker", "ps"):
            return ok(argv, "ainode-example-model\n")
        return ok(argv, "/ainode-example-model|running||\n") if argv[:2] == ("docker", "inspect") else None
    svc = make_service(FakeExecutor(handler=docker), http_reader=lambda *a: None, http_poster=lambda *a: None)
    start = lambda: (r := svc.dispatch("node_benchmark_start", {"preset": "example-model"}, "t"), svc.dispatch("job_result", {"job_id": r["job_id"], "wait": 10}, "t"))[0]      # noqa: E731
    assert start()["earlier"] is None
    svc.benchmarks.add({"preset": "example-model", "gpus": [], "requested_prompt_tokens": 512, "requested_generate_tokens": 128, "generation_tps": 42.0})
    assert start()["earlier"]["generation_tps"] == 42.0
    assert svc.dispatch("benchmark_results", {}, "t")["total"] == 1


# ── a model that outlived the node ───────────────────────────────────────────────────────────────
def orphan(argv):
    if argv[:2] == ("docker", "ps"):
        return ok(argv, "ainode-adhoc-old\n")
    if argv[:2] == ("docker", "inspect") and "PortBindings" in argv[3]:
        return ok(argv, "/ainode-adhoc-old|running|/dev/kfd /dev/dri/renderD128 |8200\n")
    return None


def test_a_model_without_a_preset_still_has_its_port(make_service):
    svc = make_service(FakeExecutor(handler=orphan))
    (c,) = svc.launcher.containers()
    assert (c.preset, c.port, c.state) == ("adhoc-old", 8200, "running")


# ── failed loads ─────────────────────────────────────────────────────────────────────────────────
def test_a_container_that_could_not_start_is_removed(make_service):
    name = "ainode-example-model"
    ex = FakeExecutor(handler=lambda argv: CommandResult(argv, 125, "", "port is already allocated") if argv[:2] == ("docker", "run") else None)
    svc = make_service(ex)
    with pytest.raises(LaunchError, match="already allocated"):
        svc.launcher.load(svc.launcher.plan("example-model", "0"))
    run = next(i for i, c in enumerate(ex.calls) if c[:2] == ("docker", "run"))
    assert ("docker", "rm", "-f", name) in ex.calls[run + 1:]


def test_a_refused_profile_leaves_no_preset_behind(make_service, monkeypatch):
    svc = make_service()
    svc.dispatch("profile_save", {"id": "two", "description": "d", "steps": [{"preset": "example-model", "gpu": "0"}]}, "t")
    step = svc.profiles["two"].steps[0]
    free = step.model_copy(update={"preset": None, "file": "a.gguf", "image": "x"})
    svc.profiles["two"] = svc.profiles["two"].model_copy(update={"steps": [free, free]})
    known, n = set(svc.presets), iter([1, 2])

    def prepare(*a, **k):
        if next(n) == 2:
            raise PermissionDenied("image not allowed")
        preset = svc.presets["example-model"].model_copy(update={"id": "adhoc-a"})
        return {"errors": [], "_preset": preset, "_plan": None, "context_fit": False, "architecture": None}
    monkeypatch.setattr(svc, "_adhoc_prepare", prepare)
    with pytest.raises(PermissionDenied):
        svc.dispatch("profile_load_start", {"profile": "two"}, "t")
    assert set(svc.presets) == known


@pytest.mark.parametrize("action,extra,why", [("node_shutdown", {}, "password"), ("node_suspend", {"suspend_enabled": True}, "nothing was stopped")])
def test_the_models_are_not_stopped_when_sudo_refuses(make_service, action, extra, why):
    def handler(argv):
        if argv[0] == "sudo":
            return CommandResult(argv, 1, "", "sudo: a password is required")
        if argv[:2] == ("docker", "inspect"):
            return ok(argv, "/ainode-example-model|running||\n")
        return ok(argv, "ainode-example-model\n") if argv[:2] == ("docker", "ps") else None
    ex = FakeExecutor(handler=handler)
    svc = make_service(ex, **extra)
    with pytest.raises(ActionFailed, match=why):
        svc.dispatch(action, {}, "t")
    assert not any(c[:2] == ("docker", "rm") for c in ex.calls)


# ── timeouts ─────────────────────────────────────────────────────────────────────────────────────
@posix
def test_a_timeout_stops_the_children_too_and_keeps_what_was_printed(tmp_path):
    late = tmp_path / "late"
    began = time.monotonic()
    r = SubprocessExecutor().run(["bash", "-c", f"echo first; echo why >&2; (sleep 2; touch {late}) & wait"], timeout=0.7)
    assert r.returncode == 124 and r.stdout == "first\n" and r.stderr == "why\ntimed out after 0.7s" and time.monotonic() - began < 2
    time.sleep(2)
    assert not late.exists()


@posix
def test_a_program_left_in_the_background_is_not_stopped(tmp_path):
    done = tmp_path / "done"
    quick = SubprocessExecutor().run(["bash", "-c", f"(sleep 0.5; touch {done}) > /dev/null 2>&1 & echo started"], timeout=5)
    assert quick.stdout == "started\n" and quick.returncode == 0
    held = SubprocessExecutor().run(["bash", "-c", f"(sleep 1; touch {done}2) & echo started"], timeout=0.5)
    assert held.returncode == 0 and held.stdout == "started\n" and "in the background" in held.stderr
    time.sleep(1)
    assert done.exists() and (tmp_path / "done2").exists()


@posix
def test_text_is_decoded_as_before():
    r = SubprocessExecutor().run(["printf", r"a\r\nb\xff"])
    assert r.stdout == "a\nb\ufffd" and r.ok
