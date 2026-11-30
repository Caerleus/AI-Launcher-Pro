"""Inference numbers, history curves, logs and the --metrics launch flag."""
from __future__ import annotations

import json

import pytest

from ainode.config import ConfigError, load_config
from ainode.executor import CommandResult
from ainode.history import History, Sampler
from ainode.inference import parse_metrics, parse_slots, rates
from conftest import FakeExecutor, ok, write_config

METRICS = """# HELP llamacpp:prompt_tokens_total x
llamacpp:prompt_tokens_total 1000
llamacpp:prompt_seconds_total 10
llamacpp:tokens_predicted_total 500
llamacpp:tokens_predicted_seconds_total 20
llamacpp:predicted_tokens_seconds 25.5
llamacpp:requests_processing 1
llamacpp:kv_cache_usage_ratio 0.25
other_metric 7
"""
SLOTS = json.dumps([{"id": 0, "n_ctx": 8192, "is_processing": True}, {"id": 1, "n_ctx": 8192, "is_processing": False}])


def test_parse_metrics_keeps_only_the_wanted_numbers():
    m = parse_metrics(METRICS)
    assert m["generated_tokens"] == 500 and m["kv_cache_ratio"] == 0.25 and "other_metric" not in m
    assert parse_metrics("garbage") == {}


def test_parse_slots():
    assert parse_slots(SLOTS) == {"total": 2, "busy": 1, "context": 8192}
    assert parse_slots("not json") is None and parse_slots('{"a": 1}') is None


def test_rates_use_the_working_seconds_and_hide_idle_kinds():
    before = {"generated_tokens": 100, "generated_seconds": 4, "prompt_tokens": 50, "prompt_seconds": 1}
    now = {"generated_tokens": 300, "generated_seconds": 8, "prompt_tokens": 50, "prompt_seconds": 1}
    assert rates(before, now) == {"prompt_tps": None, "generated_tps": 50.0}
    assert rates(None, now) == {"prompt_tps": None, "generated_tps": None}
    assert rates(now, before)["generated_tps"] is None            # counters went back: the server restarted


def running(executor_extra=None):
    def handler(argv):
        if argv[:2] == ("docker", "ps"):
            return ok(argv, "ainode-example-model\n")
        if argv[:2] == ("docker", "inspect"):
            return ok(argv, "/ainode-example-model|running|/dev/dri/card1 /dev/dri/renderD128 \n")
        return executor_extra(argv) if executor_extra else None
    return FakeExecutor(handler=handler)


def reader(metrics=(200, METRICS)):
    answers = {"/health": (200, "{}"), "/slots": (200, SLOTS), "/metrics": metrics}
    return lambda host, port, path, timeout=3.0: answers.get(path)


def test_node_inference_reports_slots_and_metrics(make_service):
    svc = make_service(executor=running(), http_reader=reader())
    m = svc.dispatch("node_inference", {}, "test")["models"][0]
    assert m["preset"] == "example-model" and m["healthy"] and m["slots"]["busy"] == 1
    assert m["metrics"]["generated_tokens"] == 500 and "note" not in m


def test_node_inference_explains_missing_metrics(make_service):
    svc = make_service(executor=running(), http_reader=reader(metrics=(501, "")))
    m = svc.dispatch("node_inference", {}, "test")["models"][0]
    assert m["metrics"] is None and "--metrics" in m["note"]


def test_node_inference_survives_an_unreachable_model(make_service):
    svc = make_service(executor=running(), http_reader=lambda *a, **k: None)
    m = svc.dispatch("node_inference", {}, "test")["models"][0]
    assert m["healthy"] is False and m["slots"] is None and m["metrics"] is None


def test_sample_turns_counters_into_speed_and_history_serves_it(make_service):
    counters = [METRICS, METRICS.replace("tokens_predicted_total 500", "tokens_predicted_total 700").replace("predicted_seconds_total 20", "predicted_seconds_total 24")]
    calls = iter(counters)
    answers = {"/health": (200, "{}"), "/slots": (200, SLOTS)}
    state = {}

    def http(host, port, path, timeout=3.0):
        if path == "/metrics":
            state["m"] = state.get("m") or next(calls)
            return 200, state["m"]
        return answers.get(path)
    svc = make_service(executor=running(), http_reader=http)
    svc.history.record(svc.sample())
    state.clear()                                                 # next sample reads the second counter set
    svc.history.record(svc.sample())
    series = svc.dispatch("node_history", {"minutes": 5}, "test")
    assert series["enabled"] and len(series["t"]) == 2
    assert series["series"]["model:example-model.generated_tps"] == [None, 50.0]
    assert series["series"]["model:example-model.busy_slots"] == [1, 1]
    assert series["series"]["model:example-model.kv_pct"] == [25.0, 25.0]
    assert svc.dispatch("node_inference", {}, "test")["models"][0]["speed"]["generated_tps"] == 50.0


def test_history_drops_old_points_and_non_numbers():
    now = [1000.0]
    h = History(5, max_points=3, clock=lambda: now[0])
    for i in range(5):
        now[0] += 10
        h.record({"a": i, "bad": "x", "flag": True, "none": None})
    s = h.series(60)
    assert s["series"] == {"a": [2, 3, 4]} and s["interval"] == 5
    now[0] += 3600
    assert h.series(1)["t"] == []


def test_sampler_skips_a_failing_read():
    h = History(1)
    boom = {"n": 0}

    def read():
        boom["n"] += 1
        if boom["n"] == 1:
            raise RuntimeError("sensor gone")
        return {"x": 1}
    s = Sampler(read, h)
    s.step(); s.step()
    assert h.series(5)["series"] == {"x": [1]}


def test_history_can_be_disabled(make_service):
    svc = make_service(history_interval_seconds=0)
    assert svc.dispatch("node_history", {}, "test")["enabled"] is False


def test_config_validation(tmp_path):
    for bad in ({"history_interval_seconds": 2}, {"history_interval_seconds": 5000}, {"history_interval_seconds": "x"}, {"model_metrics": "yes"}):
        with pytest.raises(ConfigError):
            load_config(write_config(tmp_path, **bad))
    cfg = load_config(write_config(tmp_path, model_metrics=True, history_interval_seconds=0))
    assert cfg.model_metrics is True and cfg.history_interval_seconds == 0


def test_node_logs_linux_uses_fixed_sources(make_service):
    def handler(argv):
        if argv[0] == "journalctl":
            return ok(argv, "2026-11-11T10:00:00 host ainode[1]: started\n\n2026-11-11T10:00:01 host ainode[1]: ready\n")
    ex = FakeExecutor(handler=handler)
    svc = make_service(executor=ex)
    r = svc.dispatch("node_logs", {"source": "kernel", "lines": 5}, "test")
    assert r["lines"] == ["2026-11-11T10:00:00 host ainode[1]: started", "2026-11-11T10:00:01 host ainode[1]: ready"]
    assert ex.calls[-1] == ("journalctl", "-k", "-n", "5", "--no-pager", "-o", "short-iso")
    with pytest.raises(Exception, match="source must be one of"):
        svc.dispatch("node_logs", {"source": "/etc/shadow"}, "test")


def test_node_logs_clamps_lines_and_reports_failures(make_service):
    ex = FakeExecutor(handler=lambda a: CommandResult(a, 1, "", "Permission denied") if a[0] == "journalctl" else None)
    svc = make_service(executor=ex)
    r = svc.dispatch("node_logs", {"lines": 99999}, "test")
    assert "-n" in ex.calls[-1] and ex.calls[-1][ex.calls[-1].index("-n") + 1] == "300"
    assert r["lines"] == [] and "systemd-journal" in r["error"]


def test_node_logs_windows_reads_service_log_and_event_log(make_service, tmp_path):
    from ainode import winsys

    class Win:
        pass
    svc = make_service(executor=FakeExecutor(handler=lambda a: ok(a, "2026-11-11T10:00:00 [Error] Disk: bad block\n") if a[0] == "powershell.exe" else None))
    svc._win = Win()
    (svc.config.base_dir / "service.log").write_text("one\ntwo\nthree\n", encoding="utf-8")
    assert svc.dispatch("node_logs", {"source": "node", "lines": 2}, "test")["lines"] == ["two", "three"]
    r = svc.dispatch("node_logs", {"source": "system"}, "test")
    assert r["lines"] == ["2026-11-11T10:00:00 [Error] Disk: bad block"]
    assert svc.executor.calls[-1][:2] == tuple(winsys.POWERSHELL[:2]) and "LogName='System'" in svc.executor.calls[-1][-1]
    with pytest.raises(Exception, match="source must be one of"):
        svc.dispatch("node_logs", {"source": "kernel"}, "test")


def test_metrics_flag_is_opt_in(make_service):
    for on in (False, True):
        svc = make_service(model_metrics=on)
        argv = list(svc.launcher.plan("example-model", "0").argv)
        assert ("--metrics" in argv) is on
        if on:
            assert argv.index("--metrics") > argv.index("--parallel") and argv.index("--metrics") < argv.index("--temp")
