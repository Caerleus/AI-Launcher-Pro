"""A model started for a GPU that runs on the CPU: caught by its log and by a speed far below its usual one."""
from __future__ import annotations

from ainode.fallback import SpeedBaseline, gpu_use_from_log, on_cpu_warning
from conftest import FakeExecutor, ok

LOG_GOOD = "load_tensors: offloaded 33/33 layers to GPU\n"
LOG_CPU = "load_tensors: offloaded 0/33 layers to GPU\n"


def test_log_parsing():
    assert gpu_use_from_log(LOG_GOOD) == {"offloaded": 33, "total": 33}
    assert gpu_use_from_log("a\noffloaded 12/33 layers to GPU\nlater offloaded 0/33 layers to GPU") == {"offloaded": 0, "total": 33}
    assert gpu_use_from_log("warning: no usable GPU found, --gpu-layers option will be ignored") == {"no_gpu": True}
    assert gpu_use_from_log("still loading...") is None


def test_only_zero_layers_or_no_gpu_warns():
    assert on_cpu_warning("m", {"offloaded": 33, "total": 33}) is None
    assert on_cpu_warning("m", {"offloaded": 12, "total": 33}) is None          # a partial offload can be deliberate
    assert "0 of 33 layers" in on_cpu_warning("m", {"offloaded": 0, "total": 33})
    assert "no usable GPU" in on_cpu_warning("m", {"no_gpu": True})
    assert on_cpu_warning("m", None) is None


def test_slow_needs_history_and_a_big_drop():
    b = SpeedBaseline()
    for _ in range(10):
        b.record("m", 40.0)
    assert b.slow("m") is None                                                  # not enough history yet
    for _ in range(6):
        b.record("m", 41.0)
    assert b.slow("m") is None                                                  # normal
    for _ in range(3):
        b.record("m", 8.0)
    assert b.slow("m") == (8.0, 40.0)
    b.forget("m")
    assert b.slow("m") is None
    b.record("m", None); b.record("m", 0)
    assert b.slow("m") is None


def running(log):
    def handler(argv):
        if argv[:2] == ("docker", "ps"):
            return ok(argv, "ainode-example-model\n")
        if argv[:2] == ("docker", "inspect"):
            return ok(argv, "/ainode-example-model|running|/dev/dri/card1 /dev/dri/renderD128 \n")
        if argv[:2] == ("docker", "logs"):
            handler.log_reads += 1
            return ok(argv, log)
    handler.log_reads = 0
    return FakeExecutor(handler=handler), handler


def test_status_warns_when_the_log_says_cpu_and_reads_the_log_once(make_service):
    ex, h = running(LOG_CPU)
    svc = make_service(executor=ex)
    w1 = svc.dispatch("node_status", {}, "test")["warnings"]
    w2 = svc.dispatch("node_status", {}, "test")["warnings"]
    assert any("0 of 33 layers" in w for w in w1) and w1 == w2 and h.log_reads == 1


def test_status_is_quiet_when_the_model_is_on_the_gpu(make_service):
    ex, _ = running(LOG_GOOD)
    svc = make_service(executor=ex)
    assert not any("CPU" in w for w in svc.dispatch("node_status", {}, "test")["warnings"])


def test_status_warns_about_a_slow_model(make_service):
    ex, _ = running(LOG_GOOD)
    svc = make_service(executor=ex)
    for v in [40.0] * 14 + [7.0] * 3:
        svc._speed_baseline.record("example-model", v)
    assert any("7.0 tokens/s, far below its usual 40.0" in w for w in svc.dispatch("node_status", {}, "test")["warnings"])


def test_log_not_ready_is_asked_again_later(make_service):
    ex, h = running("starting...\n")
    svc = make_service(executor=ex)
    svc.dispatch("node_status", {}, "test"); svc.dispatch("node_status", {}, "test")
    assert h.log_reads == 2
