import json

import pytest

from ainode.service import BadArguments, BusyError, PermissionDenied, UnknownJobError

from ainode.gpubackends import ROCM_QUERY
from conftest import FakeExecutor, ok
from ainode.executor import CommandResult

VRAM = "GPU[0]\t\t: VRAM Total Memory (B): 17163091968\nGPU[0]\t\t: VRAM Total Used Memory (B): 1073741824\n"
SENSORS = "fan1:  0 RPM\nedge:  +45.0°C\n"


def docker_ok(extra=None):
    table = {("docker", "version", "--format", "{{.Server.Version}}"): ok(("docker",), "27.0\n")}
    table.update(extra or {})
    return table


def test_node_status_reports_containers_vram_sensors_and_alarms(make_service):
    names = ("docker", "ps", "-a", "--filter", "name=^ainode-", "--format", "{{.Names}}")
    inspect = ("docker", "inspect", "--format", "{{.Name}}|{{.State.Status}}|{{range .HostConfig.Devices}}{{.PathOnHost}} {{end}}", "ainode-example-model")
    ex = FakeExecutor(docker_ok({names: ok(names, "ainode-example-model\n"),
                                 inspect: ok(inspect, "/ainode-example-model|running|/dev/kfd /dev/dri/renderD128 \n"),
                                 tuple(ROCM_QUERY): ok(("rocm-smi",), VRAM),
                                 ("sensors",): ok(("sensors",), SENSORS)}))
    st = make_service(ex).dispatch("node_status", {}, "test")
    assert st["containers"] == [{"name": "ainode-example-model", "preset": "example-model", "state": "running", "gpus": ["0"], "port": 8084}]
    assert st["vram"] == {"0": {"total_mb": 16368, "used_mb": 1024}}
    assert st["sensors"]["alarms"] == ["fan1 is at 0 RPM"]


def test_node_status_without_docker_or_gpu_tools(make_service):
    st = make_service(FakeExecutor()).dispatch("node_status", {}, "test")
    assert st["docker_available"] is False and st["containers"] == [] and st["vram"] is None and st["sensors"] is None


def test_read_only_listings(make_service):
    row = json.dumps({"Names": "x", "Image": "i", "Status": "Up", "Ports": "80/tcp", "Extra": "dropped"})
    mine = json.dumps({"Names": "ainode-example-model", "Image": "llama", "Status": "Up", "Ports": "8084/tcp"})
    ex = FakeExecutor({("docker", "ps", "-a", "--format", "{{json .}}"): ok(("d",), row + "\n" + mine + "\n"),
                       ("ss", "-ltn"): ok(("ss",), "LISTEN 0 4096 127.0.0.1:8700\n"),
                       ("ps", "-eo", "pid,pcpu,pmem,etime,comm", "--sort=-pcpu"): ok(("ps",), "\n".join(str(i) for i in range(30)))})
    svc = make_service(ex)
    assert svc.dispatch("node_containers", {}, "t") == [
        {"Names": "x", "Image": "i", "Status": "Up", "Ports": "80/tcp", "node": False},
        {"Names": "ainode-example-model", "Image": "llama", "Status": "Up", "Ports": "8084/tcp", "node": True}]    # node = managed by this node
    assert "8700" in svc.dispatch("node_ports", {}, "t")["output"]
    assert len(svc.dispatch("node_processes", {}, "t")["output"].splitlines()) == 16
    assert svc.dispatch("node_gpu", {}, "t")["available"] is False


def test_shutdown_stops_the_containers_first(make_service):
    names = ("docker", "ps", "--filter", "name=^ainode-", "--format", "{{.Names}}")
    inspect = ("docker", "inspect", "--format", "{{.Name}}|{{.State.Status}}|{{range .HostConfig.Devices}}{{.PathOnHost}} {{end}}", "ainode-example-model")
    shutdown = ("sudo", "-n", "/usr/sbin/shutdown", "-h", "+1", "Shutdown-requested-by-ainode")
    ex = FakeExecutor({names: ok(names, "ainode-example-model\n"), inspect: ok(inspect, "/ainode-example-model|running|\n"),
                       ("docker", "rm", "-f", "ainode-example-model"): ok(("d",)), shutdown: ok(shutdown, "scheduled")})
    res = make_service(ex).dispatch("node_shutdown", {}, "t")
    assert res["stopped"] == ["ainode-example-model"] and ex.calls[-1] == shutdown
    assert ex.calls.index(("docker", "rm", "-f", "ainode-example-model")) < ex.calls.index(shutdown)


def test_load_job_end_to_end_and_audit(make_service):
    def handler(argv):
        if argv[:2] == ("docker", "run"):
            return ok(argv, "id")
        if argv[:2] in (("docker", "rm"), ("docker", "ps")):
            return ok(argv)
        return None
    svc = make_service(FakeExecutor(handler=handler))
    started = svc.dispatch("preset_load_start", {"preset": "example-model", "gpu": "0"}, "mcp")
    done = svc.dispatch("job_result", {"job_id": started["job_id"], "wait": 10}, "mcp")
    assert done["state"] == "done" and done["result"]["ready"] is True and done["result"]["port"] == 8084
    assert any(e["source"] == "job" and e["action"].startswith("preset_load_start.") and e["ok"] for e in svc.audit.tail(20))


def test_failed_load_job_reports_the_reason(make_service):
    def handler(argv):
        if argv[:2] == ("docker", "run"):
            return CommandResult(argv, 125, "", "no space left on device")
        return ok(argv) if argv[:2] in (("docker", "rm"), ("docker", "ps")) else None
    svc = make_service(FakeExecutor(handler=handler))
    jid = svc.dispatch("preset_load_start", {"preset": "example-model", "gpu": "1"}, "mcp")["job_id"]
    res = svc.dispatch("job_result", {"job_id": jid, "wait": 10}, "mcp")
    assert res["state"] == "failed" and "no space left" in res["error"]


def test_bad_load_requests_fail_at_once_without_a_job(make_service):
    svc = make_service(FakeExecutor())
    for args in ({"preset": "nope", "gpu": "0"}, {"preset": "example-model", "gpu": "9"}, {"preset": "example-model", "gpu": "0", "context": 999999}):
        with pytest.raises(BadArguments):
            svc.dispatch("preset_load_start", args, "t")


def test_second_load_while_one_runs_is_refused(make_service):
    svc = make_service(FakeExecutor())
    assert svc.launcher._lock.acquire(blocking=False)
    try:
        with pytest.raises(BusyError):
            svc.dispatch("preset_load_start", {"preset": "example-model", "gpu": "0"}, "t")
        with pytest.raises(BusyError):
            svc.dispatch("preset_stop", {"preset": "example-model"}, "t")
    finally:
        svc.launcher._lock.release()


def test_unknown_job(make_service):
    with pytest.raises(UnknownJobError):
        make_service().dispatch("job_result", {"job_id": "nope"}, "t")


def test_load_and_stop_are_refused_in_read_only_mode(make_service):
    ex = FakeExecutor()
    svc = make_service(ex, mode="read_only")
    for name, args in (("preset_load_start", {"preset": "example-model", "gpu": "0"}), ("preset_stop", {"preset": "example-model"})):
        with pytest.raises(PermissionDenied):
            svc.dispatch(name, args, "t")
    assert ex.calls == []
