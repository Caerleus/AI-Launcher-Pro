"""A command preset: a server the owner starts and stops with commands, handled by the node like a model (cards freed, health waited for, listed, stopped)."""
import pytest
import yaml

from ainode import launcher as launcher_mod
from ainode.launcher import BadRequest, LaunchError
from ainode.presets import Preset

from conftest import CommandResult, FakeDocker, add_profile, ok

START, STOP = "/opt/srv/start.sh", "/opt/srv/stop.sh"


def add_command(tmp_path, pid="cmd-model", port=8100, gpus=("0,1",), **command):
    spec = {"start": [START, "--fast"], "stop": [STOP], **command}
    data = {"id": pid, "description": "a server started by a command", "port": port, "gpus": {g: {} for g in gpus}, "command": spec}
    (tmp_path / "presets").mkdir(exist_ok=True)
    (tmp_path / "presets" / f"{pid}.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")


class World:
    """A docker plus a command server whose state the start / stop commands flip; the health answer follows that state."""

    def __init__(self, monkeypatch, start_works=True):
        self.docker = FakeDocker()
        self.up = False
        self.start_works = start_works
        self.docker.handler = self.handle
        monkeypatch.setattr(launcher_mod, "http_get", lambda host, port, path, timeout=3.0: (200, "{}") if self.up and port == 8100 else None)

    def handle(self, argv):
        if argv[-1] == STOP or argv[-2:] == [STOP]:
            self.up = False
            return ok(argv)
        if START in argv:
            self.up = self.start_works
            return ok(argv)
        return self.docker.docker(argv)

    @property
    def calls(self):
        return self.docker.calls


def make(make_service, tmp_path, monkeypatch, **kw):
    add_command(tmp_path, **kw.pop("command", {}))
    world = World(monkeypatch, **kw)
    svc = make_service(world.docker, health_interval_seconds=1)
    return world, svc, svc.launcher


# ── the file ──────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("extra,why", [
    ({"file": "a.gguf"}, "does not take file"),
    ({"image": "llama:test"}, "does not take image"),
    ({"context": 4096}, "does not take context"),
    ({"args": ["-np", "2"]}, "does not take args"),
    ({"gpus": {}}, "must list the cards"),
    ({"gpus": {"cpu": {}}}, "must list the cards"),
    ({"command": {"start": ["start.sh"], "stop": ["/a"]}}, "absolute path"),
    ({"command": {"start": ["/a"], "stop": ["/b"], "workdir": "/x/../y"}}, "without '..'"),
])
def test_a_command_preset_is_checked(extra, why):
    data = {"id": "c", "port": 8100, "gpus": {"1,2": {}}, "command": {"start": ["/a"], "stop": ["/b"]}, **extra}
    with pytest.raises(ValueError, match=why):
        Preset.model_validate(data)


def test_a_model_preset_still_needs_its_file_folders_and_context():
    with pytest.raises(ValueError, match="needs file, folders and context"):
        Preset.model_validate({"id": "m", "port": 8100, "image": "x"})


# ── planning and loading ──────────────────────────────────────────────────────────────────────────
def test_the_plan_runs_the_start_command_in_its_folder_with_its_variables(make_service, tmp_path, monkeypatch):
    _, _, launcher = make(make_service, tmp_path, monkeypatch, command={"workdir": "/srv/x", "env": {"HIP_VISIBLE_DEVICES": "1,2"}})
    plan = launcher.plan("cmd-model", "0,1")
    assert plan.argv == ("env", "-C", "/srv/x", "HIP_VISIBLE_DEVICES=1,2", START, "--fast") and plan.cards == ("0", "1") and plan.context == 0


def test_a_context_is_refused_and_so_is_a_card_set_the_preset_does_not_list(make_service, tmp_path, monkeypatch):
    _, _, launcher = make(make_service, tmp_path, monkeypatch)
    with pytest.raises(BadRequest, match="no context"):
        launcher.plan("cmd-model", "0,1", 4096)
    with pytest.raises(BadRequest, match="does not allow gpu"):
        launcher.plan("cmd-model", "0")


def test_load_frees_the_cards_starts_the_command_and_waits_for_health(make_service, tmp_path, monkeypatch):
    world, svc, launcher = make(make_service, tmp_path, monkeypatch)
    world.docker.running["ainode-example-model"] = "/dev/dri/card1 /dev/dri/renderD128 "
    result = launcher.load(launcher.plan("cmd-model", "0,1"))
    assert result["ready"] is True and result["command"] is True and result["stopped"] == ["ainode-example-model"] and result["port"] == 8100
    assert ("docker", "rm", "-f", "ainode-example-model") in world.calls
    assert (START, "--fast") == world.calls[-1][-2:] and "docker" not in world.calls[-1]
    assert [c.preset for c in launcher.containers(running_only=True)] == ["cmd-model"]
    assert launcher.containers()[0].gpus == ("0", "1") and launcher.containers()[0].port == 8100


def test_a_server_that_never_answers_is_stopped_not_left_half_started(make_service, tmp_path, monkeypatch):
    world, _, launcher = make(make_service, tmp_path, monkeypatch, start_works=False, command={"log": "/var/log/srv.log"})
    with pytest.raises(LaunchError, match="(?s)was not ready.*/var/log/srv.log"):
        launcher.load(launcher.plan("cmd-model", "0,1"))
    assert world.calls[-1] == (STOP,)


def test_a_command_that_fails_to_start_says_why(make_service, tmp_path, monkeypatch):
    world, _, launcher = make(make_service, tmp_path, monkeypatch)
    from ainode.executor import CommandResult
    inner = world.docker.handler
    world.docker.handler = lambda a: CommandResult(tuple(a), 3, "", "no venv") if START in a else inner(a)
    with pytest.raises(LaunchError, match="could not start cmd-model: no venv"):
        launcher.load(launcher.plan("cmd-model", "0,1"))
    world.docker.handler = lambda a: CommandResult(tuple(a), 1, "ERROR: the card is busy\n", "curl: (7) refused\n") if START in a else inner(a)
    with pytest.raises(LaunchError, match="(?s)ERROR: the card is busy.*curl: .7. refused"):
        launcher.load(launcher.plan("cmd-model", "0,1"))


# ── stopping ──────────────────────────────────────────────────────────────────────────────────────
def test_loading_a_model_on_its_cards_runs_the_stop_command_not_docker_rm(make_service, tmp_path, monkeypatch):
    world, _, launcher = make(make_service, tmp_path, monkeypatch)
    launcher.load(launcher.plan("cmd-model", "0,1"))
    result = launcher.load(launcher.plan("example-model", "0"))
    assert result["stopped"] == ["ainode-cmd-model"] and (STOP,) in world.calls and ("docker", "rm", "-f", "ainode-cmd-model") not in world.calls
    assert world.up is False


def test_preset_stop_and_profile_stop_run_the_stop_command(make_service, tmp_path, monkeypatch):
    world, _, launcher = make(make_service, tmp_path, monkeypatch)
    launcher.load(launcher.plan("cmd-model", "0,1"))
    assert launcher.stop("cmd-model") == {"stopped": "ainode-cmd-model"} and world.up is False
    launcher.load(launcher.plan("cmd-model", "0,1"))
    assert launcher.stop_names(["ainode-cmd-model"])["stopped"] == ["ainode-cmd-model"] and world.up is False


def test_a_copy_already_running_is_replaced(make_service, tmp_path, monkeypatch):
    world, _, launcher = make(make_service, tmp_path, monkeypatch)
    launcher.load(launcher.plan("cmd-model", "0,1"))
    n = len(world.calls)
    launcher.load(launcher.plan("cmd-model", "0,1"))
    after = [c for c in world.calls[n:] if c[0] in (START, STOP) or START in c]
    assert after[0] == (STOP,)


def test_its_log_is_the_file_it_names(make_service, tmp_path, monkeypatch):
    world, _, launcher = make(make_service, tmp_path, monkeypatch, command={"log": "/var/log/srv.log"})
    inner = world.docker.handler
    world.docker.handler = lambda a: ok(a, "line one\nline two") if a[0] == "tail" else inner(a)
    assert launcher.logs("cmd-model", 5)["log"] == "line one\nline two" and ("tail", "-n", "5", "/var/log/srv.log") in world.calls


# ── what the node shows ───────────────────────────────────────────────────────────────────────────
def test_preset_list_and_preview_say_it_is_a_command(make_service, tmp_path, monkeypatch):
    _, svc, _ = make(make_service, tmp_path, monkeypatch)
    row = next(p for p in svc.preset_list() if p["id"] == "cmd-model")
    assert row["kind"] == "command" and row["gpus"] == ["0,1"]
    prev = svc.preset_preview("cmd-model", "0,1")
    assert prev["kind"] == "command" and prev["command"] == f"{START} --fast" and prev["stop"] == STOP and prev["health_path"] == "/v1/models"


def test_a_profile_can_hold_a_command_step_but_no_context(make_service, tmp_path, monkeypatch):
    add_command(tmp_path)
    add_profile(tmp_path, "srv", [{"preset": "cmd-model", "gpu": "0,1"}])
    svc = make_service(World(monkeypatch).docker)
    assert not [p for p in svc.profile_list() if p["id"] == "srv"][0].get("problems")
    add_profile(tmp_path, "bad", [{"preset": "cmd-model", "gpu": "0,1", "context": 4096}])
    with pytest.raises(Exception, match="no context"):
        make_service(World(monkeypatch).docker)


def test_the_models_scan_and_doctor_skip_a_command_preset(make_service, tmp_path, monkeypatch):
    _, svc, _ = make(make_service, tmp_path, monkeypatch)
    assert svc.node_models()["missing"] == []


# ── a server on another address of the machine (docker's bridge) ──────────────────────────────────
def test_a_server_that_listens_on_another_address_is_found_there(make_service, tmp_path, monkeypatch):
    world, svc, launcher = make(make_service, tmp_path, monkeypatch, command={"host": "172.17.0.1"})
    asked = []
    monkeypatch.setattr(launcher_mod, "http_get", lambda host, port, path, timeout=3.0: asked.append(host) or ((200, "{}") if world.up and host == "172.17.0.1" else None))
    svc._http_get = lambda host, port, path, timeout=3.0: asked.append(host)
    assert launcher.load(launcher.plan("cmd-model", "0,1"))["address"] == "172.17.0.1"
    assert [m["preset"] for m in svc._read_models()] == ["cmd-model"] and set(asked) == {"172.17.0.1"}
    assert launcher.host_of("another") == launcher.host_of(None) == launcher._probe_host() != "172.17.0.1"


@pytest.mark.parametrize("host", ["8.8.8.8", "0.0.0.0", "example.com", "172.17.0.1/16", ""])
def test_the_address_of_a_command_is_one_of_the_private_network(host):
    with pytest.raises(ValueError, match="private IPv4"):
        Preset(id="x", port=8100, gpus={"0": {}}, command={"start": ["/a"], "stop": ["/b"], "host": host})


def test_a_start_cut_off_by_the_timeout_leaves_nothing_behind(make_service, tmp_path, monkeypatch):
    world, _, launcher = make(make_service, tmp_path, monkeypatch, command={"timeout_seconds": 400})
    inner, limits = world.docker.handler, []

    def handler(argv):
        r = inner(argv)
        return CommandResult(argv, 124, "", "timed out") if START in argv else r
    world.docker.handler = handler
    run = world.docker.run
    world.docker.run = lambda argv, timeout=30.0: (limits.append(timeout) if START in argv else None) or run(argv, timeout)
    with pytest.raises(LaunchError, match="timed out"):
        launcher.load(launcher.plan("cmd-model", "0,1"))
    assert world.up is False and world.calls[-1] == (STOP,) and limits == [400]
