import socket

from ainode.cli import run_doctor
from ainode.executor import CommandResult

from conftest import FakeExecutor, write_config


def status(checks):
    return {c.name: c.status for c in checks}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_healthy_node(tmp_path):
    argv = ("docker", "version", "--format", "{{.Server.Version}}")
    path = write_config(tmp_path, port=free_port())
    st = status(run_doctor(str(path), FakeExecutor({argv: CommandResult(argv, 0, "27.0\n", "")})))
    assert st["python modules"] == st["config"] == st["listen address"] == st["presets"] == st["docker"] == "ok"
    assert st["token"] == "warn"            # no token configured in this config


def test_bad_address_fails_the_check(tmp_path):
    st = status(run_doctor(str(write_config(tmp_path, bind="0.0.0.0")), FakeExecutor()))
    assert st["config"] == "fail"


def test_port_in_use_is_reported(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        st = status(run_doctor(str(write_config(tmp_path, port=s.getsockname()[1])), FakeExecutor()))
    assert st["listen address"] == "fail"


def test_missing_docker_is_only_a_warning(tmp_path):
    st = status(run_doctor(str(write_config(tmp_path, port=free_port())), FakeExecutor()))
    assert st["docker"] == "warn"
