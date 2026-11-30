"""The models' own ports (llama-server has no authentication) and `/health` when the node is exposed (review follow-ups 1 and 2)."""
import pytest
from starlette.testclient import TestClient

from ainode.cli import main, run_doctor
from ainode.config import ConfigError, hash_token, is_private_address, load_config
from ainode.server import build_app

import ipaddress
import uvicorn

from conftest import PORT, FakeExecutor, ok, write_config

H = hash_token("t")


def cfg_of(tmp_path, **overrides):
    return load_config(write_config(tmp_path, **overrides))


def doctor(tmp_path, **overrides):
    return {c.name: c for c in run_doctor(str(write_config(tmp_path, **overrides)), FakeExecutor(), check_port=False)}


# network, bind, extra settings -> (the -p argument, where this node probes /health, doctor status for "model ports")
MATRIX = [
    # private network
    ("private", "172.16.2.20", {}, "172.16.2.20:8084:8080", "172.16.2.20", "ok"),                       # default: the node's own address
    ("private", "127.0.0.1", {}, "127.0.0.1:8084:8080", "127.0.0.1", "ok"),
    ("private", "172.16.2.20", {"model_bind": "127.0.0.1"}, "127.0.0.1:8084:8080", "127.0.0.1", "ok"),   # tighter, on purpose
    ("private", "172.16.2.20", {"model_bind": "10.0.0.5"}, "10.0.0.5:8084:8080", "10.0.0.5", "ok"),      # another private address
    ("private", "172.16.2.20", {"model_bind": "::1"}, "[::1]:8084:8080", "::1", "ok"),
    ("private", "172.16.2.20", {"model_bind": "fd00::5"}, "[fd00::5]:8084:8080", "fd00::5", "ok"),       # unique-local IPv6
    ("private", "172.16.2.20", {"publish": "all"}, "8084:8080", "127.0.0.1", "warn"),                    # the old script's behaviour: a warning only
    ("private", "172.16.2.20", {"model_bind": "0.0.0.0"}, "0.0.0.0:8084:8080", "127.0.0.1", "fail"),
    ("private", "172.16.2.20", {"model_bind": "::"}, "[::]:8084:8080", "::1", "fail"),
    ("private", "172.16.2.20", {"model_bind": "8.8.8.8"}, "8.8.8.8:8084:8080", "8.8.8.8", "fail"),
    ("private", "172.16.2.20", {"model_bind": "2001:db8::1"}, "[2001:db8::1]:8084:8080", "2001:db8::1", "fail"),
    # network: any (a token is mandatory)
    ("any", "93.184.216.34", {}, "127.0.0.1:8084:8080", "127.0.0.1", "ok"),                              # default: this machine only
    ("any", "0.0.0.0", {}, "127.0.0.1:8084:8080", "127.0.0.1", "ok"),
    ("any", "::", {}, "127.0.0.1:8084:8080", "127.0.0.1", "ok"),
    ("any", "0.0.0.0", {"model_bind": "127.0.0.1"}, "127.0.0.1:8084:8080", "127.0.0.1", "ok"),
    ("any", "0.0.0.0", {"model_bind": "::1"}, "[::1]:8084:8080", "::1", "ok"),
    ("any", "0.0.0.0", {"model_bind": "172.16.2.20"}, "172.16.2.20:8084:8080", "172.16.2.20", "ok"),   # a private address of a multi-homed machine
    ("any", "0.0.0.0", {"model_bind": "93.184.216.34"}, "93.184.216.34:8084:8080", "93.184.216.34", "fail"),
    ("any", "0.0.0.0", {"model_bind": "0.0.0.0"}, "0.0.0.0:8084:8080", "127.0.0.1", "fail"),
    ("any", "0.0.0.0", {"model_bind": "::"}, "[::]:8084:8080", "::1", "fail"),
    ("any", "0.0.0.0", {"model_bind": "2001:db8::1"}, "[2001:db8::1]:8084:8080", "2001:db8::1", "fail"),
]


@pytest.mark.parametrize("network,bind,extra,expected_publish,expected_probe,doctor_status", MATRIX,
                         ids=[f"{m[0]}-{m[1]}-{','.join(f'{k}={v}' for k, v in m[2].items()) or 'default'}" for m in MATRIX])
def test_publish_address_probe_address_and_doctor(tmp_path, make_service, network, bind, extra, expected_publish, expected_probe, doctor_status):
    token = {"token": "t"} if network == "any" else {}
    probed = []
    ex = FakeExecutor(handler=lambda argv: ok(argv, "") if argv[:2] in (("docker", "run"), ("docker", "rm"), ("docker", "ps")) else None)
    svc = make_service(ex, network=network, bind=bind, health=lambda host, port: probed.append(host) or True, **token, **extra)
    plan = svc.launcher.plan("example-model", "0")
    assert plan.argv[plan.argv.index("-p") + 1] == expected_publish                          # the fake docker saw exactly this
    result = svc.launcher.load(plan)
    assert probed == [expected_probe] and result["ready"] is True
    assert result["address"] == (str(svc.config.model_address) if svc.config.model_address else "all interfaces")
    check = doctor(tmp_path, network=network, bind=bind, **({"token_sha256": H} if network == "any" else {}), **extra)["model ports"]
    assert check.status == doctor_status, check.detail
    if doctor_status in ("fail", "warn"):
        assert "no authentication" in check.detail and "model_bind" in check.detail


def test_nothing_in_the_matrix_publishes_publicly_without_a_doctor_failure():
    """The rule in one line: whenever the -p address is not private or loopback, doctor says fail; `publish: all` (private network) only warns."""
    for network, bind, extra, publish, _, status in MATRIX:
        address = publish.rsplit(":8084:8080", 1)[0].strip("[]") if ":8084:8080" in publish else None
        if address is None:
            assert status == ("warn" if network == "private" else "fail"), (network, bind, extra)
        elif ipaddress.ip_address(address).is_unspecified:
            assert status == "fail", (network, bind, extra)
        else:
            assert (status == "ok") == is_private_address(ipaddress.ip_address(address)), (network, bind, extra)


def test_private_address_rule():
    for ok_addr in ("10.1.2.3", "172.16.0.1", "172.31.255.255", "10.0.1.1", "127.0.0.1", "::1", "fd12::1", "fc00::1"):
        assert is_private_address(ipaddress.ip_address(ok_addr)), ok_addr
    for bad in ("8.8.8.8", "172.32.0.1", "100.64.0.1", "169.254.1.1", "fe80::1", "2001:db8::1", "2606:4700::1"):
        assert not is_private_address(ipaddress.ip_address(bad)), bad


# ── configuration rules ───────────────────────────────────────────────────────────────────────────
def test_publish_all_works_on_a_private_network_only(tmp_path):
    assert cfg_of(tmp_path, publish="all").model_address is None
    with pytest.raises(ConfigError, match="private networks only"):
        cfg_of(tmp_path, network="any", bind="0.0.0.0", token_sha256=H, publish="all")


def test_model_bind_and_publish_all_contradict(tmp_path):
    with pytest.raises(ConfigError, match="contradict"):
        cfg_of(tmp_path, publish="all", model_bind="127.0.0.1")


@pytest.mark.parametrize("bad", ["node.lan", "", 5, ["127.0.0.1"], "1.2.3"])
def test_model_bind_must_be_an_ip_address(tmp_path, bad):
    with pytest.raises(ConfigError, match="model_bind"):
        cfg_of(tmp_path, model_bind=bad)


def test_defaults(tmp_path):
    assert str(cfg_of(tmp_path, bind="172.16.2.20").model_address) == "172.16.2.20"
    assert str(cfg_of(tmp_path, network="any", bind="0.0.0.0", token_sha256=H).model_address) == "127.0.0.1"


def test_serve_warns_when_models_would_be_exposed(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: None)
    assert main(["serve", "--config", str(write_config(tmp_path, publish="all"))]) == 0
    err = capsys.readouterr().err
    assert "every interface" in err and "no authentication" in err                                              # still said at start
    assert main(["serve", "--config", str(write_config(tmp_path))]) == 0
    assert "every interface" not in capsys.readouterr().err


def test_doctor_exit_code_is_1_only_for_a_real_exposure(tmp_path):
    assert main(["doctor", "--config", str(write_config(tmp_path, model_bind="0.0.0.0"))]) == 1                # a wildcard, even on a private network
    assert main(["doctor", "--config", str(write_config(tmp_path, model_bind="8.8.8.8"))]) == 1               # a public address, even on a private network
    assert main(["doctor", "--config", str(write_config(tmp_path, publish="all"))]) == 0                       # only a warning
    assert main(["doctor", "--config", str(write_config(tmp_path))]) == 0


# ── /health ───────────────────────────────────────────────────────────────────────────────────────
def test_health_keeps_the_name_on_a_private_network(make_service):
    with TestClient(build_app(make_service()), base_url=f"http://127.0.0.1:{PORT}") as c:
        assert c.get("/health").json() == {"status": "alive", "node": "test-node"}


def test_health_says_only_alive_when_the_network_is_any(make_service):
    svc = make_service(network="any", bind="0.0.0.0", token="t")
    with TestClient(build_app(svc), base_url=f"http://127.0.0.1:{PORT}") as c:
        assert c.get("/health").json() == {"status": "alive"}


def test_the_page_copes_with_a_health_reply_without_a_name():
    from importlib import resources
    html = resources.files("ainode").joinpath("web/index.html").read_text(encoding="utf-8")
    assert 'if (j.node) document.title' in html and 'info.name ? info.name : "AI node"' in html      # a reply without a name leaves the default title
