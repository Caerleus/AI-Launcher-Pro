"""Exposure rule (next-steps item 5): `network: private | any`, a token is mandatory for `any`, optional TLS, the Host check everywhere."""
import json
import shutil
import socket
import ssl
import subprocess
import threading
import time
import urllib.request

import anyio
import pytest
import uvicorn
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from starlette.testclient import TestClient

from ainode import tokens
from ainode.cli import main, run_doctor, uvicorn_options
from ainode.config import ConfigError, hash_token, load_config, url_host, validate_bind_address
from ainode.launcher import http_health
from ainode.server import build_app

from conftest import PORT, FakeExecutor, ok, write_config

TOKEN = "s3cret-token"
H = hash_token(TOKEN)


def cfg_of(tmp_path, **overrides):
    return load_config(write_config(tmp_path, **overrides))


# ── the four combinations ─────────────────────────────────────────────────────────────────────────
def test_private_without_a_token_is_allowed_with_a_warning(tmp_path, monkeypatch, capsys):
    started = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: started.update(kw))
    assert main(["serve", "--config", str(write_config(tmp_path))]) == 0
    assert "WARNING no token" in capsys.readouterr().err and started["host"] == "127.0.0.1"


def test_private_with_a_token_is_allowed(tmp_path):
    cfg = cfg_of(tmp_path, token_sha256=H)
    assert cfg.network == "private" and cfg.token_sha256 == H


@pytest.mark.parametrize("bind", ["93.184.216.34", "0.0.0.0", "::", "2001:db8::10"])
def test_any_with_a_token_is_allowed_on_a_public_ipv6_or_wildcard_address(tmp_path, bind):
    cfg = cfg_of(tmp_path, network="any", bind=bind, token_sha256=H)
    assert cfg.network == "any" and str(cfg.bind) == bind


@pytest.mark.parametrize("bind", ["93.184.216.34", "0.0.0.0", "::", "172.16.2.20"])
def test_any_without_a_token_is_refused_whatever_the_address(tmp_path, bind):
    with pytest.raises(ConfigError, match="network: any is refused without a token"):
        cfg_of(tmp_path, network="any", bind=bind)


def test_the_node_does_not_start_and_doctor_fails_for_any_without_a_token(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: pytest.fail("the node must not start"))
    cfg = write_config(tmp_path, network="any", bind="0.0.0.0")
    assert main(["serve", "--config", str(cfg)]) == 2
    err = capsys.readouterr().err
    assert "not starting" in err and "network: any is refused without a token" in err
    checks = {c.name: c for c in run_doctor(str(cfg), FakeExecutor(), check_port=False)}
    assert checks["config"].status == "fail" and "token" in checks["config"].detail
    assert main(["doctor", "--config", str(cfg)]) == 1                                 # a failing check means exit code 1


def test_the_way_out_works_token_write_then_the_node_loads(tmp_path):
    cfg = write_config(tmp_path, network="any", bind="0.0.0.0")
    assert main(["token", "--write", str(cfg)]) == 0                                    # does not need a loadable config
    assert load_config(cfg).network == "any" and tokens.check_token(cfg)[0] is True


# ── the keys are validated ────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("value", ["public", "ANY", 1, True, ""])
def test_network_must_be_private_or_any(tmp_path, value):
    with pytest.raises(ConfigError, match="network must be"):
        cfg_of(tmp_path, network=value)


@pytest.mark.parametrize("addr", ["::1", "::", "0.0.0.0", "8.8.8.8", "fe80::1"])
def test_the_private_mode_still_refuses_what_only_any_allows(addr):
    with pytest.raises(ConfigError, match="network: any"):
        validate_bind_address(addr)                                                      # the message names the deliberate opt-in
    assert str(validate_bind_address(addr, "any")) == addr


@pytest.mark.parametrize("bad", ["node.local", "", 12345, None, "1.2.3"])
def test_host_names_and_junk_are_never_accepted_even_with_any(bad):
    with pytest.raises(ConfigError):
        validate_bind_address(bad, "any")


def test_tls_keys(tmp_path):
    (tmp_path / "c.pem").write_text("x")
    (tmp_path / "k.pem").write_text("x")
    cfg = cfg_of(tmp_path, tls_cert="c.pem", tls_key="k.pem")
    assert cfg.tls and cfg.scheme == "https" and cfg.tls_cert == (tmp_path / "c.pem").resolve()
    assert not cfg_of(tmp_path).tls and cfg_of(tmp_path).scheme == "http"
    with pytest.raises(ConfigError, match="together"):
        cfg_of(tmp_path, tls_cert="c.pem")
    with pytest.raises(ConfigError, match="together"):
        cfg_of(tmp_path, tls_key="k.pem")
    with pytest.raises(ConfigError, match="does not exist"):
        cfg_of(tmp_path, tls_cert="c.pem", tls_key="missing.pem")
    with pytest.raises(ConfigError, match="must be the path"):
        cfg_of(tmp_path, tls_cert=5, tls_key="k.pem")


@pytest.mark.parametrize("bad", ["node.example.com:8700", "https://node.example.com", "bad name", ["a", 5], "node.example.com", {"a": 1}])
def test_allowed_hosts_must_be_plain_names(tmp_path, bad):
    with pytest.raises(ConfigError, match="allowed_hosts"):
        cfg_of(tmp_path, allowed_hosts=bad)


def test_allowed_hosts_are_lowercased(tmp_path):
    assert cfg_of(tmp_path, allowed_hosts=["Node.Example.COM"]).allowed_hosts == ("node.example.com",)


# ── the Host rule ─────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("bind,net,allowed,header,expected", [
    ("172.16.2.20", "private", [], "172.16.2.20:8700", True),
    ("172.16.2.20", "private", [], "172.16.2.21:8700", False),                        # another IP
    ("172.16.2.20", "private", [], "172.16.2.20:9999", False),                        # another port
    ("172.16.2.20", "private", [], "172.16.2.20", False),                             # no port
    ("172.16.2.20", "private", [], "evil.example:8700", False),                        # a name nobody listed
    ("172.16.2.20", "private", ["node.lan"], "node.lan:8700", True),
    ("172.16.2.20", "private", ["node.lan"], "NODE.LAN:8700", True),
    ("172.16.2.20", "private", ["node.lan"], "node.lan:1", False),
    ("0.0.0.0", "any", [], "10.0.0.7:8700", True),                                      # every interface: any IP literal
    ("0.0.0.0", "any", [], "evil.example:8700", False),                                 # but a name must be listed
    ("0.0.0.0", "any", ["node.example.com"], "node.example.com:8700", True),
    ("::", "any", [], "[2001:db8::7]:8700", True),
    ("::", "any", [], "[2001:db8::7]", False),
    ("::1", "any", [], "[::1]:8700", True),
    ("::1", "any", [], "[::2]:8700", False),
    ("::1", "any", [], "::1:8700", False),                                              # IPv6 must be bracketed
    ("93.184.216.34", "any", [], "93.184.216.34:8700", True),
    ("93.184.216.34", "any", [], "93.184.216.35:8700", False),
    ("172.16.2.20", "private", [], None, False), ("172.16.2.20", "private", [], "", False), ("172.16.2.20", "private", [], "[", False),
])
def test_host_rule(tmp_path, bind, net, allowed, header, expected):
    cfg = cfg_of(tmp_path, bind=bind, network=net, allowed_hosts=allowed, port=8700, **({"token_sha256": H} if net == "any" else {}))
    assert cfg.allows_host(header) is expected


def test_url_host_brackets_only_ipv6():
    assert url_host("::1") == "[::1]" and url_host("[::1]") == "[::1]" and url_host("10.0.0.1") == "10.0.0.1" and url_host("node.lan") == "node.lan"


@pytest.mark.parametrize("bind,base,bad_host", [
    ("0.0.0.0", f"http://127.0.0.1:{PORT}", "evil.example:%d" % PORT),
    ("::1", f"http://[::1]:{PORT}", f"[::2]:{PORT}"),
    ("93.184.216.34", f"http://93.184.216.34:{PORT}", f"93.184.216.35:{PORT}"),
])
def test_the_guard_applies_the_host_rule_in_every_mode(make_service, bind, base, bad_host):
    svc = make_service(network="any", bind=bind, token=TOKEN)
    with TestClient(build_app(svc), base_url=base) as c:
        assert c.get("/health").status_code == 200                                      # the node's own address: fine
        for path in ("/health", "/ui", "/api/node_info", "/mcp"):
            assert c.get(path, headers={"Host": bad_host}).status_code == 421, path    # before the token is even looked at
        assert c.get("/api/node_info").status_code == 401                               # a token is still required
        assert c.get("/api/node_info", headers={"Authorization": f"Bearer {TOKEN}"}).json()["result"]["network"] == "any"


def test_allowed_hosts_open_the_guard_and_the_mcp_layer(make_service):
    svc = make_service(allowed_hosts=["node.lan"])
    init = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}}
    headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
    with TestClient(build_app(svc), base_url=f"http://127.0.0.1:{PORT}") as c:
        assert c.post("/mcp", json=init, headers={**headers, "Host": f"node.lan:{PORT}"}).status_code == 200
        assert c.post("/mcp", json=init, headers={**headers, "Host": f"other.lan:{PORT}"}).status_code == 421


def test_node_info_reports_network_and_tls(make_service):
    info = make_service().dispatch("node_info", {}, "t")
    assert info["network"] == "private" and info["tls"] is False and info["auth"] == "none"


# ── real servers ──────────────────────────────────────────────────────────────────────────────────
def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Running:
    def __init__(self, svc):
        self.server = uvicorn.Server(uvicorn.Config(build_app(svc), **{**uvicorn_options(svc.config), "log_level": "error"}))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        for _ in range(100):
            if self.server.started:
                return self
            time.sleep(0.05)
        raise AssertionError("server did not start")

    def __exit__(self, *a):
        self.server.should_exit = True
        self.thread.join(timeout=5)


def mcp_tools(url, token=None):
    async def run():
        async with streamablehttp_client(url, headers={"Authorization": f"Bearer {token}"} if token else None) as (r, w, _):
            async with ClientSession(r, w) as client:
                await client.initialize()
                return len((await client.list_tools()).tools)
    return anyio.run(run)


def test_mcp_works_over_http_when_the_node_listens_on_every_interface(make_service):
    port = free_port()
    svc = make_service(network="any", bind="0.0.0.0", token=TOKEN, port=port, allowed_hosts=["localhost"])
    with Running(svc):
        assert mcp_tools(f"http://127.0.0.1:{port}/mcp", TOKEN) == len(svc.actions())          # by IP literal
        assert mcp_tools(f"http://localhost:{port}/mcp", TOKEN) == len(svc.actions())           # by a listed name


def test_mcp_by_a_listed_name_when_the_node_has_one_specific_address(make_service):
    port = free_port()
    svc = make_service(port=port, allowed_hosts=["localhost"])
    with Running(svc):
        assert mcp_tools(f"http://localhost:{port}/mcp") == len(svc.actions())


@pytest.mark.skipif(shutil.which("openssl") is None, reason="needs the openssl command to make a throw-away certificate")
def test_https_really_works_with_tls_cert_and_key(make_service, tmp_path):
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(tmp_path / "key.pem"), "-out", str(tmp_path / "cert.pem"),
                    "-days", "1", "-subj", "/CN=localhost", "-addext", "subjectAltName=IP:127.0.0.1"], check=True, capture_output=True)
    port = free_port()
    svc = make_service(network="any", bind="127.0.0.1", token=TOKEN, port=port, tls_cert="cert.pem", tls_key="key.pem")
    options = uvicorn_options(svc.config)
    assert options["ssl_certfile"].endswith("cert.pem") and options["ssl_keyfile"].endswith("key.pem")
    context = ssl.create_default_context(cafile=str(tmp_path / "cert.pem"))               # the certificate is really checked
    with Running(svc):
        health = json.load(urllib.request.urlopen(f"https://127.0.0.1:{port}/health", context=context, timeout=5))
        assert health["status"] == "alive"
        req = urllib.request.Request(f"https://127.0.0.1:{port}/api/node_info", headers={"Authorization": f"Bearer {TOKEN}"})
        info = json.load(urllib.request.urlopen(req, context=context, timeout=5))["result"]
        assert info["tls"] is True and info["network"] == "any"
        with pytest.raises(Exception):                                                    # plain HTTP to a TLS port does not work
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3)


def test_serve_passes_the_tls_files_to_uvicorn(tmp_path, monkeypatch, capsys):
    (tmp_path / "c.pem").write_text("x")
    (tmp_path / "k.pem").write_text("x")
    seen = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: seen.update(kw))
    assert main(["serve", "--config", str(write_config(tmp_path, network="any", bind="::", token_sha256=H, tls_cert="c.pem", tls_key="k.pem"))]) == 0
    assert seen["host"] == "::" and seen["ssl_certfile"].endswith("c.pem") and seen["ssl_keyfile"].endswith("k.pem")
    assert "without TLS" not in capsys.readouterr().err


def test_serve_warns_about_any_without_tls(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: None)
    assert main(["serve", "--config", str(write_config(tmp_path, network="any", bind="0.0.0.0", token_sha256=H))]) == 0
    assert "network: any without TLS" in capsys.readouterr().err


# ── doctor ────────────────────────────────────────────────────────────────────────────────────────
def doctor(cfg):
    return {c.name: c for c in run_doctor(str(cfg), FakeExecutor(), check_port=False)}


def test_doctor_warns_for_any_without_tls_and_is_happy_with_tls(tmp_path):
    (tmp_path / "c.pem").write_text("x")
    (tmp_path / "k.pem").write_text("x")
    no_tls = doctor(write_config(tmp_path, network="any", bind="0.0.0.0", token_sha256=H))
    assert no_tls["tls"].status == "warn" and "clear text" in no_tls["tls"].detail and no_tls["token"].status == "ok"
    assert no_tls["config"].status == "ok" and "network any" in no_tls["config"].detail
    assert not [c for c in no_tls.values() if c.status == "fail"]
    with_tls = doctor(write_config(tmp_path, network="any", bind="0.0.0.0", token_sha256=H, tls_cert="c.pem", tls_key="k.pem"))
    assert with_tls["tls"].status == "ok"


def test_doctor_says_nothing_about_tls_for_a_plain_private_node(tmp_path):
    assert "tls" not in doctor(write_config(tmp_path))


def test_doctor_does_not_complain_about_ipv6_when_any_is_chosen(tmp_path, monkeypatch):
    from ainode import cli
    monkeypatch.setattr(cli, "collect", lambda: {"interfaces": [{"name": "eth0", "ipv6_enabled": True}]})
    assert doctor(write_config(tmp_path))["IPv6"].status == "warn"
    assert doctor(write_config(tmp_path, network="any", bind="0.0.0.0", token_sha256=H))["IPv6"].status == "ok"


def test_doctor_checks_the_port_on_the_right_address_family(tmp_path):
    port = free_port()
    checks = {c.name: c for c in run_doctor(str(write_config(tmp_path, network="any", bind="0.0.0.0", token_sha256=H, port=port)), FakeExecutor())}
    assert checks["listen address"].status == "ok"
    if socket.has_ipv6:
        try:
            socket.socket(socket.AF_INET6).bind(("::1", 0))
        except OSError:
            return                                                                      # IPv6 loopback not available in this environment
        checks = {c.name: c for c in run_doctor(str(write_config(tmp_path, network="any", bind="::1", token_sha256=H, port=free_port())), FakeExecutor())}
        assert checks["listen address"].status == "ok" and "[::1]" in checks["listen address"].detail


# ── the launcher with other kinds of address ──────────────────────────────────────────────────────
def test_the_health_probe_writes_ipv6_urls_correctly(monkeypatch):
    urls = []

    class Response:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *a): return False

    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: urls.append(url) or Response())
    assert http_health("::1", 8084) and http_health("10.0.0.1", 8084)
    assert urls == ["http://[::1]:8084/health", "http://10.0.0.1:8084/health"]
