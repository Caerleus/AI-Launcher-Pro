"""The slow network check: two separate checks, switchable from the page, honest about when they last worked."""
from __future__ import annotations

import socket

import pytest

from ainode.config import ConfigError, load_config
from ainode.netcheck import NetworkMonitor, Prefs, check_internet, gateway_from_route, valid_host
from conftest import FakeExecutor, ok, write_config
from test_devices import AUTH, TOKEN, client_for      # noqa: F401  (fixture)

ROUTE = ("Iface\tDestination\tGateway\tFlags\tRefCnt\tUse\tMetric\tMask\tMTU\tWindow\tIRTT\n"
         "eth0\t00000000\t0101000A\t0003\t0\t0\t100\t00000000\t0\t0\t0\n"
         "eth0\t0000A8C0\t00000000\t0001\t0\t0\t100\tFFFFFF00\t0\t0\t0\n")


def test_gateway_is_read_from_the_route_table():
    assert gateway_from_route(ROUTE) == "10.0.1.1"
    assert gateway_from_route("Iface\tDestination\tGateway\tFlags\n") is None


def test_host_names_cannot_look_like_options():
    assert valid_host("one.one.one.one") and valid_host("172.16.2.1")
    assert not valid_host("-c1") and not valid_host("a b") and not valid_host("x;y") and not valid_host(None)


def test_check_internet_tells_dns_from_connection():
    good = check_internet("example.org", resolver=lambda *a, **k: [(2, 1, 6, "", ("1.2.3.4", 443))], connector=lambda *a, **k: socket.socket())
    assert good[0] is True
    no_dns = check_internet("example.org", resolver=lambda *a, **k: (_ for _ in ()).throw(socket.gaierror("no such name")))
    assert no_dns[0] is False and no_dns[2].startswith("DNS cannot resolve")
    no_route = check_internet("example.org", resolver=lambda *a, **k: [(2, 1, 6, "", ("1.2.3.4", 443))], connector=lambda *a, **k: (_ for _ in ()).throw(OSError("timed out")))
    assert no_route[2].startswith("DNS works but")


def monitor(tmp_path, lan, internet, defaults=None, clock=None):
    prefs = Prefs(tmp_path / "prefs.json", defaults or {"network_lan": True, "network_internet": True})
    return NetworkMonitor(900, prefs, lan, internet, clock=clock or (lambda: 1000.0)), prefs


def test_failures_keep_the_last_good_time_and_warn_only_when_repeated(tmp_path):
    results = iter([(True, "r", ""), (False, "r", "r does not answer"), (False, "r", "r does not answer")])
    now = [1000.0]
    m, _ = monitor(tmp_path, lambda: next(results), lambda: (True, "h:443", ""), clock=lambda: now[0])
    m.step(); now[0] = 1900.0; m.step()
    lan = m.status()["checks"][0]
    assert lan["ok"] is False and lan["last_ok_at"] == 1000.0 and lan["last_fail_at"] == 1900.0 and m.warnings() == []
    now[0] = 2800.0; m.step()
    assert len(m.warnings()) == 1 and "lan check failed 2 times" in m.warnings()[0]


def test_a_switched_off_check_does_not_measure(tmp_path):
    calls = []
    m, prefs = monitor(tmp_path, lambda: calls.append("lan") or (True, "r", ""), lambda: calls.append("net") or (True, "h", ""))
    prefs.set({"network_lan": False})
    m.step()
    assert calls == ["net"] and [c["enabled"] for c in m.status()["checks"]] == [False, True]
    prefs.set({"network_lan": True})
    m.step()
    assert calls == ["net", "lan", "net"]


def test_a_broken_check_is_reported_not_raised(tmp_path):
    def boom():
        raise RuntimeError("x")
    m, _ = monitor(tmp_path, boom, lambda: (True, "h", ""))
    m.step()
    c = m.status()["checks"][0]
    assert c["ok"] is False and "the check itself failed" in c["reason"]


def test_prefs_validate_and_persist(tmp_path):
    p = Prefs(tmp_path / "p.json", {"network_lan": True, "network_internet": True})
    assert p.set({"network_internet": False}) == {"network_lan": True, "network_internet": False}
    assert Prefs(tmp_path / "p.json", {"network_lan": True, "network_internet": True}).get()["network_internet"] is False
    for bad in ({"network_lan": "no"}, {"other": True}, {}):
        with pytest.raises(ValueError):
            p.set(bad)


def test_node_network_pings_the_gateway(make_service, tmp_path):
    (tmp_path / "gw").mkdir()
    ex = FakeExecutor(handler=lambda a: ok(a) if a[0] == "ping" else None)
    svc = make_service(executor=ex, lan_check_host="10.0.1.1")
    svc.network.step(("lan",))
    assert ex.calls[-1] == ("ping", "-c", "1", "-W", "2", "10.0.1.1")
    lan = svc.dispatch("node_network", {}, "test")["checks"][0]
    assert lan["ok"] is True and lan["target"] == "10.0.1.1"


def test_no_gateway_is_a_plain_failure(make_service):
    svc = make_service(executor=FakeExecutor())
    svc.network.step(("lan",))
    c = svc.dispatch("node_network", {}, "test")["checks"][0]
    assert c["ok"] is False and "no default gateway" in c["reason"]


def test_config_validation(tmp_path):
    for bad in ({"network_check_interval_seconds": 30}, {"network_check_interval_seconds": True}, {"network_check_lan": "yes"},
                {"internet_check_host": "-bad"}, {"lan_check_host": "a b"}):
        with pytest.raises(ConfigError):
            load_config(write_config(tmp_path, **bad))
    cfg = load_config(write_config(tmp_path))
    assert cfg.network_check_interval_seconds == 900 and cfg.network_check_lan and cfg.network_check_internet and cfg.internet_check_host == "one.one.one.one"


def test_the_page_and_mcp_switch_a_check_with_the_same_action(client_for):
    from ainode.service import BadArguments
    svc, c = client_for(token=TOKEN, ui_control=True)
    body = {"action": "network_checks_set", "args": {"network_lan": False}}
    assert c.post("/ui/act", json=body, headers={"X-AINode-UI": "1"}).status_code == 401       # not without the token or a trusted browser
    r = c.post("/ui/act", json=body, headers={**AUTH, "X-AINode-UI": "1"})
    assert r.status_code == 200 and r.json()["result"]["checks"]["network_lan"] is False
    c.post("/ui/register", json={"name": "laptop"}, headers=AUTH)                                # now this client holds the cookie
    assert c.post("/ui/act", json={"action": "network_checks_set", "args": {"network_lan": True}}, headers={"X-AINode-UI": "1"}).status_code == 200
    assert c.post("/ui/act", json={"action": "network_checks_set", "args": {"network_lan": "maybe"}}, headers={**AUTH, "X-AINode-UI": "1"}).status_code == 422
    assert c.get("/api/node_network").json()["result"]["checks"][0]["enabled"] is True
    assert svc.dispatch("network_checks_set", {"network_lan": False}, "mcp")["checks"]["network_lan"] is False   # the same action over MCP
    with pytest.raises(BadArguments):
        svc.dispatch("network_checks_set", {}, "mcp")                                             # at least one switch is needed
    assert any(a["action"] == "network_checks_set" for a in svc.dispatch("audit_tail", {"count": 20}, "test"))


def test_the_page_has_the_network_card_and_settings(client_for):
    _, c = client_for()
    html = c.get("/ui").text
    assert 'id="networkCard"' in html and 'id="setLan"' in html and '"network_checks_set"' in html and "/ui/prefs" not in html
