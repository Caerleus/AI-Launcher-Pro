"""Item 7: identity, Wake-on-LAN and neighbours."""
import dataclasses
import ipaddress
import json
import socket
import threading

import pytest
import yaml
from starlette.testclient import TestClient

from ainode import identity
from ainode.cli import main, run_doctor
from ainode.config import ConfigError, Peer, hash_token, load_config, parse_peers
from ainode.executor import CommandResult
from ainode.server import build_app
from ainode.service import ActionFailed, BadArguments, PermissionDenied
from ainode.wol import MacError, magic_packet, normalize_mac, send_magic_packet

from conftest import PORT, FakeExecutor, ok, write_config

MAC = "00:e0:4c:1b:c3:f2"
PEERS = [{"name": "node_b", "mac": MAC, "broadcast": "172.16.1.255"}, {"name": "nas", "mac": "AA-BB-CC-DD-EE-01", "broadcast": "10.0.0.255"}]


class Sender:
    """Stands in for the UDP sender and remembers what it was asked to send."""
    def __init__(self, error: OSError | None = None):
        self.calls, self.error = [], error

    def __call__(self, mac, broadcast, port):
        self.calls.append((mac, broadcast, port))
        if self.error:
            raise self.error
        return 102


# ── the packet ────────────────────────────────────────────────────────────────────────────────────
def test_magic_packet_is_six_ff_then_the_mac_sixteen_times():
    expected = b"\xff" * 6 + bytes([0x00, 0xE0, 0x4C, 0x1B, 0xC3, 0xF2]) * 16
    assert magic_packet(MAC) == expected and len(expected) == 102
    assert magic_packet("00-E0-4C-1B-C3-F2") == expected == magic_packet("00e04c1bc3f2")          # any spelling of the same address


@pytest.mark.parametrize("given", ["AA:BB:CC:DD:EE:01", "aa-bb-cc-dd-ee-01", "aabbccddee01", " Aa:Bb:Cc:Dd:Ee:01 "])
def test_mac_spellings_are_normalised(given):
    assert normalize_mac(given) == "aa:bb:cc:dd:ee:01"


@pytest.mark.parametrize("bad", ["", "aa:bb:cc:dd:ee", "aa:bb:cc:dd:ee:01:02", "aa:bb:cc:dd:ee:gg", "aa:bb-cc:dd:ee:01", "aabbccddee0", "not a mac",
                                 "ff:ff:ff:ff:ff:ff",          # broadcast: would wake everything
                                 "01:00:5e:00:00:01",          # multicast
                                 "00:00:00:00:00:00", 112233445566, None, ["aa:bb:cc:dd:ee:01"]])
def test_bad_mac_addresses_are_refused(bad):
    with pytest.raises(MacError):
        normalize_mac(bad)


def test_the_packet_really_goes_out_over_udp():
    """The real sender, a real socket: it arrives as exactly the 102 bytes (unicast to loopback; a broadcast address works the same way)."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    listener.bind(("127.0.0.1", 0))
    listener.settimeout(3)
    got = {}
    thread = threading.Thread(target=lambda: got.setdefault("data", listener.recvfrom(2048)[0]))
    thread.start()
    try:
        assert send_magic_packet(MAC, "127.0.0.1", listener.getsockname()[1]) == 102
        thread.join(timeout=5)
    finally:
        listener.close()
    assert got["data"] == magic_packet(MAC)


# ── the peers in the configuration ────────────────────────────────────────────────────────────────
def cfg_of(tmp_path, **overrides):
    return load_config(write_config(tmp_path, **overrides))


def test_peers_are_loaded_and_normalised(tmp_path):
    cfg = cfg_of(tmp_path, peers=PEERS)
    assert cfg.peers == (Peer("node_b", MAC, ipaddress.ip_address("172.16.1.255")), Peer("nas", "aa:bb:cc:dd:ee:01", ipaddress.ip_address("10.0.0.255")))
    assert cfg.peer("nas").mac == "aa:bb:cc:dd:ee:01" and cfg.peer("nobody") is None
    assert cfg_of(tmp_path).peers == () and cfg_of(tmp_path, peers=[]).peers == ()


@pytest.mark.parametrize("broadcast", ["255.255.255.255", "8.8.8.255", "93.184.216.255", "0.0.0.0", "224.0.0.1", "::1", "node.lan", "", 5, None])
def test_the_broadcast_address_must_be_a_private_ipv4(tmp_path, broadcast):
    with pytest.raises(ConfigError, match="broadcast"):
        cfg_of(tmp_path, peers=[{"name": "p", "mac": MAC, "broadcast": broadcast}])


def test_a_trusted_network_broadcast_is_allowed(tmp_path):
    entry = [{"name": "ts", "mac": MAC, "broadcast": "100.64.255.255"}]
    with pytest.raises(ConfigError, match="private"):
        cfg_of(tmp_path, peers=entry)
    assert str(cfg_of(tmp_path, peers=entry, trusted_networks=["100.64.0.0/10"]).peers[0].broadcast) == "100.64.255.255"


@pytest.mark.parametrize("bad,why", [
    ("not a list", "must be a list"), ([{"name": "a", "mac": MAC}], "exactly name, mac and broadcast"),
    ([{"name": "a", "mac": MAC, "broadcast": "10.0.0.255", "extra": 1}], "exactly"), (["node_b"], "exactly"),
    ([{"name": "Bad Name", "mac": MAC, "broadcast": "10.0.0.255"}], "name must be"), ([{"name": "", "mac": MAC, "broadcast": "10.0.0.255"}], "name must be"),
    ([{"name": "a", "mac": "ff:ff:ff:ff:ff:ff", "broadcast": "10.0.0.255"}], "multicast or broadcast"),
    ([{"name": "a", "mac": "nonsense", "broadcast": "10.0.0.255"}], "not a MAC"),
    ([{"name": "a", "mac": MAC, "broadcast": "10.0.0.255"}, {"name": "a", "mac": "aa:bb:cc:dd:ee:01", "broadcast": "10.0.0.255"}], "used twice"),
    ([{"name": "a", "mac": MAC, "broadcast": "10.0.0.255"}, {"name": "b", "mac": MAC.upper(), "broadcast": "10.0.0.255"}], "used twice"),
])
def test_bad_peers_are_refused_with_a_reason(tmp_path, bad, why):
    with pytest.raises(ConfigError, match=why):
        cfg_of(tmp_path, peers=bad)


def test_an_unquoted_mac_that_yaml_reads_as_a_number_gets_a_helpful_message(tmp_path):
    cfg = write_config(tmp_path)
    with cfg.open("a") as f:
        f.write("peers:\n  - {name: nas, mac: 10:20:30:40:50:11, broadcast: 172.16.2.255}\n")
    assert isinstance(yaml.safe_load(cfg.read_text())["peers"][0]["mac"], int)                       # YAML really does this
    with pytest.raises(ConfigError, match="in quotes"):
        load_config(cfg)


def test_parse_peers_without_a_value():
    assert parse_peers(None) == ()


# ── the actions ───────────────────────────────────────────────────────────────────────────────────
def test_node_peers_lists_the_configured_neighbours_even_in_read_only_mode(make_service):
    svc = make_service(mode="read_only", peers=PEERS)
    assert svc.dispatch("node_peers", {}, "t") == [{"name": "node_b", "mac": MAC, "broadcast": "172.16.1.255"},
                                                   {"name": "nas", "mac": "aa:bb:cc:dd:ee:01", "broadcast": "10.0.0.255"}]
    assert make_service().dispatch("node_peers", {}, "t") == []


def test_node_wake_sends_the_packet_to_the_configured_broadcast(make_service):
    sender, ex = Sender(), FakeExecutor()
    svc = make_service(ex, peers=PEERS, wol_sender=sender)
    result = svc.dispatch("node_wake", {"peer": "node_b"}, "mcp")
    assert sender.calls == [(MAC, "172.16.1.255", 9)]
    assert result["sent"] is True and result["bytes"] == 102 and result["port"] == 9 and result["broadcast"] == "172.16.1.255"
    assert "LAN" in result["note"] and "BIOS" in result["note"]                                       # says what the packet can and cannot do
    assert ex.calls == []                                                                           # no shell, no external command
    entry = svc.audit.tail(1)[0]
    assert entry["action"] == "node_wake" and entry["args"] == {"peer": "node_b"} and entry["ok"] is True      # audited by name, the MAC is not copied


def test_an_unknown_peer_is_refused_and_nothing_is_sent(make_service):
    sender = Sender()
    svc = make_service(peers=PEERS, wol_sender=sender)
    with pytest.raises(BadArguments, match="unknown peer 'nobody'.*node_b, nas"):
        svc.dispatch("node_wake", {"peer": "nobody"}, "t")
    for attempt in ("", "NODE_B", "node_b ", "aa:bb:cc:dd:ee:01", "172.16.1.255", MAC):                # only configured NAMES work
        with pytest.raises(BadArguments):
            svc.dispatch("node_wake", {"peer": attempt}, "t")
    assert sender.calls == []
    assert svc.audit.tail(1)[0]["ok"] is False


def test_waking_needs_level_1_so_read_only_mode_refuses(make_service):
    sender = Sender()
    svc = make_service(mode="read_only", peers=PEERS, wol_sender=sender)
    with pytest.raises(PermissionDenied, match="read_only"):
        svc.dispatch("node_wake", {"peer": "node_b"}, "t")
    assert sender.calls == []


def test_a_non_private_broadcast_is_refused_even_if_it_got_past_the_config(make_service):
    sender = Sender()
    svc = make_service(peers=PEERS, wol_sender=sender)
    bad = Peer("evil", "aa:bb:cc:dd:ee:02", ipaddress.ip_address("8.8.8.255"))
    svc.config = dataclasses.replace(svc.config, peers=(bad,))                                      # bypass the config check on purpose
    with pytest.raises(ActionFailed, match="not a private address"):
        svc.dispatch("node_wake", {"peer": "evil"}, "t")
    assert sender.calls == []


def test_a_network_error_is_reported(make_service):
    svc = make_service(peers=PEERS, wol_sender=Sender(OSError(101, "Network is unreachable")))
    with pytest.raises(ActionFailed, match="Network is unreachable"):
        svc.dispatch("node_wake", {"peer": "node_b"}, "t")


def test_wake_over_rest_and_the_arguments_are_checked(make_service):
    sender = Sender()
    svc = make_service(peers=PEERS, wol_sender=sender, token="t0k")
    auth = {"Authorization": "Bearer t0k"}
    with TestClient(build_app(svc), base_url=f"http://127.0.0.1:{PORT}") as c:
        assert c.get("/api/node_peers").status_code == 401                                          # the token still applies
        assert c.get("/api/node_peers", headers=auth).json()["result"][0]["name"] == "node_b"
        assert c.post("/api/node_wake", json={"peer": "node_b"}, headers=auth).json()["result"]["sent"] is True
        assert c.post("/api/node_wake", json={"peer": "x"}, headers=auth).status_code == 422
        assert c.post("/api/node_wake", json={}, headers=auth).status_code == 422                   # peer is required
        assert c.post("/api/node_wake", json={"peer": "node_b", "mac": "ff:ff:ff:ff:ff:ff"}, headers=auth).status_code == 422   # no extra arguments
    assert sender.calls == [(MAC, "172.16.1.255", 9)]


# ── identity ──────────────────────────────────────────────────────────────────────────────────────
IP_JSON = json.dumps([
    {"ifindex": 2, "ifname": "eth0", "operstate": "UP", "addr_info": [
        {"family": "inet", "local": "172.16.1.10", "prefixlen": 24, "broadcast": "172.16.1.255", "scope": "global", "label": "eth0"},
        {"family": "inet", "local": "10.9.0.4", "prefixlen": 16, "scope": "global", "label": "eth0:1"}]},                    # no broadcast given: derived
    {"ifindex": 3, "ifname": "eth1", "operstate": "DOWN", "addr_info": []},
    {"ifindex": 4, "ifname": "docker0", "operstate": "UP", "addr_info": [{"family": "inet", "local": "172.17.0.1", "prefixlen": 16, "broadcast": "172.17.255.255"}]},
    {"ifindex": 5, "ifname": "tun0", "addr_info": [{"family": "inet", "local": "10.8.0.2", "prefixlen": 32}]},                  # /32: no broadcast
])
IP_ARGV = ("ip", "-j", "-4", "addr", "show")


@pytest.fixture
def fake_sys(tmp_path):
    base = tmp_path / "sys" / "class" / "net"
    def nic(name, mac, state, device=None, wakeup=None):
        d = base / name
        d.mkdir(parents=True)
        (d / "address").write_text(mac + "\n")
        (d / "operstate").write_text(state + "\n")
        if device:
            (d / "device" / "power").mkdir(parents=True)
            if wakeup:
                (d / "device" / "power" / "wakeup").write_text(wakeup + "\n")
    nic("lo", "00:00:00:00:00:00", "unknown")
    nic("eth0", "00:e0:4c:1b:c3:f2", "up", device=True, wakeup="enabled")
    nic("eth1", "00:e0:4c:1b:c3:f3", "down", device=True, wakeup="disabled")
    nic("eth2", "00:e0:4c:1b:c3:f4", "up", device=True)                    # a physical card the kernel does not report as able to wake
    nic("docker0", "02:42:ac:11:00:01", "up")
    nic("tun0", "ee:ee:ee:ee:ee:ee", "unknown")
    return tmp_path / "sys"


def test_identity_reports_mac_ipv4_broadcast_and_wol(fake_sys):
    ident = identity.collect(FakeExecutor({IP_ARGV: ok(IP_ARGV, IP_JSON)}), fake_sys)
    by = {i["name"]: i for i in ident["interfaces"]}
    assert list(by) == ["docker0", "eth0", "eth1", "eth2", "tun0"]                                  # lo is left out
    assert by["eth0"]["mac"] == "00:e0:4c:1b:c3:f2" and by["eth0"]["state"] == "up" and by["eth0"]["kind"] == "physical"
    assert by["eth0"]["ipv4"] == [{"address": "172.16.1.10", "prefix": 24, "dynamic": False, "broadcast": "172.16.1.255"},
                                  {"address": "10.9.0.4", "prefix": 16, "dynamic": False, "broadcast": "10.9.255.255"}]
    assert by["eth0"]["wol"] == {"supported": True, "enabled": True, "source": "sysfs"}
    assert by["eth1"]["wol"]["enabled"] is False and by["eth1"]["wol"]["supported"] is True and by["eth1"]["ipv4"] == []
    assert by["eth2"]["wol"]["supported"] is False and "does not report" in by["eth2"]["wol"]["note"]
    assert by["docker0"]["kind"] == "virtual" and by["docker0"]["wol"]["enabled"] is False and "virtual" in by["docker0"]["wol"]["note"]
    assert by["tun0"]["ipv4"] == [{"address": "10.8.0.2", "prefix": 32, "dynamic": False, "broadcast": None}]


def test_without_the_ip_command_the_ioctl_fallback_is_used(fake_sys, monkeypatch):
    used = []
    monkeypatch.setattr(identity, "_ipv4_from_ioctl", lambda names: used.append(list(names)) or {"eth0": [{"address": "192.0.2.5", "prefix": 24, "broadcast": "192.0.2.255"}]})
    by = {i["name"]: i for i in identity.collect(FakeExecutor(), fake_sys)["interfaces"]}              # FakeExecutor: `ip` is "not faked" -> fails
    assert used and "eth0" in used[0] and by["eth0"]["ipv4"][0]["address"] == "192.0.2.5"
    garbage = FakeExecutor({IP_ARGV: ok(IP_ARGV, "this is not json")})
    assert identity.collect(garbage, fake_sys)["interfaces"][1]["ipv4"][0]["address"] == "192.0.2.5"   # unreadable output: fallback too


def test_the_ioctl_fallback_works_for_real_on_the_loopback_interface():
    found = identity._ipv4_from_ioctl(["lo"])
    assert found["lo"][0]["address"] == "127.0.0.1" and found["lo"][0]["prefix"] == 8 and found["lo"][0]["broadcast"] == "127.255.255.255"
    assert identity._ipv4_from_ioctl(["no-such-interface"]) == {}


def test_local_networks():
    ifaces = [{"ipv4": [{"address": "172.16.1.10", "prefix": 24}, {"address": "10.9.0.4", "prefix": 16}]}, {"ipv4": [{"address": "x", "prefix": None}]}]
    assert [str(n) for n in identity.local_networks(ifaces)] == ["172.16.1.0/24", "10.9.0.0/16"]


def test_node_identity_action(make_service, fake_sys):
    svc = make_service(FakeExecutor({IP_ARGV: ok(IP_ARGV, IP_JSON)}), mode="read_only")
    svc.__init__(svc.config, svc.presets, svc.executor, svc.audit, sys_root=fake_sys)                 # point the service at the fake /sys
    result = svc.dispatch("node_identity", {}, "t")
    assert result["name"] == "test-node" and result["hostname"] and result["interfaces"][1]["name"] == "eth0"


# ── doctor ────────────────────────────────────────────────────────────────────────────────────────
def iface(name, ip=None, prefix=24, state="up", kind="physical", wol=True):
    return {"name": name, "mac": "00:e0:4c:00:00:01", "state": state, "kind": kind,
            "ipv4": [{"address": ip, "prefix": prefix, "broadcast": None}] if ip else [],
            "wol": {"supported": True, "enabled": wol, "source": "sysfs"} if kind == "physical" else
                   {"supported": False, "enabled": False, "source": "sysfs", "note": "virtual interface: no wake-on-LAN"}}


def doctor(tmp_path, monkeypatch, interfaces, **overrides):
    from ainode import cli
    monkeypatch.setattr(cli.identity, "collect", lambda executor: {"interfaces": interfaces})
    return {c.name: c for c in run_doctor(str(write_config(tmp_path, **overrides)), FakeExecutor(), check_port=False)}


def test_doctor_warns_when_wol_is_off_on_the_nodes_interface_and_says_how_to_enable_it(tmp_path, monkeypatch):
    d = doctor(tmp_path, monkeypatch, [iface("eth0", "172.16.2.20", wol=False)], bind="172.16.2.20")
    assert d["wake-on-LAN"].status == "warn"
    for hint in ("sudo ethtool -s eth0 wol g", "/sys/class/net/eth0/device/power/wakeup", "BIOS", "wol_enable", "never woken remotely"):
        assert hint in d["wake-on-LAN"].detail, hint


def test_doctor_is_happy_when_wol_is_on(tmp_path, monkeypatch):
    d = doctor(tmp_path, monkeypatch, [iface("eth0", "172.16.2.20", wol=True)], bind="172.16.2.20")
    assert d["wake-on-LAN"].status == "ok" and "eth0" in d["wake-on-LAN"].detail and "best effort" in d["wake-on-LAN"].detail


def test_doctor_says_nothing_when_the_node_is_not_on_a_physical_interface(tmp_path, monkeypatch):
    assert "wake-on-LAN" not in doctor(tmp_path, monkeypatch, [iface("eth0", "172.16.2.20", wol=False)], bind="127.0.0.1")          # loopback
    assert "wake-on-LAN" not in doctor(tmp_path, monkeypatch, [iface("br0", "172.16.2.20", kind="virtual")], bind="172.16.2.20")     # bridge/virtual
    assert "wake-on-LAN" not in doctor(tmp_path, monkeypatch, [], bind="172.16.2.20")


def test_doctor_on_every_interface_looks_at_the_physical_ones_that_are_up(tmp_path, monkeypatch):
    ifaces = [iface("eth0", "172.16.2.20", wol=False), iface("eth1", "10.0.0.5", state="down", wol=False), iface("docker0", "172.17.0.1", kind="virtual")]
    d = doctor(tmp_path, monkeypatch, ifaces, network="any", bind="0.0.0.0", token_sha256=hash_token("t"))
    assert d["wake-on-LAN"].status == "warn" and "eth0" in d["wake-on-LAN"].detail and "eth1" not in d["wake-on-LAN"].detail


def test_a_wol_warning_never_makes_doctor_fail(tmp_path, monkeypatch):
    from ainode import cli
    monkeypatch.setattr(cli.identity, "collect", lambda executor: {"interfaces": [iface("eth0", "127.0.0.1", wol=False)]})
    assert main(["doctor", "--config", str(write_config(tmp_path))]) == 0


def test_doctor_checks_that_each_peer_is_on_a_network_the_node_is_connected_to(tmp_path, monkeypatch):
    ifaces = [iface("eth0", "172.16.1.10", prefix=24, wol=True)]
    good = doctor(tmp_path, monkeypatch, ifaces, bind="172.16.1.10", peers=[PEERS[0]])
    assert good["peers"].status == "ok" and "node_b" in good["peers"].detail
    far = doctor(tmp_path, monkeypatch, ifaces, bind="172.16.1.10", peers=PEERS)                    # nas is on 10.0.0.0/24, not connected
    assert far["peers"].status == "warn" and "nas" in far["peers"].detail and "node_b" not in far["peers"].detail and "own LAN" in far["peers"].detail
    assert "peers" not in doctor(tmp_path, monkeypatch, ifaces, bind="172.16.1.10")


def test_doctor_survives_an_unreadable_network_setup(tmp_path, monkeypatch):
    from ainode import cli
    def boom(executor):
        raise RuntimeError("no /sys")
    monkeypatch.setattr(cli.identity, "collect", boom)
    d = {c.name: c for c in run_doctor(str(write_config(tmp_path)), FakeExecutor(), check_port=False)}
    assert d["wake-on-LAN"].status == "warn" and "RuntimeError" in d["wake-on-LAN"].detail and d["config"].status == "ok"


# ── `ainode identity` and `ainode doctor --no-port-check` (used by install.sh) ───────────────────
def test_identity_command_shows_mac_address_broadcast_and_wol(tmp_path, monkeypatch, capsys):
    from ainode import cli
    monkeypatch.setattr(cli.identity, "collect", lambda executor: {"interfaces": [
        iface("eth0", "172.16.2.20", wol=False), iface("eth1", "10.0.0.5", wol=True), iface("docker0", "172.17.0.1", kind="virtual")]})
    cfg = write_config(tmp_path, bind="172.16.2.20")
    assert main(["identity", "--config", str(cfg)]) == 0
    out = capsys.readouterr().out
    assert "interface:    eth0 (physical, up)" in out and "mac:          00:e0:4c:00:00:01" in out and "address:      172.16.2.20/24" in out
    assert "not enabled" in out and "eth1" not in out and "docker0" not in out


def test_identity_command_with_a_wildcard_address_lists_the_physical_interfaces_that_are_up(tmp_path, monkeypatch, capsys):
    from ainode import cli
    monkeypatch.setattr(cli.identity, "collect", lambda executor: {"interfaces": [
        iface("eth0", "172.16.2.20", wol=True), iface("eth1", "10.0.0.5", state="down"), iface("docker0", "172.17.0.1", kind="virtual")]})
    assert main(["identity", "--config", str(write_config(tmp_path, network="any", bind="0.0.0.0", token_sha256=hash_token("t")))]) == 0
    out = capsys.readouterr().out
    assert "eth0" in out and "eth1" not in out and "docker0" not in out and "enabled (best effort" in out


def test_identity_command_says_so_when_the_address_is_not_on_this_machine(tmp_path, monkeypatch, capsys):
    from ainode import cli
    monkeypatch.setattr(cli.identity, "collect", lambda executor: {"interfaces": []})
    assert main(["identity", "--config", str(write_config(tmp_path))]) == 0
    assert "no network interface of this machine has the address 127.0.0.1" in capsys.readouterr().out
    assert main(["identity", "--config", str(tmp_path / "missing.yaml")]) == 1


def test_doctor_can_skip_the_port_check_for_a_node_that_is_already_running(tmp_path, capsys):
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        cfg = write_config(tmp_path, port=s.getsockname()[1])
        assert main(["doctor", "--config", str(cfg)]) == 1                                         # the port is taken: a failure
        assert "port is already in use" in capsys.readouterr().out
        assert main(["doctor", "--config", str(cfg), "--no-port-check"]) == 0                      # the node itself is running there
        assert "listen address" not in capsys.readouterr().out
