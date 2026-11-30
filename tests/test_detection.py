"""Detection and diagnostics: GPUs found on the machine, doctor fixes, bind by interface name, node_suspend, which interface can wake the node."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
import yaml

from ainode import cli, config, gpudetect, identity
from ainode.cli import main, run_doctor
from ainode.config import ConfigError, load_config
from ainode.service import SUSPEND_COMMAND, PermissionDenied

from conftest import FakeExecutor, ok, write_config


# ── a machine built in a folder ───────────────────────────────────────────────────────────────────
def add_gpu(root, render, vendor, device, slot, card=None, kfd=False):
    sysd, devd = root / "sys", root / "dev"
    for node, n in ((f"renderD{render}", render), (f"card{card}", card)):
        if n is None:
            continue
        d = sysd / "class" / "drm" / node / "device"
        d.mkdir(parents=True, exist_ok=True)
        (d / "vendor").write_text(f"0x{vendor}\n")
        (d / "device").write_text(f"0x{device}\n")
        (d / "uevent").write_text(f"DRIVER=x\nPCI_SLOT_NAME={slot}\n")
    (devd / "dri").mkdir(parents=True, exist_ok=True)
    if kfd:
        (devd / "kfd").write_text("")
    return sysd, devd


@pytest.fixture
def machine(tmp_path):
    return tmp_path / "m"


def test_an_amd_polaris_card_without_kfd_is_suggested_vulkan_and_with_kfd_rocm(machine):
    sysd, devd = add_gpu(machine, 128, "1002", "67df", "0000:03:00.0", card=1)
    g = gpudetect.detect(sysd, devd)
    assert len(g) == 1 and g[0]["vendor"] == "AMD" and g[0]["device_id"] == "67df" and g[0]["pci_address"] == "0000:03:00.0"
    assert g[0]["suggested_backend"] == "vulkan" and g[0]["backends"] == ["vulkan", "rocm"] and g[0]["card_node"] == "/dev/dri/card1"
    assert g[0]["usable"] is None and "not tested" in g[0]["reason"]
    add_gpu(machine, 128, "1002", "67df", "0000:03:00.0", card=1, kfd=True)
    assert gpudetect.detect(sysd, devd)[0]["suggested_backend"] == "rocm"


def test_the_intel_hd_4600_is_seen_but_not_usable_and_stays_out_of_the_block(machine):
    sysd, devd = add_gpu(machine, 128, "8086", "0416", "0000:00:02.0", card=0)
    g = gpudetect.detect(sysd, devd)[0]
    assert g["usable"] is False and g["integrated"] is True and "16-bit storage" in g["reason"] and g["suggested_backend"] == "vulkan"
    block = gpudetect.gpus_block([g])
    assert "NOT USABLE" in block and "renderD128  Intel" in block and "{backend" not in block and "cpu" in block
    assert yaml.safe_load(block) is None or yaml.safe_load(block).get("gpus") in (None, {})


def test_an_unrecognised_intel_integrated_gpu_is_not_called_unusable(machine):
    sysd, devd = add_gpu(machine, 128, "8086", "5917", "0000:00:02.0")
    g = gpudetect.detect(sysd, devd)[0]
    assert g["usable"] is None and g["integrated"] is True and g["suggested_backend"] == "vulkan"


def test_nvidia_cards_are_numbered_by_pci_address_and_ids_are_normalised(machine):
    add_gpu(machine, 128, "10DE", "1B80", "0000:41:00.0")
    sysd, devd = add_gpu(machine, 129, "10de", "1b81", "0000:0a:00.0")
    found = gpudetect.detect(sysd, devd)
    assert [g["render_node"] for g in found] == ["/dev/dri/renderD128", "/dev/dri/renderD129"] and found[0]["vendor_id"] == "10de" and found[0]["device_id"] == "1b80"
    gpus = yaml.safe_load(gpudetect.gpus_block(found))["gpus"]
    assert gpus == {"0": {"backend": "nvidia", "index": 1}, "1": {"backend": "nvidia", "index": 0}}


def test_an_unknown_vendor_gets_no_suggestion_and_is_left_out(machine):
    sysd, devd = add_gpu(machine, 128, "1af4", "1050", "0000:00:03.0")
    g = gpudetect.detect(sysd, devd)[0]
    assert g["suggested_backend"] is None and g["vendor"] == "unknown vendor"
    assert "no backend known" in gpudetect.gpus_block([g])


def test_no_gpu_at_all(machine):
    assert gpudetect.detect(machine / "sys", machine / "dev") == []
    assert gpudetect.gpus_block([]).startswith("# no GPU")


def test_the_pasted_block_loads_as_a_real_config(machine, tmp_path):
    add_gpu(machine, 128, "1002", "67df", "0000:03:00.0", card=1, kfd=True)
    sysd, devd = add_gpu(machine, 129, "10de", "1b80", "0000:41:00.0")
    gpus = yaml.safe_load(gpudetect.gpus_block(gpudetect.detect(sysd, devd)))["gpus"]
    cfg = load_config(write_config(tmp_path, gpus=gpus))
    assert cfg.gpus["0"] and cfg.spec_for("0").backend == "rocm" and cfg.spec_for("1").backend == "nvidia"


def test_node_info_lists_the_detected_gpus_without_enabling_them(make_service, hermetic_machine):
    add_gpu(hermetic_machine, 128, "8086", "0416", "0000:00:02.0")
    (hermetic_machine / "sys").mkdir(exist_ok=True)
    svc = make_service(gpus={})
    info = svc.dispatch("node_info", {}, "t")
    assert info["gpus_detected"][0]["device_id"] == "0416" and info["gpus_detected"][0]["usable"] is False
    assert svc.config.gpus == {}


# ── doctor ────────────────────────────────────────────────────────────────────────────────────────
def doctor(tmp_path, machine=None, probe=None, check_port=False, **overrides):
    kw = {"sys_root": machine / "sys", "host_root": machine} if machine else {}
    if probe:
        kw["health_probe"] = probe
    return {c.name: c for c in run_doctor(str(write_config(tmp_path, **overrides)), FakeExecutor(), check_port=check_port, **kw)}


def test_doctor_warns_about_a_found_gpu_that_is_not_configured_and_enables_nothing(tmp_path, machine):
    add_gpu(machine, 128, "1002", "67df", "0000:03:00.0", card=1)
    (machine / "dev").mkdir(exist_ok=True)
    d = doctor(tmp_path, machine, gpus={})
    assert d["detected gpus"].status == "warn" and "ainode gpus" in d["detected gpus"].detail and "vulkan" in d["detected gpus"].detail


def test_doctor_is_ok_when_the_only_gpu_is_known_unusable(tmp_path, machine):
    add_gpu(machine, 128, "8086", "0416", "0000:00:02.0")
    d = doctor(tmp_path, machine, gpus={})
    assert d["detected gpus (seen but not usable)"].status == "ok" and "16-bit storage" in d["detected gpus (seen but not usable)"].detail
    assert "detected gpus" not in d or d["detected gpus"].status == "ok"


def test_doctor_is_ok_when_the_found_gpu_is_configured(tmp_path, machine):
    add_gpu(machine, 128, "10de", "1b80", "0000:41:00.0")
    d = doctor(tmp_path, machine, gpus={"0": {"backend": "vulkan", "devices": ["/dev/dri/renderD128"]}})
    assert d["detected gpus"].status == "ok"


def test_doctor_with_no_presets_says_so(tmp_path):
    cfg = write_config(tmp_path, gpus={})
    for f in (tmp_path / "presets").glob("*.yaml"):
        f.unlink()
    d = {c.name: c for c in run_doctor(str(cfg), FakeExecutor(), check_port=False)}
    assert d["preset GPUs"].detail == "no presets found" and "cannot be loaded" not in d["preset GPUs"].detail


class Health(BaseHTTPRequestHandler):
    reply = {"status": "alive", "node": "test-node"}

    def do_GET(self):
        body = json.dumps(self.reply).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def serve(reply):
    handler = type("H", (Health,), {"reply": reply})
    srv = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


@pytest.mark.parametrize("reply,status", [({"status": "alive", "node": "test-node"}, "ok"), ({"status": "alive"}, "ok"),
                                          ({"status": "alive", "node": "other-node"}, "fail"), ({"hello": "world"}, "fail"), ([1], "fail")])
def test_doctor_port_held_by_this_node_is_not_an_error(tmp_path, reply, status):
    srv = serve(reply)
    try:
        d = doctor(tmp_path, check_port=True, port=srv.server_address[1])
    finally:
        srv.shutdown()
        srv.server_close()
    assert d["listen address"].status == status
    if status == "ok":
        assert "this node itself" in d["listen address"].detail
    else:
        assert "another program" in d["listen address"].detail


def test_doctor_port_held_by_a_program_that_is_not_http_fails(tmp_path):
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(1)
    try:
        d = doctor(tmp_path, check_port=True, port=s.getsockname()[1])
    finally:
        s.close()
    assert d["listen address"].status == "fail"


def test_doctor_port_probe_is_injected_and_a_free_port_is_free(tmp_path):
    assert doctor(tmp_path, check_port=True, probe=lambda cfg: "x", port=0 or 59123)["listen address"].status in ("ok",)


def test_doctor_unassigned_address_hints_at_dhcp_and_interface_names(tmp_path):
    d = doctor(tmp_path, check_port=True, bind="10.0.2.77")
    assert d["listen address"].status == "fail" and "DHCP" in d["listen address"].detail and "interface name" in d["listen address"].detail


# ── bind by interface name ────────────────────────────────────────────────────────────────────────
@pytest.fixture
def resolver():
    table = {"eno1": "172.16.2.20"}
    config._bind_resolver[0] = table.get
    yield table
    config._bind_resolver[0] = None


def test_bind_may_be_an_interface_name(tmp_path, resolver):
    cfg = load_config(write_config(tmp_path, bind="eno1"))
    assert str(cfg.bind) == "172.16.2.20" and cfg.bind_interface == "eno1"
    assert load_config(write_config(tmp_path, bind="172.16.2.20")).bind_interface is None


def test_bind_by_interface_follows_a_new_address(tmp_path, resolver):
    resolver["eno1"] = "172.16.2.77"
    assert str(load_config(write_config(tmp_path, bind="eno1")).bind) == "172.16.2.77"


def test_bind_with_an_unknown_interface_is_a_clear_error(tmp_path, resolver):
    with pytest.raises(ConfigError, match="network interface"):
        load_config(write_config(tmp_path, bind="nope0"))


def test_an_interface_with_a_public_address_is_still_refused(tmp_path, resolver):
    resolver["eno1"] = "8.8.8.8"
    with pytest.raises(ConfigError):
        load_config(write_config(tmp_path, bind="eno1"))


@pytest.mark.parametrize("bad", ["eth0; rm -rf /", "../x", "a" * 40, "", "-h", "0.0.0.0"])
def test_odd_bind_values_are_never_looked_up_as_interfaces(tmp_path, resolver, bad):
    seen = []
    config._bind_resolver[0] = lambda n: seen.append(n)
    with pytest.raises(ConfigError):
        load_config(write_config(tmp_path, bind=bad))
    assert seen == []


def test_the_real_resolver_knows_the_loopback_and_not_a_missing_interface():
    assert config.interface_ipv4("lo") == "127.0.0.1" and config.interface_ipv4("no-such0") is None


def dyn_ip(dynamic):
    return json.dumps([{"ifindex": 2, "ifname": "eth0", "operstate": "UP", "addr_info": [
        {"family": "inet", "local": "172.16.2.20", "prefixlen": 24, "broadcast": "172.16.2.255", **({"dynamic": True} if dynamic else {})}]}])


def doctor_ip(tmp_path, dynamic, monkeypatch, **o):
    from ainode import identity
    ex = FakeExecutor({identity_argv: ok(identity_argv, dyn_ip(dynamic))})
    fake_sys = tmp_path / "fake-sys"                                    # an interface eth0 of our own: the runner's real /sys/class/net must not matter
    (fake_sys / "class" / "net" / "eth0").mkdir(parents=True, exist_ok=True)
    real = identity.collect
    monkeypatch.setattr(identity, "collect", lambda executor, sys=fake_sys: real(executor, sys))
    return {c.name: c for c in run_doctor(str(write_config(tmp_path, **o)), ex, check_port=False)}


identity_argv = ("ip", "-j", "-4", "addr", "show")


def test_doctor_warns_when_the_bind_address_came_from_dhcp(tmp_path, monkeypatch):
    d = doctor_ip(tmp_path, True, monkeypatch, bind="172.16.2.20")
    assert d["bind address"].status == "warn" and "DHCP" in d["bind address"].detail and "bind: eth0" in d["bind address"].detail
    assert "bind address" not in doctor_ip(tmp_path, False, monkeypatch, bind="172.16.2.20")


def test_doctor_with_an_interface_name_does_not_warn(tmp_path, resolver, monkeypatch):
    resolver["eth0"] = "172.16.2.20"
    d = doctor_ip(tmp_path, True, monkeypatch, bind="eth0")
    assert d["bind address"].status == "ok" and "eth0" in d["bind address"].detail


# ── `ainode gpus` ─────────────────────────────────────────────────────────────────────────────────
def test_gpus_command_prints_a_block_and_changes_nothing(tmp_path, machine, monkeypatch, capsys):
    sysd, devd = add_gpu(machine, 128, "8086", "0416", "0000:00:02.0")
    add_gpu(machine, 129, "1002", "67df", "0000:03:00.0", card=1)
    real = gpudetect.detect
    monkeypatch.setattr(gpudetect, "detect", lambda *a: real(sysd, devd))
    cfg = write_config(tmp_path, gpus={})
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert main(["gpus", "--config", str(cfg)]) == 0
    out = capsys.readouterr().out
    assert "NOT USABLE" in out and "found, not configured" in out and "backend: vulkan" in out and "nothing was changed" in out
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


def test_gpus_command_without_a_config_or_a_gpu(tmp_path, machine, monkeypatch, capsys):
    monkeypatch.setattr(gpudetect, "detect", lambda *a: [])
    assert main(["gpus", "--config", str(tmp_path / "missing.yaml")]) == 0
    assert "runs models on the cpu" in capsys.readouterr().out


# ── which interface can wake this node ────────────────────────────────────────────────────────────
@pytest.fixture
def wake_sys(tmp_path):
    base = tmp_path / "s" / "class" / "net"
    def nic(name, mac, kind, wakeup=None):
        d = base / name
        d.mkdir(parents=True)
        (d / "address").write_text(mac + "\n")
        (d / "operstate").write_text("up\n")
        (d / "type").write_text("1\n")
        if kind != "virtual":
            (d / "device" / "power").mkdir(parents=True)
            if wakeup:
                (d / "device" / "power" / "wakeup").write_text(wakeup + "\n")
        if kind == "wireless":
            (d / "wireless").mkdir()
    nic("lo", "00:00:00:00:00:00", "virtual")
    nic("eno1", "aa:aa:aa:aa:aa:01", "wired", "enabled")
    nic("wlp2s0", "aa:aa:aa:aa:aa:02", "wireless", "enabled")
    nic("wwan0", "aa:aa:aa:aa:aa:03", "wired", "enabled")
    nic("docker0", "02:42:00:00:00:01", "virtual")
    nic("eno2", "aa:aa:aa:aa:aa:05", "wired")
    return tmp_path / "s"


def test_only_a_wired_interface_that_can_wake_is_a_wake_path(wake_sys):
    ident = identity.collect(FakeExecutor({identity_argv: ok(identity_argv, dyn_ip(False))}), wake_sys)
    by = {i["name"]: i for i in ident["interfaces"]}
    assert [by[n]["medium"] for n in ("eno1", "wlp2s0", "wwan0", "docker0", "eno2")] == ["wired", "wireless", "modem", "virtual", "wired"]
    assert [p["interface"] for p in ident["wake_paths"]] == ["eno1"]
    assert ident["wake_paths"][0]["mac"] == "aa:aa:aa:aa:aa:01" and ident["wake_paths"][0]["wake_on_lan_enabled"] is True
    assert "wifi" in by["wlp2s0"]["wake"]["reason"] and "modem" in by["wwan0"]["wake"]["reason"] and by["eno2"]["wake"]["can_wake_node"] is False
    assert all("aa:aa:aa:aa:aa:0" + n not in json.dumps(ident["wake_paths"]) for n in "235")


# ── node_suspend ──────────────────────────────────────────────────────────────────────────────────
def suspend_service(make_service, hermetic_machine, wake_sys, **kw):
    ex = FakeExecutor(handler=lambda argv: ok(argv))
    svc = make_service(ex, **kw)
    later = []
    svc._run_later = lambda delay, fn: later.append((delay, fn))
    svc._inventory_roots["sys"] = wake_sys
    return svc, ex, later


def test_node_suspend_runs_the_exact_command_after_the_answer_and_audits_it(make_service, hermetic_machine, wake_sys):
    svc, ex, later = suspend_service(make_service, hermetic_machine, wake_sys, suspend_enabled=True)
    r = svc.dispatch("node_suspend", {}, "t")
    assert r["suspending_in_seconds"] == 5.0 and r["can_be_woken"] is True and [p["interface"] for p in r["wake_paths"]] == ["eno1"] and "warning" not in r
    assert SUSPEND_COMMAND == ["sudo", "-n", "/usr/bin/systemctl", "suspend"]
    assert not any(list(a) == SUSPEND_COMMAND for a in (c[0] if isinstance(c, tuple) else c for c in ex.calls))      # nothing yet: after the answer
    assert len(later) == 1 and later[0][0] == 5.0
    later[0][1]()
    assert [list(c) for c in ex.calls].count(SUSPEND_COMMAND) == 1
    log = [json.loads(line) for line in svc.audit.path.read_text().splitlines()]
    assert [e["action"] for e in log][-2:] == ["node_suspend", "node_suspend.run"] and log[-1]["ok"] is True


def test_node_suspend_warns_when_nothing_can_wake_the_node(make_service, hermetic_machine, tmp_path):
    svc = make_service(FakeExecutor(handler=lambda argv: ok(argv)), suspend_enabled=True)
    svc._run_later = lambda delay, fn: None
    r = svc.dispatch("node_suspend", {}, "t")
    assert r["can_be_woken"] is False and "warning" in r and r["wake_paths"] == []


def test_node_suspend_is_off_by_default_and_nothing_is_run(make_service, hermetic_machine):
    """Some boards never resume from sleep (NODE_B): the owner must turn it on with suspend_enabled: true."""
    ex = FakeExecutor(handler=lambda argv: ok(argv))
    svc = make_service(ex)
    later = []
    svc._run_later = lambda delay, fn: later.append(fn)
    with pytest.raises(PermissionDenied, match="suspend is off"):
        svc.dispatch("node_suspend", {}, "t")
    assert later == [] and ex.calls == []                          # not even the containers were stopped


def test_node_suspend_is_refused_in_read_only_and_takes_no_arguments(make_service, hermetic_machine):
    svc = make_service(mode="read_only")
    with pytest.raises(PermissionDenied):
        svc.dispatch("node_suspend", {}, "t")
    svc2 = make_service()
    svc2._run_later = lambda delay, fn: None
    with pytest.raises(Exception):
        svc2.dispatch("node_suspend", {"command": "reboot"}, "t")


def test_a_card_the_config_does_not_use_is_listed_but_not_enabled(make_service, hermetic_machine):
    """The page once showed only the cards in `gpus`: a third card the owner had not added was invisible. It is listed now, and config.yaml is not changed."""
    add_gpu(hermetic_machine, 128, "1002", "67df", "0000:03:00.0", card=1, kfd=True)
    add_gpu(hermetic_machine, 129, "1002", "67df", "0000:04:00.0", card=2, kfd=True)
    svc = make_service(gpus={"0": ["/dev/dri/renderD128"]})
    extra = svc._gpus_not_configured()
    assert [g["render_node"] for g in extra] == ["/dev/dri/renderD129"] and extra[0]["pci_address"] == "0000:04:00.0"
    assert "1" not in svc.config.gpus and set(svc.config.gpus) == {"0"}
    assert make_service(gpus={"0": ["/dev/dri/renderD128"], "1": ["/dev/dri/renderD129"]})._gpus_not_configured() == []
