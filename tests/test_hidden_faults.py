"""Faults that show only when something else goes wrong: a shutdown during a load, a clock that jumps, a power cut, docker that refuses, two calls at once."""
import json
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest
import yaml

from ainode import hwconfig, pciemon
from ainode.audit import AuditLog
from ainode.benchmark import Results
from ainode.config import ConfigError, load_config
from ainode.gpudetect import with_serials
from ainode.heat import AlertMemory
from ainode.history import History
from ainode.jobs import JobManager
from ainode.launcher import LaunchError, ProfileLoadFailed
from ainode.service import POWEROFF_COMMAND_SYSTEMD
from ainode.shared import SharedDict
from ainode.trend import HOUR, Trend

from conftest import GPUS, CommandResult, FakeDocker, FakeExecutor, add_preset, add_profile, ok, write_config

PAGE = Path(__file__).resolve().parent.parent / "src" / "ainode" / "web" / "index.html"
GONE = {**GPUS, "2": {"backend": "rocm", "devices": ["/dev/dri/card3", "/dev/dri/renderD130"], "installed": False}}
H0 = 500_000 * HOUR


# ── stopping ──────────────────────────────────────────────────────────────────────────────────
def test_two_shutdowns_and_one_cancel_leave_the_machine_on(make_service):
    ex, later = FakeExecutor(handler=lambda argv: ok(argv)), []
    svc = make_service(ex, power="systemd")
    svc._run_later = lambda delay, fn: later.append(fn)
    svc.dispatch("node_shutdown", {}, "t")
    svc.dispatch("node_shutdown", {}, "t")
    assert svc.dispatch("node_shutdown_cancel", {}, "t") == {"cancelled": True}
    for go in later:
        go()
    assert tuple(POWEROFF_COMMAND_SYSTEMD) not in ex.calls


@pytest.fixture
def two(tmp_path, make_service):
    ex = FakeDocker()
    write_config(tmp_path)
    add_preset(tmp_path, "a", 8099)
    add_preset(tmp_path, "b", 8098)
    return ex, make_service(ex).launcher


def test_a_shutdown_while_a_profile_loads_leaves_nothing_running(two):
    ex, launcher = two
    asked = []
    launcher._sleep = lambda s: asked or asked.append(launcher.stop_all())
    with pytest.raises(ProfileLoadFailed, match="shut down"):
        launcher.load_many([launcher.plan("a", "0"), launcher.plan("b", "1")])
    assert asked == [["ainode-a"]] and ex.running == {} and ex.runs() == ["ainode-a"]
    launcher._sleep = lambda s: None
    assert launcher.load(launcher.plan("a", "0"))["ready"]                    # the shutdown was cancelled: loads work again


def test_a_shutdown_while_docker_starts_the_container_takes_it_away(two):
    ex, launcher = two
    docker = ex.handler

    def handler(argv):
        r = docker(argv)
        if argv[:2] == ("docker", "run"):
            running, ex.running = ex.running, {}                              # stop_all looks a moment before the container shows up
            launcher.stop_all()
            ex.running = running
        return r
    ex.handler = handler
    with pytest.raises(LaunchError, match="shut down"):
        launcher.load(launcher.plan("a", "0"))
    assert ex.running == {}


def test_a_model_that_cannot_be_stopped_keeps_its_card(two):
    ex, launcher = two
    launcher.load(launcher.plan("a", "0"))
    docker = ex.handler
    ex.handler = lambda argv: CommandResult(argv, 1, "", "permission denied") if argv == ("docker", "rm", "-f", "ainode-a") else docker(argv)
    with pytest.raises(LaunchError, match="could not stop ainode-a.*permission denied"):
        launcher.load(launcher.plan("b", "0"))
    assert list(ex.running) == ["ainode-a"] and launcher.stop_all() == []
    with pytest.raises(LaunchError, match="permission denied"):
        launcher.stop_names(["ainode-a"])


# ── cards ─────────────────────────────────────────────────────────────────────────────────────
def card(render, node, serial=None):
    return {"render_node": f"/dev/dri/renderD{render}", "card_node": f"/dev/dri/card{node}", "pci_address": None, "vendor": "AMD", "vendor_id": "1002", "device_id": "66a1",
            "suggested_backend": "rocm", "usable": None, "reason": "", "unique_id": serial}


A, B, C, D = "aaaaaaaa1", "bbbbbbbb2", "123456789", "dddddddd4"               # C: digits only, it must not become a number in the YAML


def test_the_middle_card_is_taken_out_and_the_others_keep_their_numbers(tmp_path):
    path = write_config(tmp_path, gpus={"0": ["/dev/dri/card0", "/dev/dri/renderD128"], "1": ["/dev/dri/card1", "/dev/dri/renderD129"], "2": ["/dev/dri/card2", "/dev/dri/renderD130"]})
    hwconfig.write(path, [card(128, 0, A), card(129, 1, B), card(130, 2, C)])       # the serials are written while every card is there
    hwconfig.write(path, [card(128, 0, A), card(129, 1, C)])                        # B is out: the kernel gave its device files to C
    cfg = load_config(path)
    assert cfg.absent_cards() == {"1"} and cfg.gpus == {"0": ("/dev/dri/card0", "/dev/dri/renderD128"), "1": (), "2": ("/dev/dri/card1", "/dev/dri/renderD129")}
    assert cfg.spec_for("2").unique_id == C
    assert not hwconfig.write(path, [card(128, 0, A), card(129, 1, C)]).changed
    back = hwconfig.write(path, [card(128, 0, A), card(129, 1, D), card(130, 2, C)])       # another card in the same slot takes over the number
    cfg = load_config(path)
    assert not cfg.absent_cards() and cfg.spec_for("1").unique_id == D and cfg.gpus["2"][1] == "/dev/dri/renderD130" and not back.added
    assert any(f"serial {D} in the place of {B}" in u for u in back.updated)


def test_the_serial_is_read_from_the_driver_and_checked_in_the_config(tmp_path):
    device = tmp_path / "bus/pci/devices/0000:43:00.0"
    device.mkdir(parents=True)
    (device / "unique_id").write_text("c30a40e1732c7312\n")
    assert [g["unique_id"] for g in with_serials([{"pci_address": "0000:43:00.0"}, {"pci_address": None}], tmp_path)] == ["c30a40e1732c7312", None]
    with pytest.raises(ConfigError, match="unique_id must be the card's serial in quotes"):
        load_config(write_config(tmp_path, gpus={"0": {"backend": "rocm", "devices": ["/dev/dri/renderD128"], "unique_id": 12345678}}))


def test_a_profile_on_both_is_loaded_when_every_installed_card_has_it(tmp_path, make_service):
    ex = FakeDocker()
    write_config(tmp_path, gpus=GONE)
    add_preset(tmp_path, "m", 8099)
    add_profile(tmp_path, "p", [{"preset": "m", "gpu": "both"}])
    svc = make_service(ex, gpus=GONE, profiles_dir=str(tmp_path / "profiles"))
    assert [p["loaded"] for p in svc.profile_list()] == [False]
    svc.launcher.load(svc.launcher.plan("m", "both"))
    assert [p["loaded"] for p in svc.profile_list()] == [True]


def test_a_command_preset_that_names_a_card_that_is_not_there_does_not_hide_the_node(tmp_path, make_service):
    write_config(tmp_path, gpus=GONE)
    (tmp_path / "presets" / "c.yaml").write_text(yaml.safe_dump({"id": "c", "description": "d", "port": 8100, "gpus": {"both": {}, "0,5": {}, "2": {}},
                                                                 "command": {"start": ["/a"], "stop": ["/b"]}}))
    svc = make_service(FakeDocker(), gpus=GONE)
    svc.launcher._command_answers = lambda preset: True
    assert [(c["name"], c["gpus"]) for c in svc.dispatch("node_status", {}, "t")["containers"]] == [("ainode-c", ["0", "1"])]


# ── the clock ─────────────────────────────────────────────────────────────────────────────────
class Clock:
    def __init__(self, at):
        self.at = at

    def __call__(self):
        return self.at


@pytest.mark.parametrize("restart", [False, True])
def test_the_hourly_summary_goes_on_after_a_clock_that_was_ahead(tmp_path, restart):
    clock = Clock(H0 + 720 * HOUR)
    make = lambda: History(600, 6 * 24, clock=clock, path=tmp_path / "h.jsonl", trend=Trend(tmp_path / "t.jsonl", clock=clock, doubt_hours=6), doubt_hours=6)     # noqa: E731
    h = make()

    def run(hours):
        for _ in range(hours * 6):
            h.record({"x": 1})
            clock.at += 600
    run(12)
    clock.at = H0                                                             # set right: a month of lines "in the future"
    h = make() if restart else h
    run(5)
    assert h.trend.read(by="hour")["periods"] == []                           # not known yet which clock was wrong
    run(20)
    good = [r["t"] for r in map(json.loads, (tmp_path / "t.jsonl").read_text().splitlines()) if r["t"] < H0 + 100 * HOUR]
    assert good == [H0 + n * HOUR for n in range(24)]                         # none lost, none twice, the hours of the doubt too
    assert len(h.trend.read(by="hour")["periods"]) == 24


def test_pcie_errors_are_seen_after_a_clock_that_was_ahead(tmp_path):
    device, clock = tmp_path / "bus/pci/devices/0000:01:00.0", Clock(H0 + 720 * HOUR)
    device.mkdir(parents=True)
    counter = device / "aer_dev_correctable"
    counter.write_text("TOTAL_ERR_COR 0\n")
    tracker = pciemon.AerTracker(tmp_path, clock=clock, path=tmp_path / "p.jsonl")
    tracker.poll()
    clock.at = H0
    assert tracker.poll() and not tracker.poll()
    counter.write_text("TOTAL_ERR_COR 500\n")
    clock.at += HOUR
    assert "500 correctable" in tracker.warnings()[0]
    assert len((tmp_path / "p.jsonl").read_text().splitlines()) == 2


# ── files ─────────────────────────────────────────────────────────────────────────────────────
def test_the_speed_test_after_a_power_cut_is_kept(tmp_path):
    path = tmp_path / "b.jsonl"
    path.write_text('{"preset":"a"}\n{"preset":"b","ti')
    results = Results(path)
    results.add({"preset": "c"})
    results.add({"preset": "d"})
    assert [r["preset"] for r in results.read()] == ["a", "c", "d"]


def test_the_tail_of_the_audit_shows_a_command_with_a_line_separator_in_it(tmp_path):
    log = AuditLog(tmp_path / "a.jsonl")
    for command in ("one", "two\u2028\u0085three", "four"):
        log.record(source="t", action="shell_run", args={"command": command}, ok=True)
    assert [r["args"]["command"] for r in log.tail(2)] == ["two\u2028\u0085three", "four"]


def test_a_damaged_alarm_is_left_out_and_the_good_ones_come_back():
    good = {"alarm": "gpu0.hot", "level": "crit", "text": "hot", "first": 990, "last": 995, "times": 1}
    memory = AlertMemory(3600, 60, lambda event, over: None, clock=lambda: 1000)
    memory.restore([{**good, "last": None}, {**good, "alarm": ["x"]}, {**good, "value": "many"}, {**good, "first": "x"}, "text", good])
    assert [e["alarm"] for e in memory.recent()] == ["gpu0.hot"] and memory.warnings()


# ── at the same time ──────────────────────────────────────────────────────────────────────────
def test_an_entry_added_while_somebody_reads_does_not_break_the_reader(make_service):
    svc = make_service(FakeDocker())
    assert all(isinstance(d, SharedDict) for d in (svc.presets, svc.launcher.presets, svc.profiles, svc._gpu_use))
    shared = SharedDict({n: n for n in range(5)})
    for name, loop in {"iter": lambda: iter(shared), "keys": shared.keys, "values": shared.values, "items": shared.items}.items():
        for n, _ in enumerate(loop()):
            shared[f"{name} {n}"] = n
    errors, interval = [], sys.getswitchinterval()

    def status():
        try:
            for _ in range(300):
                svc._gpu_use.update({f"ainode-{i}": None for i in range(5)})
                svc._model_warnings()
        except Exception as e:                                                # noqa: BLE001
            errors.append(e)
    svc.launcher.containers = lambda running_only=False: []
    threads = [threading.Thread(target=status) for _ in range(4)]
    sys.setswitchinterval(1e-6)
    try:
        [t.start() for t in threads]
        [t.join() for t in threads]
    finally:
        sys.setswitchinterval(interval)
    assert not errors


def test_a_running_job_is_not_forgotten_however_many_come_after_it():
    jobs, end = JobManager(keep=5), threading.Event()
    long = jobs.start("long", lambda progress: end.wait(10) and "end")
    for _ in range(20):
        jobs.start("short", lambda progress: 1).done.wait(5)
    assert jobs.result(long.id, 0)["state"] == "running"
    end.set()
    assert jobs.result(long.id, 5)["result"] == "end"


# ── the page ──────────────────────────────────────────────────────────────────────────────────
@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_every_stop_button_stops_the_model_it_names(tmp_path):
    script = re.search(r"<script>(.*?)</script>", PAGE.read_text(encoding="utf-8"), re.S)[1]
    part = lambda a, b: script[script.index(a):script.index(b, script.index(a))]                 # noqa: E731
    run = tmp_path / "stop.js"
    run.write_text('''
const mk = () => ({ children: [], on: {}, style: {}, append(...k) { this.children.push(...k); }, setAttribute() {}, addEventListener(e, f) { this.on[e] = f; } });
const document = { createElement: () => mk() }, calls = [], $ = () => null;
const ctlRun = (label, question, action, args) => calls.push([question, action, args.preset]);
''' + part("const el =", "\nconst gib") + "\n" + part("const CTL =", "async function ctlAct") + part("function ctlStops", "function ctlAbsent") + '''
const find = n => n && n.children ? [...(String(n.textContent).startsWith("Stop") ? [n] : []), ...n.children.flatMap(find)] : [];
const out = [];
for (const names of [[], ["A"], ["A", "B"]]) for (const allowed of [[{ id: "A" }], []]) {
  calls.length = 0;
  const stops = find(ctlSlot("cpu", "CPU", "", names.map(p => ({ preset: p, state: "running" })), allowed, true));
  stops.forEach(b => b.on.click());
  out.push([stops.map(b => b.textContent), calls.slice()]);
}
console.log(JSON.stringify(out));''', encoding="utf-8")
    r = subprocess.run(["node", str(run)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    none, one, both = [[], []], [["Stop"], [["Stop A on CPU?", "preset_stop", "A"]]], [["Stop A", "Stop B"], [["Stop A on CPU?", "preset_stop", "A"], ["Stop B on CPU?", "preset_stop", "B"]]]
    assert json.loads(r.stdout) == [none, none, one, one, both, both]
