"""PCIe AER counters read from a sysfs tree built in a temporary folder: devices found by looking, hourly deltas, restarts, warnings."""
from pathlib import Path

from ainode import pciemon


def put(path: Path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(text))


def counters(**kw) -> str:
    total = sum(kw.values())
    return "".join(f"{k} {v}\n" for k, v in kw.items()) + f"TOTAL_ERR_COR {total}\n"


def make_dev(sys: Path, addr: str, cls="0x060400", cor=None, nonfatal=None, fatal=None):
    d = sys / "bus/pci/devices" / addr
    put(d / "class", cls)
    put(d / "vendor", "0x1022")
    put(d / "device", "0x1453")
    if cor is not None:
        put(d / "aer_dev_correctable", counters(**cor))
    if nonfatal is not None:
        put(d / "aer_dev_nonfatal", f"TOTAL_ERR_NONFATAL {nonfatal}\n")
    if fatal is not None:
        put(d / "aer_dev_fatal", f"TOTAL_ERR_FATAL {fatal}\n")
    return d


class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t


def tracker(sys, **kw):
    clock = Clock()
    return pciemon.AerTracker(sys, clock=clock, **kw), clock


def test_parse_counters_skips_garbage_and_names_the_total():
    out = pciemon.parse_counters("RxErr 0\nBadTLP 96\nnot a counter\nA B\nTOTAL_ERR_COR 96\n")
    assert out == {"RxErr": 0, "BadTLP": 96, "total": 96}
    assert pciemon.parse_counters(None) == {}


def test_kind_of_class():
    assert pciemon.kind_of("0x030000") == "gpu"
    assert pciemon.kind_of("0x038000") == "gpu"
    assert pciemon.kind_of("0x010802") == "nvme"
    assert pciemon.kind_of("0x060400") == "bridge"
    assert pciemon.kind_of("zzz") == "other"
    assert pciemon.kind_of(None) == "other"


def test_devices_are_found_by_looking_and_those_without_aer_are_left_out(tmp_path):
    make_dev(tmp_path, "0000:40:01.1", cor={"BadTLP": 3}, nonfatal=0, fatal=0)
    make_dev(tmp_path, "0000:0b:00.0", cls="0x030000", cor={"Timeout": 1})
    make_dev(tmp_path, "0000:00:00.0")   # no aer files at all
    found = pciemon.read_devices(tmp_path)
    assert sorted(found) == ["0000:0b:00.0", "0000:40:01.1"]
    assert found["0000:0b:00.0"]["kind"] == "gpu"
    assert pciemon.totals(found["0000:40:01.1"]) == {"correctable": 3, "nonfatal": 0, "fatal": 0}


def test_no_pci_tree_gives_an_explained_empty_report(tmp_path):
    rep = pciemon.AerTracker(tmp_path).report()
    assert rep["available"] is False and rep["devices"] == [] and "AER" in rep["note"]


def test_first_sample_has_no_errors_in_the_last_hour_and_later_ones_count_the_difference(tmp_path):
    d = make_dev(tmp_path, "0000:40:01.1", cor={"BadTLP": 10})
    t, clock = tracker(tmp_path)
    assert t.poll() is True
    first = t.report()["devices"][0]
    assert first["since_boot"]["correctable"] == 10 and first["last_hour"]["correctable"] == 0
    clock.t += 3600
    put(d / "aer_dev_correctable", counters(BadTLP=35))
    assert t.poll() is True
    assert t.report()["devices"][0]["last_hour"]["correctable"] == 25


def test_polling_inside_the_interval_takes_no_new_sample(tmp_path):
    make_dev(tmp_path, "0000:40:01.1", cor={"BadTLP": 1})
    t, clock = tracker(tmp_path)
    assert t.poll() is True
    clock.t += 600
    assert t.poll() is False
    assert t.poll(force=True) is True


def test_a_counter_that_goes_down_after_a_restart_counts_from_zero(tmp_path):
    d = make_dev(tmp_path, "0000:40:01.1", cor={"BadTLP": 500})
    t, clock = tracker(tmp_path)
    t.poll()
    clock.t += 3600
    put(d / "aer_dev_correctable", counters(BadTLP=7))
    t.poll()
    assert t.report()["devices"][0]["last_hour"]["correctable"] == 7


def test_levels_ok_warn_crit(tmp_path):
    quiet = make_dev(tmp_path, "0000:01:00.0", cor={"BadTLP": 0}, nonfatal=0, fatal=0)
    noisy = make_dev(tmp_path, "0000:02:00.0", cor={"BadTLP": 0}, nonfatal=0, fatal=0)
    bad = make_dev(tmp_path, "0000:03:00.0", cor={"BadTLP": 0}, nonfatal=0, fatal=0)
    t, clock = tracker(tmp_path, warn_per_hour=20)
    t.poll()
    clock.t += 3600
    put(noisy / "aer_dev_correctable", counters(BadTLP=20))
    put(quiet / "aer_dev_correctable", counters(BadTLP=3))
    put(bad / "aer_dev_nonfatal", "TOTAL_ERR_NONFATAL 1\n")
    rep = t.report()
    by = {d["address"]: d["level"] for d in rep["devices"]}
    assert by == {"0000:01:00.0": "ok", "0000:02:00.0": "warn", "0000:03:00.0": "crit"}
    assert rep["level"] == "crit" and rep["devices"][0]["address"] == "0000:03:00.0"   # the worst first
    assert len(t.warnings()) == 2 and all("0000:01:00.0" not in w for w in t.warnings())


def test_the_window_keeps_only_the_samples_it_was_given_room_for(tmp_path):
    d = make_dev(tmp_path, "0000:40:01.1", cor={"BadTLP": 0})
    t, clock = tracker(tmp_path, window_hours=3)
    n = 0
    for _ in range(10):
        n += 5
        put(d / "aer_dev_correctable", counters(BadTLP=n))
        t.poll(force=True)
        clock.t += 3600
    assert t.report()["samples"] <= 4


def test_the_samples_survive_a_restart_through_the_file_and_a_bad_line_is_skipped(tmp_path):
    sysdir, record = tmp_path / "sys", tmp_path / "pcie.jsonl"
    d = make_dev(sysdir, "0000:40:01.1", cor={"BadTLP": 5})
    first, clock = tracker(sysdir, path=record)
    first.poll()
    clock.t += 3600
    put(d / "aer_dev_correctable", counters(BadTLP=30))
    first.poll()
    with record.open("a") as f:
        f.write("not json\n")
    second = pciemon.AerTracker(sysdir, clock=clock, path=record)           # the node restarted
    assert second.report()["samples"] >= 2
    assert second.report()["devices"][0]["last_hour"]["correctable"] == 25
    assert "not json" not in record.read_text()                              # the file was rewritten without it


def test_a_record_that_cannot_be_written_never_stops_the_tracker(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    make_dev(tmp_path / "sys", "0000:40:01.1", cor={"BadTLP": 1})
    t = pciemon.AerTracker(tmp_path / "sys", path=blocker / "sub" / "p.jsonl")
    assert t.poll() is True and t.report()["available"] is True
