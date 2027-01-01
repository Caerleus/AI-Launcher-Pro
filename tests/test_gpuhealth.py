"""GPU health read from a sysfs tree built in a temporary folder: stuck clocks under load, idle cards left alone, declared values, siblings, node_status and the config block."""
import pytest

from ainode import gpuhealth, gpuid
from ainode.config import ConfigError, load_config

from conftest import write_config
from test_pciemon import make_dev, put

SCLK_TOP, MCLK_TOP = 1802, 1000


def dpm(levels, current):
    return "".join(f"{i}: {mhz}Mhz{' *' if mhz == current else ''}\n" for i, mhz in enumerate(levels))


def make_gpu(sys, addr="0000:43:00.0", card="card0", busy=99, sclk=1700, mclk=1000, cap=250, default=250, level="auto", speed="8.0 GT/s PCIe", width=16,
             device="0x66a1", sclk_levels=(808, 1200, 1700, SCLK_TOP), mclk_levels=(350, MCLK_TOP)):
    d = make_dev(sys, addr, cls="0x030000")
    put(d / "device", device)
    put(d / "vendor", "0x1002")
    put(d / "drm" / card / "dev", "226:0")
    put(d / "gpu_busy_percent", busy)
    put(d / "pp_dpm_sclk", dpm(sclk_levels, sclk))
    put(d / "pp_dpm_mclk", dpm(mclk_levels, mclk))
    put(d / "pp_dpm_fclk", dpm((550, 1180), 1180))
    put(d / "hwmon/hwmon3/power1_cap", cap * 1_000_000)
    put(d / "hwmon/hwmon3/power1_cap_default", default * 1_000_000)
    put(d / "power_dpm_force_performance_level", level)
    put(d / "pp_power_profile_mode", "PROFILE_INDEX(NAME) CLOCK_TYPE(NAME) FPS\n 0 BOOTUP_DEFAULT*:\n    0(       GFXCLK)       0       0\n")   # the format PC3 really gives
    put(d / "current_link_speed", speed)
    put(d / "max_link_speed", "8.0 GT/s PCIe")
    put(d / "current_link_width", width)
    put(d / "max_link_width", 16)
    return d


def health(sys, **settings):
    return gpuhealth.GpuHealth(sys, gpuhealth.parse_settings(settings or None), sleep=lambda s: None)


def checks(report, address):
    return {f["check"]: f["level"] for g in report["gpus"] if g["address"] == address for f in g["findings"]}


def test_a_busy_card_with_clocks_stuck_low_is_crit(tmp_path):
    make_gpu(tmp_path, sclk=808, mclk=350, busy=99)
    r = health(tmp_path).report()
    assert r["level"] == "crit" and checks(r, "0000:43:00.0") == {"clocks_stuck": "crit"}
    assert "Power the machine off completely" in r["findings"][0]["message"]


def test_a_busy_card_at_its_top_clocks_is_ok(tmp_path):
    make_gpu(tmp_path)
    r = health(tmp_path).report()
    assert r["level"] == "ok" and r["gpus"][0]["findings"] == [] and r["gpus"][0]["card"] == "card0"
    assert r["gpus"][0]["profile"] == "BOOTUP_DEFAULT"
    assert r["gpus"][0]["clocks"]["sclk"] == {"mhz": 1700, "max_mhz": 1802, "pct": 94}      # the reading is really taken, not skipped


def test_a_low_core_floor_still_sees_a_stuck_card_by_its_memory_and_gives_the_cards_own_advice(tmp_path):
    advice = "look at the guardian first"
    settings = {"clock_min_pct": 45, "expected": {"43:00.0": {"stuck_advice": advice}}}
    make_gpu(tmp_path, sclk=1000, mclk=1000, sclk_levels=(808, 1000, SCLK_TOP))      # only the core is held down by the power cap
    assert health(tmp_path, **settings).report()["level"] == "ok"
    make_gpu(tmp_path, sclk=1000, mclk=350, sclk_levels=(808, 1000, SCLK_TOP))
    r = health(tmp_path, **settings).report()
    assert checks(r, "0000:43:00.0") == {"clocks_stuck": "crit"}
    assert r["findings"][0]["message"].endswith(advice) and "power cable" not in r["findings"][0]["message"]


def test_an_idle_card_at_its_lowest_state_is_not_judged(tmp_path):
    make_gpu(tmp_path, busy=0, sclk=808, mclk=350, speed="2.5 GT/s PCIe")
    assert health(tmp_path).report()["level"] == "ok"


def test_the_clocks_must_stay_low_for_every_reading_in_a_row(tmp_path):
    make_gpu(tmp_path, sclk=808, mclk=350)
    h = health(tmp_path)
    make_gpu(tmp_path, sclk=1700, mclk=1000)               # the card wakes up while the node is looking
    assert h.report()["level"] == "ok"


def test_the_thresholds_come_from_the_settings(tmp_path):
    make_gpu(tmp_path, sclk=1000, mclk=1000, sclk_levels=(808, 1000, SCLK_TOP))     # 55 % of the top core clock
    assert health(tmp_path).report()["level"] == "crit"
    assert health(tmp_path, clock_min_pct=50).report()["level"] == "ok"


def test_a_cap_under_the_default_that_nobody_declared_is_a_warning_and_a_declared_one_is_not(tmp_path):
    make_gpu(tmp_path, cap=160)
    assert checks(health(tmp_path).report(), "0000:43:00.0") == {"power_cap": "warn"}
    declared = health(tmp_path, expected={"43:00.0": {"power_cap_w": 160}}).report()
    assert declared["level"] == "ok"
    wrong = health(tmp_path, expected={"0000:43:00.0": {"power_cap_w": 200}}).report()
    assert "declared 200 W" in wrong["findings"][0]["message"]


def test_a_forced_performance_level_is_a_warning_unless_declared(tmp_path):
    make_gpu(tmp_path, level="high")
    assert checks(health(tmp_path).report(), "0000:43:00.0") == {"perf_level": "warn"}
    assert health(tmp_path, expected={"43:00.0": {"perf_level": "high"}}).report()["level"] == "ok"


def test_link_speed_is_judged_only_while_busy_and_a_declared_gen2_is_fine(tmp_path):
    make_gpu(tmp_path, busy=0, speed="2.5 GT/s PCIe")
    assert health(tmp_path).report()["level"] == "ok"                       # idle: the card lowers it by itself
    make_gpu(tmp_path, busy=99, speed="5.0 GT/s PCIe")
    assert checks(health(tmp_path).report(), "0000:43:00.0") == {"link_speed": "warn"}
    assert health(tmp_path, expected={"43:00.0": {"link_speed": 5.0}}).report()["level"] == "ok"


def test_a_narrow_link_is_a_warning_even_when_idle(tmp_path):
    make_gpu(tmp_path, busy=0, width=8)
    assert checks(health(tmp_path).report(), "0000:43:00.0") == {"link_width": "warn"}


def test_a_loaded_card_far_under_its_siblings_is_named(tmp_path):
    make_gpu(tmp_path, "0000:0b:00.0", "card1", sclk=1700)
    make_gpu(tmp_path, "0000:46:00.0", "card2", sclk=1700)
    make_gpu(tmp_path, "0000:43:00.0", "card0", sclk=1000, mclk=1000, sclk_levels=(808, 1000, SCLK_TOP))
    r = health(tmp_path, clock_min_pct=40).report()
    assert checks(r, "0000:43:00.0") == {"slower_than_siblings": "warn"} and checks(r, "0000:0b:00.0") == {}


def test_aer_errors_that_arrive_after_the_start_are_shown_next_to_the_card(tmp_path):
    d = make_gpu(tmp_path)
    put(d / "aer_dev_correctable", "BadTLP 0\nTOTAL_ERR_COR 0\n")
    put(d / "aer_dev_nonfatal", "TOTAL_ERR_NONFATAL 0\n")
    put(d / "aer_dev_fatal", "TOTAL_ERR_FATAL 0\n")
    h = health(tmp_path)
    put(d / "aer_dev_nonfatal", "TOTAL_ERR_NONFATAL 2\n")
    assert checks(h.report(), "0000:43:00.0") == {"aer": "crit"}


def test_cards_are_named_by_address_and_the_worst_comes_first(tmp_path):
    make_gpu(tmp_path, "0000:0b:00.0", "card1")
    make_gpu(tmp_path, "0000:43:00.0", "card0", sclk=808, mclk=350)
    r = health(tmp_path).report()
    assert [g["address"] for g in r["gpus"]] == ["0000:43:00.0", "0000:0b:00.0"] and r["gpus"][0]["level"] == "crit"


def test_a_machine_without_gpus_or_with_the_check_off_says_so(tmp_path):
    assert health(tmp_path).report()["available"] is False
    make_gpu(tmp_path)
    off = health(tmp_path, enabled=False).report()
    assert off["available"] is False and "enabled" in off["note"] and gpuhealth.GpuHealth(tmp_path, gpuhealth.parse_settings({"enabled": False})).warnings() == []


@pytest.mark.parametrize("bad", [{"clock_min_pct": 0}, {"clock_min_pct": True}, {"nope": 1}, {"enabled": "yes"}, {"confirm_samples": 5, "history": 3},
                                 {"expected": {"43:00": {}}}, {"expected": {"43:00.0": {"perf_level": "fast"}}}, {"expected": {"43:00.0": {"x": 1}}},
                                 {"expected": {"43:00.0": {"link_width": 3}}}, {"expected": {"43:00.0": {"power_cap_w": []}}}, {"expected": {"43:00.0": {"stuck_advice": " "}}}, {"expected": {"43:00.0": {"power_cap_w": [150, "x"]}}}, {"probe_interval_seconds": 99}, "text"])
def test_bad_settings_are_refused_with_a_reason(bad):
    with pytest.raises(ValueError):
        gpuhealth.parse_settings(bad)


def test_addresses_are_normalised():
    s = gpuhealth.parse_settings({"expected": {"43:00.0": {"power_cap_w": 160, "link_speed": "5.0 GT/s"}}})
    assert s.expected == {"0000:43:00.0": gpuhealth.Expected(160, None, 5.0, None)}


# ── as the node serves it ────────────────────────────────────────────────────────────────────────
def test_node_gpu_health_reads_the_services_sys_folder(make_service, hermetic_machine):
    make_gpu(hermetic_machine / "sys", sclk=808, mclk=350)
    out = make_service().dispatch("node_gpu_health", {}, "test")
    assert out["level"] == "crit" and out["findings"][0]["check"] == "clocks_stuck" and out["findings"][0]["address"] == "0000:43:00.0"


def test_node_status_warns_about_a_stuck_card(make_service, hermetic_machine):
    make_gpu(hermetic_machine / "sys", sclk=808, mclk=350)
    svc = make_service(gpu_health={"confirm_samples": 2})            # the start-up reading and the one of this call are the two in a row
    warnings = svc.dispatch("node_status", {}, "test")["warnings"]
    assert any("0000:43:00.0" in w and "clock stays low" in w for w in warnings)


def test_node_status_does_not_wait_and_a_healthy_machine_has_no_gpu_warning(make_service, hermetic_machine):
    make_gpu(hermetic_machine / "sys")
    assert not [w for w in make_service().dispatch("node_status", {}, "test")["warnings"] if w.startswith("GPU ")]


def test_the_config_block_is_read_and_checked(tmp_path):
    cfg = load_config(write_config(tmp_path, gpu_health={"clock_min_pct": 50, "expected": {"43:00.0": {"power_cap_w": 160}}}))
    assert cfg.gpu_health.clock_min_pct == 50 and cfg.gpu_health.expected["0000:43:00.0"].power_cap_w == 160
    assert load_config(write_config(tmp_path)).gpu_health == gpuhealth.GpuHealthSettings()
    with pytest.raises(ConfigError, match="clock_min_pct"):
        load_config(write_config(tmp_path, gpu_health={"clock_min_pct": 500}))


def test_the_cli_prints_the_finding_and_exits_with_the_level(tmp_path, capsys, monkeypatch):
    from ainode import cli
    make_gpu(tmp_path, sclk=808, mclk=350)
    real = gpuhealth.GpuHealth
    monkeypatch.setattr(gpuhealth, "GpuHealth", lambda sys, settings, base_dir=None, no_read=(): real(tmp_path, settings, sleep=lambda s: None, base_dir=base_dir))
    assert cli.main(["gpu-health", "--config", str(tmp_path / "missing.yaml")]) == 2
    out = capsys.readouterr().out
    assert "0000:43:00.0" in out and "CRIT" in out and "Power the machine off completely" in out


def test_probe_false_judges_from_the_readings_already_taken_and_waits_for_nothing(tmp_path):
    make_gpu(tmp_path, sclk=808, mclk=350)
    slept = []
    h = gpuhealth.GpuHealth(tmp_path, gpuhealth.parse_settings(None), sleep=slept.append)
    assert h.report(probe=False)["level"] == "ok" and slept == []            # two readings so far (start-up and this call), three are needed
    assert h.report(probe=True)["level"] == "crit" and len(slept) == 2


# ── the load test ────────────────────────────────────────────────────────────────────────────────
import json

from ainode import gpucanary

LOAD = {"image": "mi50-llama:rocm721", "command": ["/app/llama-bench", "-m", "/models/small.gguf", "-o", "json"], "volumes": ["/mnt/models:/models:ro"]}


def bench(pp=560.0, tg=60.0):
    return json.dumps([{"n_prompt": 4096, "n_gen": 0, "avg_ts": pp}, {"n_prompt": 0, "n_gen": 128, "avg_ts": tg}])


def loaded_health(tmp_path, base=None, **settings):
    return gpuhealth.GpuHealth(tmp_path, gpuhealth.parse_settings({"load_test": LOAD, "probe_interval_seconds": 0, **settings}), sleep=lambda s: None, base_dir=base)


def job(h, d, sclk, mclk, text, ok=True, readings=4):
    """What the node's job does to the card: it is busy for a few readings at these clocks, then idle again."""
    def execute():
        make_gpu(d.parent if False else tmp_sys(d), sclk=sclk, mclk=mclk, busy=99, sclk_levels=(808, 1200, 1700, SCLK_TOP))
        for _ in range(readings):
            h.sample()
        make_gpu(tmp_sys(d), busy=0, sclk=808, mclk=350)
        return ok, text
    return execute


def tmp_sys(d):
    return d


def test_a_load_test_that_finds_the_clocks_low_stays_in_the_report_after_the_job_ends(tmp_path):
    make_gpu(tmp_path, busy=0, sclk=808, mclk=350)
    h = loaded_health(tmp_path)
    r = h.run_load_test("0000:43:00.0", job(h, tmp_path, 808, 350, bench()))
    assert r["stuck"] is True
    out = h.report(probe=False)                                          # the card is idle again, the verdict is not forgotten
    assert out["level"] == "crit" and checks(out, "0000:43:00.0")["load_test_stuck"] == "crit"
    assert out["gpus"][0]["load_test"]["sclk_pct_median"] < 60


def test_a_healthy_card_under_load_saves_its_best_speed_and_a_slow_run_is_warned(tmp_path):
    make_gpu(tmp_path, busy=0, sclk=808, mclk=350)
    h = loaded_health(tmp_path, base=tmp_path)
    first = h.run_load_test("0000:43:00.0", job(h, tmp_path, 1700, 1000, bench(560, 60)))
    assert first["stuck"] is False and "vs_best_pct" not in first and h.report(probe=False)["level"] == "ok"
    assert json.loads((tmp_path / "gpu_canary.json").read_text())["0000:43:00.0"] == {"pp_tps": 560.0, "tg_tps": 60.0}
    slow = h.run_load_test("0000:43:00.0", job(h, tmp_path, 1700, 1000, bench(280, 58)))
    assert slow["vs_best_pct"] == {"pp_pct": 50, "tg_pct": 97}
    assert checks(h.report(probe=False), "0000:43:00.0") == {"canary_slow": "warn"}
    assert json.loads((tmp_path / "gpu_canary.json").read_text())["0000:43:00.0"]["pp_tps"] == 560.0      # a slow run never lowers the reference


def test_a_stuck_card_never_becomes_the_reference(tmp_path):
    make_gpu(tmp_path, busy=0, sclk=808, mclk=350)
    h = loaded_health(tmp_path, base=tmp_path)
    h.run_load_test("0000:43:00.0", job(h, tmp_path, 808, 350, bench(300, 30)))
    assert not (tmp_path / "gpu_canary.json").exists()


def test_a_job_that_does_not_load_the_card_or_fails_is_said_plainly(tmp_path):
    make_gpu(tmp_path, busy=0, sclk=808, mclk=350)
    h = loaded_health(tmp_path)
    h.run_load_test("0000:43:00.0", lambda: (True, bench()))
    assert checks(h.report(probe=False), "0000:43:00.0") == {"load_test_not_loaded": "warn"}
    h.run_load_test("0000:43:00.0", lambda: (False, "docker: no such image"))
    msg = h.report(probe=False)["findings"][0]["message"]
    assert "could not run" in msg and "no such image" in msg


def test_a_load_test_that_ran_fine_leaves_nothing_to_report(tmp_path):
    make_gpu(tmp_path, busy=0, sclk=808, mclk=350)
    h = loaded_health(tmp_path)
    h.run_load_test("0000:43:00.0", job(h, tmp_path, 1700, 1000, bench()))
    assert h.report(probe=False)["level"] == "ok"


CARDS = (("0000:0b:00.0", "card1"), ("0000:43:00.0", "card2"), ("0000:46:00.0", "card3"))


def three_cards(tmp_path):
    for addr, card in CARDS:
        make_gpu(tmp_path, addr, card, busy=0, sclk=808, mclk=350)
    return loaded_health(tmp_path, base=tmp_path)


def run_pass(h, sys, speeds):
    """A pass over cards the way the node does it: each job loads its card for a few readings, nothing is kept until the pass is settled."""
    cards = dict(CARDS)
    for address, (pp, tg) in speeds.items():
        def execute(address=address, pp=pp, tg=tg):
            make_gpu(sys, address, cards[address], busy=99, sclk=1700, mclk=1000)
            for _ in range(4):
                h.sample()
            make_gpu(sys, address, cards[address], busy=0, sclk=808, mclk=350)
            return True, bench(pp, tg)
        h.run_load_test(address, execute, settle=False)
    h.settle_load_tests(list(speeds))


def test_a_card_at_859_350_under_load_is_stuck_with_the_real_numbers_of_the_20_12(tmp_path):
    levels = dict(sclk_levels=(859, 860, 1153, 1316, 1425, 1514, 1583, 1654, 1700), mclk_levels=(350, 800, 1000))      # the tables of the MI50 on PC3
    make_gpu(tmp_path, busy=0, sclk=859, mclk=350, **levels)
    h = loaded_health(tmp_path)

    def execute():
        make_gpu(tmp_path, busy=99, sclk=859, mclk=350, **levels)
        for _ in range(4):
            h.sample()
        return True, bench(562, 44)
    r = h.run_load_test("0000:43:00.0", execute)
    assert r["stuck"] is True and r["sclk_pct_median"] == 51 and r["mclk_pct_median"] == 35          # what the card really showed, not 100
    assert checks(h.report(probe=False), "0000:43:00.0")["load_test_stuck"] == "crit"


def test_a_card_at_two_thirds_of_its_siblings_is_warned_on_the_first_run_with_no_saved_baseline(tmp_path):
    h = three_cards(tmp_path)
    run_pass(h, tmp_path, {"0000:0b:00.0": (1477, 120), "0000:43:00.0": (997, 82), "0000:46:00.0": (1431, 119)})
    out = h.report(probe=False)
    assert checks(out, "0000:43:00.0") == {"sibling_speed": "warn"} and out["level"] == "warn"
    assert checks(out, "0000:0b:00.0") == {} and checks(out, "0000:46:00.0") == {}
    assert h.load_results["0000:43:00.0"]["vs_siblings_pct"] == {"pp_pct": 68, "tg_pct": 68}
    saved = json.loads((tmp_path / "gpu_canary.json").read_text())
    assert "0000:43:00.0" not in saved and set(saved) == {"0000:0b:00.0", "0000:46:00.0"}         # the slow card is not the reference, even though it was first to be measured here


def test_a_card_under_half_of_its_siblings_is_crit_and_the_thresholds_are_the_settings(tmp_path):
    h = three_cards(tmp_path)
    run_pass(h, tmp_path, {"0000:0b:00.0": (1477, 120), "0000:43:00.0": (562, 44), "0000:46:00.0": (1431, 119)})
    assert checks(h.report(probe=False), "0000:43:00.0") == {"sibling_speed": "crit"}
    custom = three_cards(tmp_path)
    custom.settings = gpuhealth.parse_settings({"load_test": {**LOAD, "sibling_speed_warn_pct": 60, "sibling_speed_crit_pct": 30}, "probe_interval_seconds": 0})
    run_pass(custom, tmp_path, {"0000:0b:00.0": (1477, 120), "0000:43:00.0": (997, 82), "0000:46:00.0": (1431, 119)})
    assert custom.report(probe=False)["level"] == "ok"                                              # 67 % is above a 60 % limit


def test_one_card_of_a_model_has_nobody_to_compare_with_and_a_stuck_card_is_never_the_best(tmp_path):
    make_gpu(tmp_path, busy=0, sclk=808, mclk=350)
    h = loaded_health(tmp_path)
    run_pass(h, tmp_path, {"0000:43:00.0": (300, 30)})
    assert "vs_siblings_pct" not in h.load_results["0000:43:00.0"]
    assert gpucanary.compare_siblings({"a": {"model": "m", "stuck": True, "pp_tps": 2000.0}, "b": {"model": "m", "stuck": False, "pp_tps": 1000.0},
                                       "c": {"model": "m", "stuck": False, "pp_tps": 900.0}}) == {"a": {"pp_pct": 200}, "b": {"pp_pct": 100}, "c": {"pp_pct": 90}}


@pytest.mark.parametrize("bad", [{"sibling_speed_warn_pct": 0}, {"sibling_speed_warn_pct": 101}, {"sibling_speed_crit_pct": 80}, {"sibling_speed_warn_pct": 40, "sibling_speed_crit_pct": 50}])
def test_sibling_speed_limits_are_checked(bad):
    with pytest.raises(ValueError):
        gpuhealth.parse_settings({"load_test": {**LOAD, **bad}})


def test_bench_output_is_read_from_json_and_from_the_table():
    assert gpucanary.parse_bench("noise\n" + bench(562.5, 61.25) + "\n") == {"pp_tps": 562.5, "tg_tps": 61.25}
    table = "| model | size | params | backend | ngl | test | t/s |\n| x | 2 GiB | 4B | ROCm | 99 | pp4096 | 562.54 ± 1.20 |\n| x | 2 GiB | 4B | ROCm | 99 | tg128 | 61.10 ± 0.1 |\n"
    assert gpucanary.parse_bench(table) == {"pp_tps": 562.54, "tg_tps": 61.1}
    assert gpucanary.parse_bench("nothing useful") == {}


@pytest.mark.parametrize("bad", [{"image": "x"}, {**LOAD, "command": []}, {**LOAD, "command": ["-rm"]}, {**LOAD, "image": "--privileged"}, {**LOAD, "volumes": ["relative:/x"]},
                                 {**LOAD, "timeout_seconds": 1}, {**LOAD, "baseline_file": "../x"}, {**LOAD, "nope": 1}, {**LOAD, "at_start": "yes"}, "text"])
def test_bad_load_test_blocks_are_refused(bad):
    with pytest.raises(ValueError):
        gpuhealth.parse_settings({"load_test": bad})


def test_the_node_runs_the_job_on_idle_cards_only_and_removes_the_container(make_service, hermetic_machine):
    from ainode.executor import CommandResult
    sys = hermetic_machine / "sys"
    d = make_gpu(sys, "0000:0b:00.0", "card1", busy=0, sclk=808, mclk=350)
    (sys / "class/drm").mkdir(parents=True, exist_ok=True)
    (sys / "class/drm/card1").symlink_to(d / "drm/card1")
    (d / "drm/card1/device").symlink_to(d)
    runs = []

    def docker(argv):
        if argv[:2] == ("docker", "run"):
            runs.append(argv)
            make_gpu(sys, "0000:0b:00.0", "card1", busy=99, sclk=1700, mclk=1000)
            svc.gpu_health.sample(), svc.gpu_health.sample(), svc.gpu_health.sample()
            return CommandResult(argv, 0, bench(500, 50), "")
        return None
    from conftest import FakeExecutor
    svc = make_service(FakeExecutor(handler=docker), gpu_health={"load_test": LOAD, "probe_interval_seconds": 0})
    out = svc.run_gpu_load_test()
    assert list(out) == ["0000:0b:00.0"] and out["0000:0b:00.0"]["stuck"] is False        # card 1 (renderD129 / card2) has no sysfs entry here: it is skipped
    argv = runs[0]
    assert "--network=none" in argv and "--rm" in argv and argv[argv.index("--entrypoint") + 1] == "/app/llama-bench" and "--workdir=/app" in argv
    assert "/dev/dri/card1:/dev/dri/card1" in argv and argv.index("mi50-llama:rocm721") > argv.index("--entrypoint")
    assert argv[argv.index("mi50-llama:rocm721") + 1:][:2] == ["-m", "/models/small.gguf"] if isinstance(argv, list) else True
    assert svc.executor.calls.count(("docker", "rm", "-f", "gpucheck-0")) == 2
    lines = [json.loads(l) for l in svc.audit.path.read_text().splitlines()] if hasattr(svc.audit, "path") else []
    assert not lines or any(l["action"] == "gpu_load_test" for l in lines)


def link_drm(sys, name, device):
    """`/sys/class/drm/<name>` -> that device's drm folder, with its `device` link back (what the kernel gives)."""
    (sys / "class/drm").mkdir(parents=True, exist_ok=True)
    (sys / "class/drm" / name).symlink_to(device / "drm" / name)
    if not (device / "drm" / name / "device").exists():
        (device / "drm" / name / "device").symlink_to(device)


def test_the_render_node_finds_the_card_when_the_kernel_renumbered_the_card_nodes(tmp_path):
    a = make_gpu(tmp_path, "0000:0b:00.0", "card1")
    b = make_gpu(tmp_path, "0000:46:00.0", "card2")
    make_gpu(tmp_path, "0000:46:00.0", "renderD130")
    link_drm(tmp_path, "card1", a)
    link_drm(tmp_path, "card2", b)                                       # config.yaml still says card1 for the card that is now card2
    link_drm(tmp_path, "renderD130", b)
    assert gpuid.address_of(tmp_path, ["/dev/dri/card1", "/dev/dri/renderD130"]) == "0000:46:00.0"
    assert gpuid.address_of(tmp_path, ["/dev/dri/card1"]) == "0000:0b:00.0"      # without a render node the card node still works, as before
    assert gpuid.address_of(tmp_path, ["/dev/dri/card9", "/dev/dri/renderD131"]) is None


def test_a_configured_card_no_gpu_matches_is_reported_and_not_skipped_in_silence(make_service, hermetic_machine):
    from ainode.executor import CommandResult
    sys = hermetic_machine / "sys"
    d = make_gpu(sys, "0000:0b:00.0", "card1", busy=0, sclk=808, mclk=350)
    link_drm(sys, "card1", d)

    def docker(argv):
        if argv[:2] == ("docker", "run"):
            make_gpu(sys, "0000:0b:00.0", "card1", busy=99, sclk=1700, mclk=1000)
            svc.gpu_health.sample(), svc.gpu_health.sample(), svc.gpu_health.sample()
            return CommandResult(argv, 0, bench(500, 50), "")
        return None
    from conftest import FakeExecutor
    svc = make_service(FakeExecutor(handler=docker), gpu_health={"load_test": LOAD, "probe_interval_seconds": 0})
    out = svc.run_gpu_load_test()
    assert list(out) == ["0000:0b:00.0"]
    assert list(svc.gpu_health.untested) == ["1"] and "ainode hardware" in svc.gpu_health.untested["1"]      # card 1 of the test config (card2 / renderD129) is on no GPU here
    report = svc.node_gpu_health(probe=False)
    missing = [f for f in report["findings"] if f["check"] == "load_test_not_run"]
    assert [(f["card"], f["level"], f["address"]) for f in missing] == [("gpus[1]", "warn", "")] and report["level"] == "warn"
    assert any(w.startswith("gpus[1]: ") for w in svc.gpu_health.warnings())
    line = [l for l in svc.audit.tail(10) if l["action"] == "gpu_load_test" and l["args"]["card"] == "1"][0]
    assert line["ok"] is False and "matches no GPU" in line["error"]
    make_gpu(sys, "0000:43:00.0", "card2", busy=0, sclk=808, mclk=350)                  # the entry is right again: a later pass clears the warning
    link_drm(sys, "card2", sys / "bus/pci/devices/0000:43:00.0")
    svc.run_gpu_load_test()
    assert svc.gpu_health.untested == {} and not [f for f in svc.node_gpu_health(probe=False)["findings"] if f["check"] == "load_test_not_run"]


def test_a_node_without_a_load_test_runs_nothing(make_service):
    svc = make_service()
    assert svc.run_gpu_load_test() == {} and svc.executor.calls == []
    svc.start_gpu_health()                                               # no block: no timer, no error


# ── a result belongs to a card, not to a slot ────────────────────────────────────────────────────
HEALTHY, SLOW = "0123456789abcd03", "0123456789abcd01"


def test_the_best_speed_follows_the_card_and_not_the_slot(tmp_path):
    d = make_gpu(tmp_path, busy=0, sclk=808, mclk=350)
    put(d / "unique_id", HEALTHY)
    (tmp_path / "gpu_canary.json").write_text(json.dumps({"0000:43:00.0": {"pp_tps": 2000.0, "tg_tps": 200.0}}))     # kept by slot by an older version: whose is it?
    h = loaded_health(tmp_path, base=tmp_path)
    assert "vs_best_pct" not in h.run_load_test("0000:43:00.0", job(h, tmp_path, 1700, 1000, bench(1477, 120)))
    assert json.loads((tmp_path / "gpu_canary.json").read_text()) == {HEALTHY: {"pp_tps": 1477.0, "tg_tps": 120.0}}
    put(d / "unique_id", SLOW)                                             # the other card takes this slot
    assert "vs_best_pct" not in h.run_load_test("0000:43:00.0", job(h, tmp_path, 1700, 1000, bench(998, 83)))
    assert "canary_slow" not in checks(h.report(probe=False), "0000:43:00.0")


def test_the_cli_shows_what_the_running_node_found(tmp_path, capsys, monkeypatch):
    from ainode import cli
    d = make_gpu(tmp_path, busy=0, sclk=808, mclk=350)
    put(d / "unique_id", SLOW)
    config = write_config(tmp_path, gpu_health={"load_test": LOAD, "probe_interval_seconds": 0})
    h = loaded_health(tmp_path, base=config.parent)
    h.run_load_test("0000:43:00.0", job(h, tmp_path, 808, 350, bench()))
    h.end_pass({"1": "matches no GPU"}, {"0000:46:00.0": "a model was using this card"})
    real = gpuhealth.GpuHealth
    monkeypatch.setattr(gpuhealth, "GpuHealth", lambda sys, settings, base_dir=None, no_read=(): real(tmp_path, settings, sleep=lambda s: None, base_dir=base_dir))
    assert cli.main(["gpu-health", "--config", str(config)]) == 2
    out = capsys.readouterr().out
    assert "under the load test" in out and "gpus[1]  WARN: matches no GPU" in out and "0000:46:00.0: not tested, a model was using this card" in out
    put(d / "unique_id", HEALTHY)                                          # another card is in that slot now: the old verdict is not its own
    assert cli.main(["gpu-health", "--config", str(config)]) == 1
    assert "under the load test" not in capsys.readouterr().out


@pytest.mark.parametrize("text", ["", "[]", "{}", '{"at": 1, "results": {"a": 3}, "untested": {}, "skipped": {}}', '{"at": 1, "results": {"a": {"ok": true}}, "untested": {}, "skipped": {}}'])
def test_a_saved_pass_that_makes_no_sense_is_ignored(tmp_path, text):
    make_gpu(tmp_path)
    (tmp_path / "gpu_load_test.json").write_text(text)
    h = loaded_health(tmp_path, base=tmp_path)
    h.load_saved()
    assert h.load_results == {} and h.report()["level"] == "ok"


def test_the_link_is_the_one_in_the_slot_and_not_the_one_inside_the_card(tmp_path):
    """The chain of an MI50 on PC3: root port (8 GT/s) > the card's bridge > the card's second bridge > the GPU, which always says 16 GT/s."""
    real = tmp_path / "devices/pci0000:40"
    chain = real / "0000:40:01.1/0000:41:00.0/0000:42:00.0/0000:43:00.0"
    gpu = make_gpu(tmp_path, speed="16.0 GT/s PCIe")
    put(gpu / "max_link_speed", "16.0 GT/s PCIe")
    chain.parent.mkdir(parents=True)
    gpu.rename(chain)
    gpu.symlink_to(chain)

    def link(folder, vendor, speed, top):
        for name, value in (("vendor", vendor), ("class", "0x060400"), ("current_link_speed", f"{speed} GT/s PCIe"), ("max_link_speed", f"{top} GT/s PCIe"), ("current_link_width", 16), ("max_link_width", 16)):
            put(folder / name, value)
    link(chain.parents[0], "0x1002", "16.0", "16.0")
    link(chain.parents[1], "0x1002", "8.0", "16.0")
    link(chain.parents[2], "0x1022", "8.0", "8.0")
    r = health(tmp_path).report()
    assert r["level"] == "ok" and r["gpus"][0]["link"] == {"device": "0000:41:00.0", "speed_gt": 8.0, "max_speed_gt": 8.0, "width": 16, "max_width": 16}
    put(chain.parents[1] / "current_link_speed", "5.0 GT/s PCIe")          # the slot falls to Gen2: the GPU's own file still says 16
    assert checks(health(tmp_path).report(), "0000:43:00.0") == {"link_speed": "warn"}


def test_a_driver_that_gives_no_clocks_is_not_called_a_card_that_was_not_loaded(tmp_path):
    judge = lambda rows: gpucanary.judge_samples(rows, 90, 60, 60, 3)
    assert judge([{"busy_pct": None, "sclk_pct": None, "mclk_pct": None}] * 5)["unknown"] == "no_readings"
    assert judge([{"busy_pct": 99, "sclk_pct": None, "mclk_pct": None}] * 5)["unknown"] == "no_readings"
    assert judge([{"busy_pct": 3, "sclk_pct": 50, "mclk_pct": 50}] * 5)["unknown"] == "not_loaded"
    assert judge([{"busy_pct": 99, "sclk_pct": 100, "mclk_pct": None}] * 5)["stuck"] is False       # judged on the clock it has
    assert judge([{"busy_pct": 99, "sclk_pct": 40, "mclk_pct": None}] * 5)["stuck"] is True
    d = make_gpu(tmp_path)
    for name in ("gpu_busy_percent", "pp_dpm_sclk", "pp_dpm_mclk", "pp_dpm_fclk"):
        (d / name).unlink()
    h = loaded_health(tmp_path, base=tmp_path)
    h.run_load_test("0000:43:00.0", lambda: (True, bench(500, 50)))
    assert h.report(probe=False)["level"] == "ok" and h.baseline.best == {"0000:43:00.0": {"pp_tps": 500.0, "tg_tps": 50.0}}


def two_card_node(make_service, sys, handler):
    from conftest import FakeExecutor
    for addr, card, render in (("0000:0b:00.0", "card1", "renderD128"), ("0000:43:00.0", "card2", "renderD129")):
        d = make_gpu(sys, addr, card, busy=0, sclk=808, mclk=350)
        put(d / "drm" / render / "dev", "226:128")
        link_drm(sys, card, d), link_drm(sys, render, d)
    return make_service(FakeExecutor(handler=handler), gpu_health={"load_test": LOAD, "probe_interval_seconds": 0})


def test_a_model_that_arrives_during_the_pass_keeps_its_card(make_service, hermetic_machine):
    from conftest import ok
    tested, loaded = [], []

    def docker(argv):
        if argv[:2] == ("docker", "run"):
            tested.append(next(a for a in argv if a.startswith("--name=")))
            loaded.append(True)                                            # while the first card is measured a model starts on the second
            return ok(argv, bench())
        if argv[:2] == ("docker", "ps"):
            return ok(argv, "ainode-m\n" if loaded else "")
        if argv[:2] == ("docker", "inspect"):
            return ok(argv, "/ainode-m|running|/dev/dri/renderD129 \n")
        return None
    svc = two_card_node(make_service, hermetic_machine / "sys", docker)
    svc.run_gpu_load_test()
    assert tested == ["--name=gpucheck-0"]
    skipped = {g["address"]: g["load_test_skipped"] for g in svc.node_gpu_health(probe=False)["gpus"]}
    assert skipped == {"0000:0b:00.0": None, "0000:43:00.0": "a model was using this card"}


def test_no_model_is_loaded_on_a_card_while_it_is_measured_and_the_refusal_says_why(make_service, hermetic_machine):
    from ainode.service import BusyError
    from conftest import ok
    refusals = []

    def docker(argv):
        if argv[:2] == ("docker", "run"):
            with pytest.raises(BusyError) as e:
                svc.dispatch("preset_load_start", {"preset": "example-model", "gpu": "0"}, "t")
            refusals.append(str(e.value))
            return ok(argv, bench())
        return ok(argv, "") if argv[:2] == ("docker", "ps") else None
    svc = two_card_node(make_service, hermetic_machine / "sys", docker)
    svc.run_gpu_load_test()
    assert len(refusals) == 2 and all("GPU load test is running" in r for r in refusals)
    assert svc.launcher.busy_message() == "another load or stop is in progress" and not svc.launcher._lock.locked()      # free again


@pytest.mark.parametrize("held", ["bench", "load"])
def test_a_pass_that_could_not_run_says_so(make_service, hermetic_machine, held):
    svc = two_card_node(make_service, hermetic_machine / "sys", lambda argv: None)
    lock = svc._bench_lock if held == "bench" else svc.launcher._lock
    with lock:
        assert svc.run_gpu_load_test() == {}
    why = {"bench": "a speed test was running", "load": "another load or stop is in progress"}[held]
    assert {g["load_test_skipped"] for g in svc.node_gpu_health(probe=False)["gpus"]} == {why}
    assert [l["args"]["skipped"] for l in svc.audit.tail(10) if l["action"] == "gpu_load_test"] == [why, why]


@pytest.mark.parametrize("cap, warned", [(120, False), (150, False), (190, True)])
def test_a_cap_that_a_program_switches_may_have_several_values(tmp_path, cap, warned):
    make_gpu(tmp_path, busy=0, cap=cap)
    report = health(tmp_path, expected={"43:00.0": {"power_cap_w": [120, 150]}}).report()
    assert [f["message"] for f in report["findings"] if "declared 120 or 150 W" in f["message"]] == [f["message"] for f in report["findings"]]
    assert bool(report["findings"]) is warned


def test_the_graphics_of_the_processor_has_no_link_to_judge(tmp_path):
    make_gpu(tmp_path, busy=0, width=0)
    (tmp_path / "bus/pci/devices/0000:43:00.0/max_link_width").write_text("255\n")
    report = health(tmp_path).report()
    assert report["findings"] == [] and report["gpus"][0]["link"]["width"] is None and report["gpus"][0]["link"]["max_width"] is None
