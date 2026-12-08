"""Choosing an engine and a model: GPU families from the kernel, cards given as a list, and the preview/start actions with their checks."""
import os

import pytest

from ainode import gpuarch
from ainode.modelsearch import HeaderCache, search
from ainode.executor import CommandResult
from ainode.launcher import cards_for

from conftest import FakeDocker, GPUS3, ok, write_config
from test_model_search import make_gguf

SCAN_ROCM_906 = "VERSION=version: 1 (abc)\nBACKEND=rocm\nTARGET=gfx906\n"
SCAN_ROCM_1030 = "VERSION=version: 2 (def)\nBACKEND=rocm\nTARGET=gfx1030\n"
GB = 10**9


def build_sys(root, cards):
    """cards: {render node: (pci address, kfd gfx_target_version, vram bytes)} -> a tiny /sys with the kernel's files."""
    for node, (pci, version, vram) in cards.items():
        dev = root / "bus/pci/devices" / pci
        dev.mkdir(parents=True, exist_ok=True)
        (dev / "mem_info_vram_total").write_text(f"{vram}\n")
        drm = root / "class/drm" / node
        drm.mkdir(parents=True, exist_ok=True)
        os.symlink(dev, drm / "device")
        bus, rest = pci.split(":")[1:]
        dev_fn = rest.split(".")
        loc = (int(bus, 16) << 8) | (int(dev_fn[0], 16) << 3) | int(dev_fn[1])
        nodes = root / "class/kfd/kfd/topology/nodes"
        n = nodes / str(len(list(nodes.iterdir())) + 1 if nodes.exists() else 1)
        n.mkdir(parents=True, exist_ok=True)
        (n / "properties").write_text(f"cpu_cores_count 0\ngfx_target_version {version}\nlocation_id {loc}\ndomain 0\n")


@pytest.fixture
def machine(hermetic_machine):
    build_sys(hermetic_machine / "sys", {"renderD128": ("0000:0b:00.0", 100300, 16 * GB), "renderD129": ("0000:43:00.0", 90006, 16 * GB)})
    return hermetic_machine


class ScanDocker(FakeDocker):
    """FakeDocker that also answers the engine scan (docker run --entrypoint sh) per image, and fails a load with a given log."""

    def __init__(self, scans, **kw):
        super().__init__(**kw)
        self.scans, self.log, self.exited = scans, "loading...", False
        self.images = set(scans)

    def docker(self, argv):
        a = list(argv)
        if a[:2] == ["docker", "run"] and "--entrypoint" in a:
            image = a[a.index("-c") - 1]
            return ok(a, self.scans[image])
        if a[:2] == ["docker", "logs"]:
            return ok(a, self.log)
        if a[:2] == ["docker", "inspect"] and "{{.State.Status}}" in a:
            return ok(a, "exited\n" if self.exited else "running\n")
        return super().docker(argv)


def model(tmp_path, name="Big-Q4_K_M.gguf", arch="llama"):
    d = tmp_path / "models"
    d.mkdir(exist_ok=True)
    return str(make_gguf(d / name, arch=arch))


# ── the kernel's view of the cards ───────────────────────────────────────────────────
@pytest.mark.parametrize("version,name", [(90006, "gfx906"), (90010, "gfx90a"), (100300, "gfx1030"), (110000, "gfx1100"), (0, None), (-1, None)])
def test_gfx_names(version, name):
    assert gpuarch.gfx_name(version) == name


def test_cards_get_their_family_and_memory_from_sys(machine):
    c = gpuarch.cards({"0": ("/dev/dri/card1", "/dev/dri/renderD128"), "1": ("/dev/dri/renderD129",), "9": ("/dev/dri/renderD999",)}, machine / "sys")
    assert c["0"] == {"pci": "0000:0b:00.0", "family": "gfx1030", "vram_bytes": 16 * GB}
    assert c["1"]["family"] == "gfx906" and c["1"]["pci"] == "0000:43:00.0"
    assert c["9"] == {"pci": None, "family": None, "vram_bytes": None}                 # nothing known: never guessed


def test_a_machine_without_the_compute_driver_has_no_families(hermetic_machine):
    assert gpuarch.families_by_pci(hermetic_machine / "sys") == {}


# ── cards given as a list ──────────────────────────────────────────────────────────
def test_cards_for_accepts_a_set_of_cards():
    known = ["0", "1", "2"]
    assert cards_for("2,1", known) == ("1", "2")
    for bad in ("1,1", "1,7", "1,", "0,1,x"):
        with pytest.raises(Exception, match="gpu"):
            cards_for(bad, known)


# ── preview ───────────────────────────────────────────────────────────────────────
def svc_for(make_service, machine, tmp_path, scans=None, **cfg):
    docker = ScanDocker(scans or {"img906": SCAN_ROCM_906, "img1030": SCAN_ROCM_1030})
    svc = make_service(docker, engine_scan_unlisted=True, adhoc_port_start=8300, **cfg)
    return svc, docker


def test_preview_ok_on_a_matching_card(make_service, machine, tmp_path):
    f = model(tmp_path)
    svc, docker = svc_for(make_service, machine, tmp_path)
    r = svc.dispatch("model_load_preview", {"file": f, "image": "img906", "gpus": "1"}, "test")
    assert r["ok"] and r["errors"] == [] and r["cards"] == ["1"] and r["families"] == {"1": "gfx906"}
    assert r["preset"].startswith("adhoc-big-q4-k-m") and r["port"] == 8300 and r["context"] == 32768 and r["context_fit"] is True      # no context asked: the engine fits it, up to the trained one
    assert r["engine_can_run"]["targets"] == ["gfx906"]
    cmd = r["command"]
    assert "img906" in cmd and "--cache-type-k" in cmd and cmd[cmd.index("--cache-type-k") + 1] == "q8_0"
    assert not any(c[:2] == ("docker", "run") and "ainode-adhoc" in " ".join(c) for c in docker.calls)       # nothing started


def test_preview_refuses_another_gpu_family_and_names_both(make_service, machine, tmp_path):
    svc, _ = svc_for(make_service, machine, tmp_path)
    r = svc.dispatch("model_load_preview", {"file": model(tmp_path), "image": "img1030", "gpus": "1"}, "test")
    assert not r["ok"] and "gfx906" in r["errors"][0] and "gfx1030" in r["errors"][0]


def test_a_split_over_two_cards_checks_every_card(make_service, machine, tmp_path):
    build_sys(machine / "sys", {"renderD130": ("0000:46:00.0", 90006, 16 * GB)})
    svc = make_service(ScanDocker({"img906": SCAN_ROCM_906}), engine_scan_unlisted=True, gpus={**GPUS3})
    r = svc.dispatch("model_load_preview", {"file": model(tmp_path), "image": "img906", "gpus": "1,2"}, "test")
    assert r["ok"] and r["cards"] == ["1", "2"]
    r = svc.dispatch("model_load_preview", {"file": model(tmp_path), "image": "img906", "gpus": "0,1"}, "test")
    assert not r["ok"] and "card 0 is gfx1030" in r["errors"][0]


def test_a_model_larger_than_the_cards_is_refused_unless_experts_go_to_ram(make_service, machine, tmp_path):
    f = model(tmp_path)
    os.truncate(f, 40 * GB)
    svc, _ = svc_for(make_service, machine, tmp_path)
    r = svc.dispatch("model_load_preview", {"file": f, "image": "img906", "gpus": "1"}, "test")
    assert not r["ok"] and "will not fit" in r["errors"][0]
    r = svc.dispatch("model_load_preview", {"file": f, "image": "img906", "gpus": "1", "cpu_moe": True}, "test")
    assert r["ok"] and "-cmoe" in r["command"]


def test_context_cannot_exceed_what_the_model_was_trained_for(make_service, machine, tmp_path):
    svc, _ = svc_for(make_service, machine, tmp_path)
    r = svc.dispatch("model_load_preview", {"file": model(tmp_path), "image": "img906", "gpus": "1", "context": 65536}, "test")
    assert not r["ok"] and "32768" in r["errors"][0]


def test_only_models_the_search_lists_and_images_on_this_machine(make_service, machine, tmp_path):
    svc, _ = svc_for(make_service, machine, tmp_path)
    with pytest.raises(Exception, match="model_search"):
        svc.dispatch("model_load_preview", {"file": "/etc/passwd", "image": "img906", "gpus": "1"}, "test")
    with pytest.raises(Exception, match="not on this machine"):
        svc.dispatch("model_load_preview", {"file": model(tmp_path), "image": "nope:1", "gpus": "1"}, "test")


def test_an_unlisted_image_needs_the_owner_to_allow_it(make_service, machine, tmp_path):
    docker = ScanDocker({"img906": SCAN_ROCM_906})
    svc = make_service(docker)
    with pytest.raises(Exception, match="engine_scan_unlisted"):
        svc.dispatch("model_load_preview", {"file": model(tmp_path), "image": "img906", "gpus": "1"}, "test")


def test_a_file_that_is_not_a_gguf_is_an_error_not_a_crash(make_service, machine, tmp_path):
    d = tmp_path / "models"
    d.mkdir(exist_ok=True)
    (d / "junk.gguf").write_bytes(b"not a model")
    svc, _ = svc_for(make_service, machine, tmp_path)
    r = svc.dispatch("model_load_preview", {"file": str(d / "junk.gguf"), "image": "img906", "gpus": "1"}, "test")
    assert not r["ok"] and "not a readable GGUF" in r["errors"][0]


# ── start ─────────────────────────────────────────────────────────────────────────
def wait(svc, job_id):
    return svc.jobs.result(job_id, 5)


def test_start_loads_registers_a_preset_and_remembers_the_architecture(make_service, machine, tmp_path):
    f = model(tmp_path, arch="qwen3moe")
    docker = ScanDocker({"img906": SCAN_ROCM_906})
    svc = make_service(docker, engine_scan_unlisted=True, adhoc_port_start=8300)
    started = svc.dispatch("model_load_start", {"file": f, "image": "img906", "gpus": "1"}, "test")
    assert started["state"] == "started" and started["port"] == 8300 and started["preset"] in svc.presets
    res = wait(svc, started["job_id"])
    assert res["state"] == "done" and any(n.startswith("ainode-adhoc-") for n in docker.running)
    image_id = "abc123def456"
    assert svc.caps.architectures("img906", image_id) == {"qwen3moe": "ok"}
    again = svc.dispatch("model_load_start", {"file": f, "image": "img906", "gpus": "1"}, "test")
    assert again["port"] == 8300 and again["preset"] == started["preset"]             # the same model keeps its preset and its port
    stopped = svc.dispatch("preset_stop", {"preset": started["preset"]}, "test")
    assert not any(n.startswith("ainode-adhoc-") for n in docker.running) and stopped


def test_a_load_with_errors_is_refused_and_nothing_is_registered(make_service, machine, tmp_path):
    docker = ScanDocker({"img1030": SCAN_ROCM_1030})
    svc = make_service(docker, engine_scan_unlisted=True)
    before = set(svc.presets)
    with pytest.raises(Exception, match="gfx906"):
        svc.dispatch("model_load_start", {"file": model(tmp_path), "image": "img1030", "gpus": "1"}, "test")
    assert set(svc.presets) == before and not docker.running


def test_an_unknown_architecture_is_remembered_and_the_next_try_is_refused(make_service, machine, tmp_path):
    f = model(tmp_path, arch="flint")
    docker = ScanDocker({"img906": SCAN_ROCM_906})
    docker.log = "llama_model_load: error: unknown model architecture: 'flint'"
    svc = make_service(docker, engine_scan_unlisted=True, health=lambda h, p: False)
    started = svc.dispatch("model_load_start", {"file": f, "image": "img906", "gpus": "1"}, "test")
    assert wait(svc, started["job_id"])["state"] == "failed"
    assert svc.caps.architectures("img906", "abc123def456") == {"flint": "unsupported"}
    assert started["preset"] not in svc.presets                                      # the failed preset is not kept
    with pytest.raises(Exception, match="did not know the architecture"):
        svc.dispatch("model_load_start", {"file": f, "image": "img906", "gpus": "1"}, "test")


def test_the_port_skips_ports_the_presets_use(make_service, machine, tmp_path):
    svc, _ = svc_for(make_service, machine, tmp_path)
    taken = svc.presets["example-model"].port
    svc.config = svc.config.__class__(**{**svc.config.__dict__, "adhoc_port_start": taken})
    r = svc.dispatch("model_load_preview", {"file": model(tmp_path), "image": "img906", "gpus": "1"}, "test")
    assert r["port"] == taken + 1


def test_the_adhoc_settings_are_checked(tmp_path):
    from ainode.config import ConfigError, load_config
    for key, value in (("adhoc_port_start", 80), ("adhoc_context", 10), ("adhoc_cache_type", "Q8 0"), ("adhoc_port_start", True)):
        with pytest.raises(ConfigError, match=key):
            load_config(write_config(tmp_path, **{key: value}))
    cfg = load_config(write_config(tmp_path))
    assert (cfg.adhoc_port_start, cfg.adhoc_context, cfg.adhoc_cache_type) == (8200, 0, "q8_0")


def test_a_container_that_exits_fails_the_load_at_once_with_its_log(make_service, machine, tmp_path):
    docker = ScanDocker({"img906": SCAN_ROCM_906})
    docker.log, docker.exited = "error: unknown model architecture: 'flint'", True
    svc = make_service(docker, engine_scan_unlisted=True, health=lambda h, p: False)
    started = svc.dispatch("model_load_start", {"file": model(tmp_path, arch="flint"), "image": "img906", "gpus": "1"}, "test")
    r = wait(svc, started["job_id"])
    assert r["state"] == "failed" and "stopped on its own" in r["error"] and "unknown model architecture" in r["error"]


def test_a_container_that_is_just_slow_is_reported_as_not_ready(make_service, machine, tmp_path):
    docker = ScanDocker({"img906": SCAN_ROCM_906})
    svc = make_service(docker, engine_scan_unlisted=True, health=lambda h, p: False)
    started = svc.dispatch("model_load_start", {"file": model(tmp_path), "image": "img906", "gpus": "1"}, "test")
    assert "was not ready after" in wait(svc, started["job_id"])["error"]


def test_a_model_that_outlived_the_node_restart_can_still_be_stopped(make_service, machine):
    docker = ScanDocker({})
    docker.running["ainode-adhoc-old-model"] = "/dev/dri/renderD129 "              # loaded before the node restarted: its preset is gone
    svc = make_service(docker)
    assert "adhoc-old-model" not in svc.presets
    assert svc.dispatch("preset_stop", {"preset": "adhoc-old-model"}, "test")["stopped"] == "ainode-adhoc-old-model"
    assert not docker.running
    with pytest.raises(Exception, match="unknown preset"):
        svc.dispatch("preset_stop", {"preset": "adhoc-never-existed"}, "test")


# ── what can be loaded on the cards picked ─────────────────────────────────────────────
def options_service(make_service, machine, tmp_path):
    build_sys(machine / "sys", {"renderD130": ("0000:46:00.0", 90006, 16 * GB)})
    docker = ScanDocker({"img906": SCAN_ROCM_906, "img1030": SCAN_ROCM_1030, "never": SCAN_ROCM_906})
    svc = make_service(docker, engine_scan_unlisted=True, gpus={**GPUS3})
    for image, caps in (("img906", {"backend": "rocm", "targets": ["gfx906"], "version": None}), ("img1030", {"backend": "rocm", "targets": ["gfx1030"], "version": None})):
        svc.caps.set(image, "abc123def456", "/app/llama-server", caps)
    return svc


def test_options_without_a_card_list_everything_and_judge_nothing(make_service, machine, tmp_path):
    svc = options_service(make_service, machine, tmp_path)
    model(tmp_path)
    r = svc.dispatch("model_load_options", {}, "test")
    assert [c["card"] for c in r["cards"]] == ["0", "1", "2"] and r["cards"][1]["family"] == "gfx906"
    assert {i["image"]: i["usable"] for i in r["images"]} == {"img906": None, "img1030": None, "never": None}
    assert r["models"][0]["fits"] is None and r["vram_bytes"] is None


def test_options_show_what_can_run_on_the_card_and_where_it_can_grow(make_service, machine, tmp_path):
    svc = options_service(make_service, machine, tmp_path)
    model(tmp_path)
    r = svc.dispatch("model_load_options", {"gpus": "1"}, "test")
    by = {i["image"]: i for i in r["images"]}
    assert by["img906"]["usable"] is True and by["img906"]["also"] == ["2"]            # the other MI50, not the RX 6800
    assert by["img1030"]["usable"] is False and "gfx1030" in by["img1030"]["why"] and by["img1030"]["also"] == []
    assert by["never"]["usable"] is None                                                # never looked into: unknown, not refused
    assert svc.dispatch("model_load_options", {"gpus": "0"}, "test")["images"][1]["also"] == []


def test_options_mark_a_model_too_big_for_the_picked_cards(make_service, machine, tmp_path):
    svc = options_service(make_service, machine, tmp_path)
    big = model(tmp_path, "Big-Q4_K_M.gguf")
    os.truncate(big, 20 * GB)
    one = svc.dispatch("model_load_options", {"gpus": "1"}, "test")
    two = svc.dispatch("model_load_options", {"gpus": "1,2"}, "test")
    assert one["models"][0]["fits"] is False and one["vram_bytes"] == 16 * GB
    assert two["models"][0]["fits"] is True and two["vram_bytes"] == 32 * GB


def test_options_refuse_a_bad_card_choice(make_service, machine, tmp_path):
    svc = options_service(make_service, machine, tmp_path)
    for bad in ("7", "1,1"):
        with pytest.raises(Exception, match="gpu"):
            svc.dispatch("model_load_options", {"gpus": bad}, "test")


def test_options_hide_images_the_owner_did_not_allow(make_service, machine, tmp_path):
    svc = make_service(ScanDocker({"img906": SCAN_ROCM_906}))
    assert svc.dispatch("model_load_options", {}, "test")["images"] == []


# ── context, cache, MTP heads and files an engine cannot read ─────────────────────────────
def test_no_context_asked_lets_the_engine_fit_it_and_a_number_is_used_as_it_is(make_service, machine, tmp_path):
    svc, _ = svc_for(make_service, machine, tmp_path)
    f = model(tmp_path)
    auto = svc.dispatch("model_load_preview", {"file": f, "image": "img906", "gpus": "1"}, "test")
    cmd = auto["command"]
    assert cmd[cmd.index("--ctx-size") + 1] == "32768" and cmd[cmd.index("--ctx-size", cmd.index("--ctx-size") + 1) + 1] == "0"           # the node's own value, then the preset's 0: the last wins
    assert cmd[len(cmd) - 1 - cmd[::-1].index("-ngl") + 1] == "auto" and cmd[cmd.index("--fit-ctx") + 1] == "32768" and cmd[cmd.index("--fit-target") + 1] == "1024"   # the engine's fit needs -ngl auto (with 99 it gives up)
    fixed = svc.dispatch("model_load_preview", {"file": f, "image": "img906", "gpus": "1", "context": 16384}, "test")
    assert fixed["context_fit"] is False and fixed["context"] == 16384 and "0" != fixed["command"][fixed["command"].index("--ctx-size") + 1]
    assert svc.dispatch("model_load_preview", {"file": f, "image": "img906", "gpus": "1", "context": 0}, "test")["context_fit"] is True


@pytest.mark.parametrize("cache", ["f16", "q8_0", "q4_0"])
def test_the_cache_type_is_used_for_keys_and_values(make_service, machine, tmp_path, cache):
    svc, _ = svc_for(make_service, machine, tmp_path)
    r = svc.dispatch("model_load_preview", {"file": model(tmp_path), "image": "img906", "gpus": "1", "cache": cache}, "test")
    c = r["command"]
    assert r["cache"] == cache and c[c.index("--cache-type-k") + 1] == cache and c[c.index("--cache-type-v") + 1] == cache


def test_options_say_the_defaults(make_service, machine, tmp_path):
    svc, _ = svc_for(make_service, machine, tmp_path)
    assert svc.dispatch("model_load_options", {}, "test")["defaults"] == {"context": 0, "cache": "q8_0", "cache_ram": 0, "cache_ram_choices": [0, 2048, 8192, 16384]}


def mtp_model(tmp_path):
    from test_model_search import _kv, U32
    d = tmp_path / "models"
    d.mkdir(exist_ok=True)
    # as in the real Qwen3.8 file: the MTP key comes last, after the tokenizer
    return str(make_gguf(d / "Swift-IQ3_S-mtp.gguf", arch="qwen35", tokenizer="real", extra_after=_kv("qwen35.nextn_predict_layers", U32, 1), n_after=1))


def test_a_file_with_an_mtp_head_is_flagged_before_the_load(make_service, machine, tmp_path):
    svc, _ = svc_for(make_service, machine, tmp_path)
    r = svc.dispatch("model_load_preview", {"file": mtp_model(tmp_path), "image": "img906", "gpus": "1"}, "test")
    assert r["ok"] and any("MTP head" in w and "missing tensor" in w for w in r["warnings"])
    assert not any("MTP head" in w for w in svc.dispatch("model_load_preview", {"file": model(tmp_path), "image": "img906", "gpus": "1"}, "test")["warnings"])


def test_a_file_that_failed_with_a_missing_tensor_is_refused_with_that_engine_next_time(make_service, machine, tmp_path):
    f = mtp_model(tmp_path)
    docker = ScanDocker({"img906": SCAN_ROCM_906, "other": SCAN_ROCM_906})
    docker.log, docker.exited = "llama_model_load: error loading model: missing tensor 'blk.64.ssm_conv1d.weight'", True
    svc = make_service(docker, engine_scan_unlisted=True, health=lambda h, p: False)
    started = svc.dispatch("model_load_start", {"file": f, "image": "img906", "gpus": "1"}, "test")
    assert wait(svc, started["job_id"])["state"] == "failed"
    r = svc.dispatch("model_load_preview", {"file": f, "image": "img906", "gpus": "1"}, "test")
    assert not r["ok"] and "missing tensor 'blk.64.ssm_conv1d.weight'" in r["errors"][0] and "another engine" in r["errors"][0]
    assert svc.dispatch("model_load_preview", {"file": f, "image": "other", "gpus": "1"}, "test")["ok"]          # another image is not blamed


def test_a_file_that_loads_clears_an_old_failure(make_service, machine, tmp_path):
    f = model(tmp_path)
    docker = ScanDocker({"img906": SCAN_ROCM_906})
    svc = make_service(docker, engine_scan_unlisted=True)
    size = os.path.getsize(f)
    svc.caps.set("img906", "abc123def456", "/app/llama-server", {"backend": "rocm", "targets": ["gfx906"], "version": None})
    svc.caps.note_file("img906", "abc123def456", f"Big-Q4_K_M.gguf:{size}", "missing tensor 'x'")
    assert svc.caps.file_failures("img906", "abc123def456")
    svc.caps.note_file("img906", "abc123def456", f"Big-Q4_K_M.gguf:{size}", None)
    assert svc.caps.file_failures("img906", "abc123def456") == {}
    assert svc.dispatch("model_load_preview", {"file": f, "image": "img906", "gpus": "1"}, "test")["ok"]


def test_an_old_header_cache_entry_from_an_older_reader_is_read_again(tmp_path):
    calls = []
    f = tmp_path / "m.gguf"
    f.write_bytes(b"1234")
    old = HeaderCache(tmp_path / "cache.json", lambda p: calls.append(p) or {"ok": True, "architecture": "llama", "mtp_layers": 1})
    import json as _json
    st = f.stat()
    (tmp_path / "cache.json").write_text(_json.dumps({str(f): {"size": st.st_size, "mtime": st.st_mtime, "header": {"ok": True, "architecture": "llama"}}}))
    assert search([(str(tmp_path), "config")], 1, old, {})["models"][0]["mtp_layers"] == 1 and len(calls) == 1


def test_fit_asks_the_engine_to_keep_layers_on_the_gpu_and_leaves_memory_free(make_service, machine, tmp_path):
    svc, _ = svc_for(make_service, machine, tmp_path)
    assert svc._fit_args("cpu") == ["--ctx-size", "0"]                                      # no card, nothing to fit
    assert svc._fit_args("1") == ["--ctx-size", "0", "-ngl", "auto", "--fit-ctx", "32768", "--fit-target", "1024"]


def test_a_fitted_load_reports_the_context_the_engine_really_took(make_service, machine, tmp_path):
    svc, docker = svc_for(make_service, machine, tmp_path)
    svc._http_get = lambda host, port, path: (200, '[{"id": 0, "n_ctx": 78080, "is_processing": false}]') if path == "/slots" else (200, "{}")
    f = model(tmp_path)
    fit = wait(svc, svc.dispatch("model_load_start", {"file": f, "image": "img906", "gpus": "1"}, "test")["job_id"])
    assert fit["result"]["context"] == 78080 and fit["result"]["context_fit"] is True               # not the 32768 the plan allowed at most
    svc.dispatch("preset_stop", {"preset": fit["result"]["preset"]}, "test")
    fixed = wait(svc, svc.dispatch("model_load_start", {"file": f, "image": "img906", "gpus": "1", "context": 16384}, "test")["job_id"])
    assert fixed["result"]["context"] == 16384 and "context_fit" not in fixed["result"]            # a number asked for is the number


def test_a_profile_step_with_a_fitted_context_reports_the_real_one(make_service, machine, tmp_path):
    svc, docker = svc_for(make_service, machine, tmp_path)
    svc._http_get = lambda host, port, path: (200, '[{"id": 0, "n_ctx": 78080, "is_processing": false}]') if path == "/slots" else (200, "{}")
    f = model(tmp_path)
    svc.dispatch("profile_save", {"id": "fit", "steps": [{"file": f, "image": "img906", "gpu": "1", "context": 0}]}, "test")
    res = wait(svc, svc.dispatch("profile_load_start", {"profile": "fit"}, "test")["job_id"])
    assert res["result"]["steps"][0]["context"] == 78080                                            # not the most the plan allowed


def test_a_failed_look_inside_an_engine_is_not_repeated_for_every_preview(make_service, machine, tmp_path, monkeypatch):
    from ainode import engines as engines_mod
    looks = []
    monkeypatch.setattr(engines_mod, "scan", lambda ex, image, engine: looks.append(image) or (None, "boom"))
    svc, _ = svc_for(make_service, machine, tmp_path, engine_rescan_retry_seconds=600)
    f = model(tmp_path)
    for _ in range(3):
        r = svc.dispatch("model_load_preview", {"file": f, "image": "img906", "gpus": "1"}, "test")
        assert any("could not look inside" in w and "boom" in w for w in r["warnings"])             # said every time, run once
    assert looks == ["img906"]
    svc.config = svc.config.__class__(**{**svc.config.__dict__, "engine_rescan_retry_seconds": 0})  # 0 = look every time
    svc.dispatch("model_load_preview", {"file": f, "image": "img906", "gpus": "1"}, "test")
    assert looks == ["img906", "img906"]


def test_a_profile_looks_up_the_models_and_the_images_once_for_all_its_free_steps(make_service, machine, tmp_path):
    svc, docker = svc_for(make_service, machine, tmp_path)
    f1, f2 = model(tmp_path), model(tmp_path, "Other-Q4_K_M.gguf")
    searches = []
    real = svc.model_search
    svc.model_search = lambda: searches.append(1) or real()
    svc.dispatch("profile_save", {"id": "two", "steps": [{"file": f1, "image": "img1030", "gpu": "0"}, {"file": f2, "image": "img906", "gpu": "1"}]}, "test")
    assert len(searches) == 1
    searches.clear()
    wait(svc, svc.dispatch("profile_load_start", {"profile": "two"}, "test")["job_id"])
    assert len(searches) == 1
    assert sum(1 for c in docker.calls if c[:2] == ("docker", "images")) <= 2                       # not one `docker images` per step


def test_the_prompt_cache_in_ram_is_off_unless_asked_and_a_number_is_its_ceiling(make_service, machine, tmp_path):
    svc, _ = svc_for(make_service, machine, tmp_path)
    f = model(tmp_path)
    off = svc.dispatch("model_load_preview", {"file": f, "image": "img906", "gpus": "1"}, "test")
    cmd = off["command"]
    assert off["cache_ram"] == 0 and cmd[cmd.index("--cache-ram") + 1] == "0"                  # llama.cpp's own default is 8 GiB on: off has to be said
    on = svc.dispatch("model_load_preview", {"file": f, "image": "img906", "gpus": "1", "cache_ram": 8192}, "test")
    assert on["cache_ram"] == 8192 and on["command"][on["command"].index("--cache-ram") + 1] == "8192"
    for bad in (-1, 2_000_000, "8g"):
        with pytest.raises(Exception, match="cache_ram"):
            svc.dispatch("model_load_preview", {"file": f, "image": "img906", "gpus": "1", "cache_ram": bad}, "test")


def test_the_node_default_for_the_prompt_cache_comes_from_the_config(make_service, machine, tmp_path):
    svc, _ = svc_for(make_service, machine, tmp_path, adhoc_cache_ram_mb=4096, adhoc_cache_ram_choices_mb=[0, 4096])
    f = model(tmp_path)
    r = svc.dispatch("model_load_preview", {"file": f, "image": "img906", "gpus": "1"}, "test")
    assert r["cache_ram"] == 4096
    assert svc.dispatch("model_load_options", {}, "test")["defaults"]["cache_ram_choices"] == [0, 4096]
    assert svc.dispatch("model_load_preview", {"file": f, "image": "img906", "gpus": "1", "cache_ram": 0}, "test")["cache_ram"] == 0      # asking for off wins over the default


def test_a_cached_header_that_missed_keys_after_the_tokenizer_is_read_again(tmp_path):
    """The node cached mtp_layers None for the Qwen3.8 file before the reader looked past the tokenizer; with the same size and time it must still be re-read."""
    import json as _json
    from ainode import gguf
    f = tmp_path / "m.gguf"
    f.write_bytes(b"1234")
    st = f.stat()
    stale = {"ok": True, "architecture": "qwen35", "mtp_layers": None, "quant": None}
    (tmp_path / "cache.json").write_text(_json.dumps({str(f): {"size": st.st_size, "mtime": st.st_mtime, "header": stale}}))
    calls = []
    fresh = {"ok": True, "architecture": "qwen35", "mtp_layers": 1, "quant": "IQ3_S"}
    cache = HeaderCache(tmp_path / "cache.json", lambda p: calls.append(p) or fresh)
    assert search([(str(tmp_path), "config")], 1, cache, {})["models"][0]["mtp_layers"] == 1 and len(calls) == 1
    again = HeaderCache(tmp_path / "cache.json", lambda p: calls.append(p) or fresh)               # now saved with the reader's version: not read a third time
    assert search([(str(tmp_path), "config")], 1, again, {})["models"][0]["mtp_layers"] == 1 and len(calls) == 1
    assert gguf.READER_VERSION >= 2
