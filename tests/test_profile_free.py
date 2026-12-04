"""Profile steps with a model file, an engine and their own settings (not a preset): validation, saving, loading, stopping."""
import pytest
import yaml

from ainode.profiles import Profile, profile_text

from test_model_load import SCAN_ROCM_906, SCAN_ROCM_1030, ScanDocker, machine, model, mtp_model, svc_for, wait  # noqa: F401


def free(f, image="img906", gpu="1", **kw):
    return {"file": f, "image": image, "gpu": gpu, **kw}


# ── the shape of a step ─────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("step,why", [
    ({"gpu": "0"}, "either a preset or a file"),
    ({"preset": "p", "file": "/m/a.gguf", "image": "i", "gpu": "0"}, "either a preset or a file"),
    ({"file": "/m/a.gguf", "gpu": "0"}, "needs an image"),
    ({"preset": "p", "gpu": "0", "cache": "q8_0"}, "belong to a step with a file"),
    ({"file": "/m/a.gguf", "image": "i", "gpu": "0", "context": 100}, "context must be 0"),
    ({"file": "/m/a.gguf", "image": "i", "gpu": "1;2"}, "pattern"),
])
def test_a_step_is_a_preset_or_a_file_with_an_engine(step, why):
    with pytest.raises(Exception, match=why):
        Profile.model_validate({"id": "x", "steps": [step]})


def test_a_free_step_is_written_without_its_defaults_and_read_back():
    p = Profile.model_validate({"id": "x", "steps": [free("/m/a.gguf", gpu="1,2", context=0, cache="q4_0", mtp=True), {"preset": "p", "gpu": "0"}]})
    data = yaml.safe_load(profile_text(p))
    assert data["steps"][0] == {"file": "/m/a.gguf", "image": "img906", "gpu": "1,2", "context": 0, "cache": "q4_0", "mtp": True}
    assert data["steps"][1] == {"preset": "p", "gpu": "0"}
    assert Profile.model_validate(data) == p


# ── the MTP switch of one model ─────────────────────────────────────────────────────────
def test_mtp_adds_the_draft_arguments_and_a_file_without_a_head_refuses_it(make_service, machine, tmp_path):
    svc, _ = svc_for(make_service, machine, tmp_path)
    r = svc.dispatch("model_load_preview", {"file": mtp_model(tmp_path), "image": "img1030", "gpus": "0", "mtp": True}, "t")
    assert r["ok"] and "--spec-type draft-mtp --spec-draft-n-max 2" in " ".join(r["command"])
    plain = svc.dispatch("model_load_preview", {"file": mtp_model(tmp_path), "image": "img1030", "gpus": "0"}, "t")
    assert "--spec-type" not in " ".join(plain["command"]) and any("tick MTP" in w for w in plain["warnings"])
    no_head = svc.dispatch("model_load_preview", {"file": model(tmp_path), "image": "img1030", "gpus": "0", "mtp": True}, "t")
    assert not no_head["ok"] and any("no MTP head" in e for e in no_head["errors"])


# ── saving ──────────────────────────────────────────────────────────────────────────────
def test_a_profile_of_free_steps_is_saved_and_listed(make_service, machine, tmp_path):
    svc, _ = svc_for(make_service, machine, tmp_path)
    a, b = model(tmp_path, "A-Q4.gguf"), model(tmp_path, "B-Q4.gguf")
    steps = [free(a, "img1030", "0", cache="q4_0"), free(b, "img906", "1", context=16384)]
    out = svc.dispatch("profile_save", {"id": "duo", "steps": steps}, "t")
    assert out["created"] and (svc.config.profiles_dir / "duo.yaml").is_file()
    listed = svc.dispatch("profile_list", {}, "t")[0]
    assert listed["steps"][0] == {"file": a, "image": "img1030", "gpu": "0", "cache": "q4_0"} and listed["loaded"] is False


@pytest.mark.parametrize("steps,why", [
    ([{"file": "MODEL", "image": "img1030", "gpu": "1"}], "gfx906"),                            # engine for another family
    ([{"file": "/nowhere/x.gguf", "image": "img906", "gpu": "1"}], "model_search"),
    ([{"file": "MODEL", "image": "img906", "gpu": "1"}, {"file": "MODEL2", "image": "img906", "gpu": "0,1"}], "already used"),
    ([{"file": "MODEL", "image": "img906", "gpu": "1", "context": 9_000_000}], "context"),
])
def test_a_free_step_is_checked_against_the_node_when_saved(make_service, machine, tmp_path, steps, why):
    svc, _ = svc_for(make_service, machine, tmp_path)
    m, m2 = model(tmp_path), model(tmp_path, "Other-Q4.gguf")
    steps = [{**s, "file": {"MODEL": m, "MODEL2": m2}.get(s["file"], s["file"])} for s in steps]
    with pytest.raises(Exception, match=why):
        svc.dispatch("profile_save", {"id": "duo", "steps": steps}, "t")
    assert not (svc.config.profiles_dir / "duo.yaml").exists()


# ── loading and stopping ────────────────────────────────────────────────────────────────
def test_a_profile_loads_two_free_steps_each_with_its_own_port_and_stops_them(make_service, machine, tmp_path):
    svc, docker = svc_for(make_service, machine, tmp_path)
    a, b = model(tmp_path, "A-Q4.gguf"), model(tmp_path, "B-Q4.gguf")
    svc.dispatch("profile_save", {"id": "duo", "steps": [free(a, "img1030", "0"), free(b, "img906", "1", cache="q4_0")]}, "t")
    started = svc.dispatch("profile_load_start", {"profile": "duo"}, "t")
    res = wait(svc, started["job_id"])
    assert res["state"] == "done" and [s["status"] for s in res["result"]["steps"]] == ["ok", "ok"]
    assert sorted(n for n in docker.running if n.startswith("ainode-adhoc-")) == ["ainode-adhoc-a-q4", "ainode-adhoc-b-q4"]
    assert svc.presets["adhoc-a-q4"].port != svc.presets["adhoc-b-q4"].port
    assert svc.dispatch("profile_list", {}, "t")[0]["loaded"] is True
    with pytest.raises(Exception, match="stop it first"):
        svc.dispatch("profile_trash", {"profile": "duo"}, "t")
    svc.dispatch("profile_stop", {"profile": "duo"}, "t")
    assert not any(n.startswith("ainode-adhoc-") for n in docker.running)


def test_a_free_step_that_cannot_be_read_rolls_back_remembers_the_file_and_leaves_no_preset(make_service, machine, tmp_path):
    svc, docker = svc_for(make_service, machine, tmp_path)
    a, b = model(tmp_path, "A-Q4.gguf"), model(tmp_path, "B-Q4.gguf")
    svc.dispatch("profile_save", {"id": "duo", "steps": [free(a, "img1030", "0"), free(b, "img906", "1")]}, "t")
    before = set(svc.presets)
    docker.log, docker.fail_after = "error: missing tensor 'blk.64.ssm_conv1d.weight'", 1
    docker.exited = True
    res = wait(svc, svc.dispatch("profile_load_start", {"profile": "duo"}, "t")["job_id"])
    assert res["state"] == "failed" and "missing tensor" in str(res)
    assert set(svc.presets) == before and not any(n.startswith("ainode-adhoc-") for n in docker.running)


def test_a_profile_with_a_step_the_node_refuses_starts_nothing(make_service, machine, tmp_path):
    svc, docker = svc_for(make_service, machine, tmp_path)
    a, b = model(tmp_path, "A-Q4.gguf"), model(tmp_path, "B-Q4.gguf")
    svc.dispatch("profile_save", {"id": "duo", "steps": [free(a, "img1030", "0"), free(b, "img906", "1")]}, "t")
    svc.caps.note_file("img906", "abc123def456", f"B-Q4.gguf:{__import__('os').path.getsize(b)}", "missing tensor 'x'")
    before = set(svc.presets)
    with pytest.raises(Exception, match="step 2"):
        svc.dispatch("profile_load_start", {"profile": "duo"}, "t")
    assert set(svc.presets) == before and not docker.running


def test_the_adhoc_id_never_ends_in_a_dash_after_cutting_the_name():
    from ainode.presets import adhoc_id
    a, b = adhoc_id("/mnt/models/Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf"), adhoc_id("Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ2_XS-mtp.gguf")
    assert a != b and a.startswith("adhoc-swift-1-5-qwen3") and not a.endswith("-") and len(a) <= 32          # two quantisations of one model do not collide
    assert adhoc_id("x.gguf") == "adhoc-x" and adhoc_id("---.gguf") == "adhoc-model"
    assert adhoc_id("/a/Big-Q4_K_M.gguf") == adhoc_id("Big-Q4_K_M.gguf") == "adhoc-big-q4-k-m"          # a path and a name give the same id


# ── the engine's own help says whether it can read an MTP head ─────────────────────────
NO_MTP, WITH_MTP = SCAN_ROCM_906 + "MTP=no\n", SCAN_ROCM_1030 + "MTP=yes\n"


def test_a_file_with_an_mtp_head_is_refused_with_an_engine_without_mtp_before_any_load(make_service, machine, tmp_path):
    svc, docker = svc_for(make_service, machine, tmp_path, scans={"img906": NO_MTP, "img1030": WITH_MTP})
    f = mtp_model(tmp_path)
    bad = svc.dispatch("model_load_preview", {"file": f, "image": "img906", "gpus": "1"}, "t")
    assert not bad["ok"] and any("no MTP support" in e for e in bad["errors"])
    good = svc.dispatch("model_load_preview", {"file": f, "image": "img1030", "gpus": "0", "mtp": True}, "t")
    assert good["ok"] and not good["errors"]
    with pytest.raises(Exception, match="no MTP support"):
        svc.dispatch("profile_save", {"id": "swift", "steps": [free(f, "img906", "1")]}, "t")
    svc.dispatch("profile_save", {"id": "swift", "steps": [free(f, "img1030", "0", mtp=True)]}, "t")
    assert not docker.running


def test_an_engine_whose_help_could_not_be_read_is_not_blamed(make_service, machine, tmp_path):
    svc, _ = svc_for(make_service, machine, tmp_path)                 # these scans carry no MTP line: unknown
    r = svc.dispatch("model_load_preview", {"file": mtp_model(tmp_path), "image": "img906", "gpus": "1"}, "t")
    assert r["ok"] and any("tick MTP" in w for w in r["warnings"])


def test_an_engine_looked_at_by_an_older_scan_is_looked_at_again(make_service, machine, tmp_path):
    svc, docker = svc_for(make_service, machine, tmp_path, scans={"img906": NO_MTP, "img1030": WITH_MTP})
    svc.caps.set("img906", "abc123def456", "/app/llama-server", {"version": "v", "backend": "rocm", "targets": ["gfx906"]})        # no "scan" level: an old answer
    r = svc.dispatch("model_load_preview", {"file": mtp_model(tmp_path), "image": "img906", "gpus": "1"}, "t")
    assert any("no MTP support" in e for e in r["errors"]) and svc.caps.get("img906", "abc123def456")["scan"] == 2


def test_the_engine_list_looks_again_at_an_older_scan_so_it_can_say_mtp(make_service, machine, tmp_path):
    svc, _ = svc_for(make_service, machine, tmp_path, scans={"img906": NO_MTP, "img1030": WITH_MTP})
    svc.caps.set("img1030", "abc123def456", "/app/llama-server", {"version": "v", "backend": "rocm", "targets": ["gfx1030"]})     # an old answer: no MTP, no scan level
    row = next(i for i in svc.dispatch("model_load_options", {"gpus": "0"}, "t")["images"] if i["image"] == "img1030")
    assert row["mtp"] is True


def test_profile_list_says_when_a_free_step_has_lost_its_file_or_its_image(make_service, machine, tmp_path):
    svc, docker = svc_for(make_service, machine, tmp_path)
    f = model(tmp_path)
    svc.dispatch("profile_save", {"id": "one", "steps": [free(f)]}, "test")
    assert "problems" not in svc.dispatch("profile_list", {}, "test")[0]                            # nothing wrong: nothing said
    import os
    os.remove(f)                                                                                     # the model moved away
    docker.images.discard("img906")                                                                  # and the engine image was removed
    problems = svc.dispatch("profile_list", {}, "test")[0]["problems"]
    assert any("model file" in p and "not there" in p for p in problems) and any("img906" in p and "not on this machine" in p for p in problems)


def test_a_free_step_keeps_its_prompt_cache_and_a_preset_step_refuses_one(make_service, machine, tmp_path):
    svc, docker = svc_for(make_service, machine, tmp_path)
    f = model(tmp_path)
    svc.dispatch("profile_save", {"id": "ram", "steps": [free(f, cache_ram=4096)]}, "test")
    assert svc.dispatch("profile_list", {}, "test")[0]["steps"][0]["cache_ram"] == 4096
    res = wait(svc, svc.dispatch("profile_load_start", {"profile": "ram"}, "test")["job_id"])
    assert res["state"] == "done"
    assert any(c[:2] == ("docker", "run") and "--cache-ram" in c and c[c.index("--cache-ram") + 1] == "4096" for c in docker.calls)
    with pytest.raises(Exception, match="belong to a step with a file"):
        Profile.model_validate({"id": "x", "steps": [{"preset": "p", "gpu": "0", "cache_ram": 1024}]})
