import json

import pytest
import yaml
from starlette.testclient import TestClient

from ainode.cli import main, run_doctor
from ainode.config import load_config
from ainode.executor import CommandResult
from ainode.presets import load_presets
from ainode.profiles import ProfileError, load_profiles
from ainode.server import build_app
from ainode.service import BadArguments, BusyError, PermissionDenied

from conftest import GPUS, GPUS3, PORT, FakeDocker, FakeExecutor, add_preset, add_profile, ok, prepare_presets, write_config

@pytest.fixture
def world(tmp_path, make_service):
    prepare_presets(tmp_path)
    add_preset(tmp_path, "small-model", 8085)
    add_preset(tmp_path, "third-model", 8086, gpus=("0", "1", "2", "both"))
    add_profile(tmp_path, "duo", [{"preset": "example-model", "gpu": "0"}, {"preset": "small-model", "gpu": "1", "context": 4096}])
    return tmp_path


def run_job(svc, name, args, wait=10):
    started = svc.dispatch(name, args, "test")
    return svc.dispatch("job_result", {"job_id": started["job_id"], "wait": wait}, "test")


# ── loading a valid profile ───────────────────────────────────────────────────────────────────────
def test_profile_is_listed_and_not_loaded_at_first(world, make_service):
    out = make_service(FakeDocker(), gpus=GPUS).dispatch("profile_list", {}, "t")
    assert out == [{"id": "duo", "description": "test profile", "loaded": False,
                    "steps": [{"preset": "example-model", "gpu": "0"}, {"preset": "small-model", "gpu": "1", "context": 4096}]}]


def test_loading_a_profile_runs_the_two_expected_commands(world, make_service):
    ex = FakeDocker()
    svc = make_service(ex)
    done = run_job(svc, "profile_load_start", {"profile": "duo"})
    assert done["state"] == "done" and done["result"]["ready"] is True
    assert [s["status"] for s in done["result"]["steps"]] == ["ok", "ok"]
    runs = [c for c in ex.calls if c[:2] == ("docker", "run")]
    assert [r[2] for r in runs] == ["--name=ainode-example-model", "--name=ainode-small-model"]
    first, second = (list(r) for r in runs)
    assert first[first.index("--ctx-size") + 1] == "32768"                          # the preset's default
    assert [first[i + 1] for i, x in enumerate(first) if x == "--device"] == ["/dev/kfd:/dev/kfd", "/dev/dri/card1:/dev/dri/card1", "/dev/dri/renderD128:/dev/dri/renderD128"]
    assert [second[i + 1] for i, x in enumerate(second) if x == "--device"] == ["/dev/kfd:/dev/kfd", "/dev/dri/card2:/dev/dri/card2", "/dev/dri/renderD129:/dev/dri/renderD129"]
    assert second[second.index("--ctx-size") + 1] == "4096"                       # the step's own context
    assert svc.dispatch("profile_list", {}, "t")[0]["loaded"] is True             # both running on the right cards


def test_phases_name_each_step(world, make_service):
    svc = make_service(FakeDocker())
    phases = []
    plans = [svc.launcher.plan(s.preset, s.gpu, s.context) for s in svc.profiles["duo"].steps]
    svc.launcher.load_many(plans, progress=phases.append)
    assert phases == ["step 1/2: example-model on gpu 0", "step 2/2: small-model on gpu 1"]


def test_each_step_frees_only_its_own_gpu(world, make_service):
    ex = FakeDocker()
    ex.running = {"ainode-old-a": "/dev/dri/renderD128 ", "ainode-old-b": "/dev/dri/renderD129 ", "ainode-keep": "/dev/dri/renderD130 "}
    svc = make_service(ex, gpus=GPUS3)
    done = run_job(svc, "profile_load_start", {"profile": "duo"})
    assert done["state"] == "done" and set(ex.running) == {"ainode-keep", "ainode-example-model", "ainode-small-model"}


# ── failure: roll back what this job started ──────────────────────────────────────────────────────
def test_failing_second_step_removes_the_first_container(world, make_service):
    ex = FakeDocker(fail_run={"ainode-small-model"})
    svc = make_service(ex)
    done = run_job(svc, "profile_load_start", {"profile": "duo"})
    assert done["state"] == "failed" and "step 2/2" in done["error"] and "no space left" in done["error"]
    assert [(s["step"], s["status"]) for s in done["result"]["steps"]] == [(1, "rolled_back"), (2, "failed")]
    assert ex.running == {}                                                       # nothing left half-done


def test_model_that_never_answers_is_rolled_back_too(world, make_service):
    ex = FakeDocker()
    svc = make_service(ex, health=lambda host, port: port == 8084, health_interval_seconds=1)
    done = run_job(svc, "profile_load_start", {"profile": "duo"})
    assert [s["status"] for s in done["result"]["steps"]] == ["rolled_back", "failed"] and ex.running == {}


def test_later_steps_are_reported_as_not_run_and_other_gpus_are_untouched(world, make_service):
    add_profile(world, "trio", [{"preset": "example-model", "gpu": "0"}, {"preset": "small-model", "gpu": "1"}, {"preset": "third-model", "gpu": "2"}])
    ex = FakeDocker(fail_run={"ainode-small-model"})
    ex.running = {"ainode-bystander": "/dev/dri/renderD130 "}                     # sits on GPU 2, which step 3 would have freed
    svc = make_service(ex, gpus=GPUS3)
    done = run_job(svc, "profile_load_start", {"profile": "trio"})
    assert [s["status"] for s in done["result"]["steps"]] == ["rolled_back", "failed", "not_run"]
    assert ex.running == {"ainode-bystander": "/dev/dri/renderD130 "}


def test_a_missing_model_file_fails_at_once_without_starting_anything(world, make_service):
    ex = FakeDocker()
    svc = make_service(ex)
    (world / "models" / "small-model.gguf").unlink()
    with pytest.raises(Exception, match="not found"):
        svc.dispatch("profile_load_start", {"profile": "duo"}, "t")
    assert ex.runs() == []


# ── stop, list, permissions ───────────────────────────────────────────────────────────────────────
def test_profile_stop_removes_only_containers_that_exist(world, make_service):
    ex = FakeDocker()
    ex.running = {"ainode-example-model": "/dev/dri/renderD128 ", "ainode-other": "/dev/dri/renderD130 "}
    out = make_service(ex).dispatch("profile_stop", {"profile": "duo"}, "t")
    assert out == {"profile": "duo", "stopped": ["ainode-example-model"], "not_found": ["ainode-small-model"]}
    assert "ainode-other" in ex.running


def test_loaded_is_false_when_a_step_sits_on_the_wrong_card(world, make_service):
    ex = FakeDocker()
    ex.running = {"ainode-example-model": "/dev/dri/renderD128 ", "ainode-small-model": "/dev/dri/renderD128 "}      # small-model should be on card 1
    assert make_service(ex).dispatch("profile_list", {}, "t")[0]["loaded"] is False


def test_profiles_are_refused_in_read_only_mode_but_listing_is_fine(world, make_service):
    ex = FakeDocker()
    svc = make_service(ex, mode="read_only")
    assert svc.dispatch("profile_list", {}, "t")[0]["id"] == "duo"
    for name in ("profile_load_start", "profile_stop"):
        with pytest.raises(PermissionDenied):
            svc.dispatch(name, {"profile": "duo"}, "t")
    assert ex.runs() == []


def test_unknown_profile_and_busy(world, make_service):
    svc = make_service(FakeDocker())
    with pytest.raises(BadArguments, match="unknown profile"):
        svc.dispatch("profile_load_start", {"profile": "nope"}, "t")
    assert svc.launcher._lock.acquire(blocking=False)
    try:
        for name in ("profile_load_start", "profile_stop"):
            with pytest.raises(BusyError):
                svc.dispatch(name, {"profile": "duo"}, "t")
    finally:
        svc.launcher._lock.release()


def test_audit_is_in_order_call_then_steps_then_end(world, make_service):
    svc = make_service(FakeDocker(fail_run={"ainode-small-model"}))
    run_job(svc, "profile_load_start", {"profile": "duo"})
    log = [(e["source"], e["action"].split(".", 1)[0], e["action"].count("."), e["ok"]) for e in svc.audit.tail(50)
           if e["action"].startswith("profile_load_start")]
    assert log[0] == ("test", "profile_load_start", 0, True)                      # the call is recorded first
    steps = [e for e in log if e[2] == 2]
    assert [e[3] for e in steps] == [True, False, False]                          # step 1 ok, step 2 failed, step 1 rolled back
    assert log[-1] == ("job", "profile_load_start", 1, False)                     # the job's end comes last


def test_preset_load_audit_is_in_order_too(world, make_service):
    svc = make_service(FakeDocker())
    run_job(svc, "preset_load_start", {"preset": "example-model", "gpu": "0"})
    log = [(e["source"], e["action"].count(".")) for e in svc.audit.tail(50) if e["action"].startswith("preset_load_start")]
    assert log == [("test", 0), ("job", 1)]


# ── validation when the node starts ───────────────────────────────────────────────────────────────
def test_every_problem_is_listed_together(tmp_path):
    prepare_presets(tmp_path)
    add_preset(tmp_path, "small-model", 8085)
    add_preset(tmp_path, "clash-model", 8084)                      # same port as example-model
    add_profile(tmp_path, "bad-unknown", [{"preset": "nope", "gpu": "0"}])
    add_profile(tmp_path, "bad-gpu", [{"preset": "example-model", "gpu": "9"}])
    add_profile(tmp_path, "bad-overlap", [{"preset": "example-model", "gpu": "both"}, {"preset": "small-model", "gpu": "0"}])
    add_profile(tmp_path, "bad-twice", [{"preset": "example-model", "gpu": "0"}, {"preset": "example-model", "gpu": "1"}])
    add_profile(tmp_path, "bad-context", [{"preset": "example-model", "gpu": "0", "context": 9_000_000}])
    add_profile(tmp_path, "bad-port", [{"preset": "example-model", "gpu": "0"}, {"preset": "clash-model", "gpu": "1"}])
    (tmp_path / "profiles" / "mismatch.yaml").write_text(yaml.safe_dump({"id": "other", "steps": [{"preset": "example-model", "gpu": "0"}]}))
    cfg = load_config(write_config(tmp_path))
    with pytest.raises(ProfileError) as e:
        load_profiles(cfg.profiles_dir, load_presets(cfg.presets_dir), cfg)
    msg = str(e.value)
    for expected in ("bad-unknown.yaml: step 1 (nope on gpu 0): unknown preset", "bad-gpu.yaml: step 1 (example-model on gpu 9): gpu must be one of",
                     "bad-overlap.yaml: step 2", "already used by step 1", "bad-twice.yaml: step 2", "bad-context.yaml: step 1",
                     "bad-port.yaml: step 2", "port 8084 is already used by step 1", "mismatch.yaml: id 'other' must match the file name"):
        assert expected in msg, expected


def test_a_preset_that_does_not_allow_the_gpu_is_rejected(tmp_path):
    prepare_presets(tmp_path)
    add_preset(tmp_path, "only-zero", 8087, gpus=("0",))
    add_profile(tmp_path, "p", [{"preset": "only-zero", "gpu": "1"}])
    cfg = load_config(write_config(tmp_path))
    with pytest.raises(ProfileError, match="does not allow gpu '1'"):
        load_profiles(cfg.profiles_dir, load_presets(cfg.presets_dir), cfg)


def test_no_profiles_folder_means_no_profiles(tmp_path, make_service):
    svc = make_service()
    assert svc.profiles == {} and svc.dispatch("profile_list", {}, "t") == []


def test_node_refuses_to_start_with_an_invalid_profile_and_doctor_says_why(tmp_path, capsys):
    prepare_presets(tmp_path)
    add_profile(tmp_path, "bad", [{"preset": "nope", "gpu": "0"}])
    cfg = write_config(tmp_path)
    assert main(["serve", "--config", str(cfg)]) == 2
    assert "unknown preset" in capsys.readouterr().err
    checks = {c.name: c for c in run_doctor(str(cfg), FakeExecutor(), check_port=False)}
    assert checks["profiles"].status == "fail" and "bad.yaml" in checks["profiles"].detail


def test_profiles_dir_can_be_moved(tmp_path):
    prepare_presets(tmp_path)
    (tmp_path / "elsewhere").mkdir()
    add_profile(tmp_path, "duo", [{"preset": "example-model", "gpu": "0"}])
    (tmp_path / "profiles" / "duo.yaml").rename(tmp_path / "elsewhere" / "duo.yaml")
    cfg = load_config(write_config(tmp_path, profiles_dir=str(tmp_path / "elsewhere")))
    assert set(load_profiles(cfg.profiles_dir, load_presets(cfg.presets_dir), cfg)) == {"duo"}


# ── REST ──────────────────────────────────────────────────────────────────────────────────────────
def test_rest_profile_flow(world, make_service):
    svc = make_service(FakeDocker())
    with TestClient(build_app(svc), base_url=f"http://127.0.0.1:{PORT}") as c:
        assert c.get("/api/profile_list").json()["result"][0]["id"] == "duo"
        started = c.post("/api/profile_load_start", json={"profile": "duo"}).json()["result"]
        done = c.get("/api/job_result", params={"job_id": started["job_id"], "wait": 10}).json()["result"]
        assert done["state"] == "done" and len(done["result"]["steps"]) == 2
        assert c.post("/api/profile_stop", json={"profile": "duo"}).json()["result"]["stopped"] == ["ainode-example-model", "ainode-small-model"]
        assert c.post("/api/profile_load_start", json={"profile": "nope"}).status_code == 422


def test_the_example_profile_in_examples_is_valid(tmp_path):
    from conftest import EXAMPLES
    cfg = load_config(write_config(tmp_path))
    assert set(load_profiles(EXAMPLES / "profiles", load_presets(EXAMPLES / "presets"), cfg)) == {"example-profile"}
