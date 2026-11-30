"""Item 8a: the recipe engine without root: image_pull and the detection part of amd_gpu_access, two phases, level 2."""
import threading
import time

import pytest
import yaml

from ainode.config import ConfigError, load_config
from ainode.executor import CommandResult
from ainode.recipes import PLAN_TTL_SECONDS, RECIPES, RecipeEngine, RecipeError, digest_of
from ainode.service import ActionError, BadArguments, BusyError, PermissionDenied, UnknownJobError

from conftest import FakeExecutor, ok, write_config

TOKEN = "recipe-test-token"
IMAGE = "llama-cpp-rocm63:v2"
PULL = ("docker", "pull", IMAGE)
INSPECT = ("docker", "image", "inspect", "--format", "{{.Id}}", IMAGE)


def fail(argv, err="boom", code=1):
    return CommandResult(tuple(argv), code, "", err)


def recipe_service(make_service, ex=None, **overrides):
    overrides.setdefault("recipes_enabled", True)
    overrides.setdefault("recipe_images", [IMAGE, "other:1"])
    return make_service(ex or FakeExecutor(), token=TOKEN, **overrides)


def plan(svc, recipe="image_pull", params=None, **kw):
    return svc.dispatch("recipe_plan", {"recipe": recipe, "params": {"image": IMAGE} if params is None else params}, "t")


def apply_and_wait(svc, plan_id):
    started = svc.dispatch("recipe_apply", {"plan_id": plan_id}, "t")
    return svc.jobs.result(started["job_id"], 10)


# ── config ────────────────────────────────────────────────────────────────────────────────────────
def test_recipes_are_off_by_default(make_service, tmp_path):
    cfg = load_config(write_config(tmp_path))
    assert cfg.recipes_enabled is False and cfg.recipe_images == ()


def test_the_node_refuses_recipes_without_a_token(tmp_path):
    with pytest.raises(ConfigError, match="recipes_enabled: true is refused without a token"):
        load_config(write_config(tmp_path, recipes_enabled=True))


@pytest.mark.parametrize("value", ["yes", 1, "true", []])
def test_recipes_enabled_must_be_a_boolean(tmp_path, value):
    with pytest.raises(ConfigError, match="recipes_enabled must be true or false"):
        load_config(write_config(tmp_path, recipes_enabled=value))


@pytest.mark.parametrize("images", ["llama:1", [1], ["bad image"], ["x;rm"], ["-lead"], ["a" * 200], [""]])
def test_recipe_images_must_be_image_names(tmp_path, images):
    with pytest.raises(ConfigError, match="recipe_images"):
        load_config(write_config(tmp_path, recipe_images=images))


def test_recipe_images_are_kept_in_order_without_duplicates(make_service):
    assert recipe_service(make_service, recipe_images=["a:1", "b:2", "a:1"]).config.recipe_images == ("a:1", "b:2")


# ── permissions ───────────────────────────────────────────────────────────────────────────────────
def test_apply_is_refused_when_recipes_are_off_and_says_why(make_service):
    svc = make_service(FakeExecutor(), token=TOKEN)
    with pytest.raises(PermissionDenied, match="recipes are off"):
        svc.dispatch("recipe_apply", {"plan_id": "x"}, "t")


def test_apply_is_refused_in_read_only_mode_even_with_recipes_on(make_service):
    svc = recipe_service(make_service, mode="read_only")
    with pytest.raises(PermissionDenied, match="read_only"):
        svc.dispatch("recipe_apply", {"plan_id": "x"}, "t")


def test_plan_is_refused_when_recipes_are_off_but_the_list_works(make_service):
    svc = make_service(FakeExecutor(), token=TOKEN)
    with pytest.raises(PermissionDenied, match="recipes are off"):
        plan(svc)
    assert {r["id"] for r in svc.dispatch("recipe_list", {}, "t")} == set(RECIPES)
    assert all(r["enabled"] is False for r in svc.dispatch("recipe_list", {}, "t"))


def test_plan_works_in_read_only_mode_because_it_changes_nothing(make_service):
    ex = FakeExecutor()
    p = plan(recipe_service(make_service, ex, mode="read_only"))
    assert p["steps"][0]["argv"] == list(PULL)
    assert not any(c[:2] == ("docker", "pull") for c in ex.calls)


def test_the_actions_are_at_the_right_levels(make_service):
    from ainode.permissions import Level
    svc = make_service()
    assert svc.level_of(svc.actions()["recipe_plan"]) is Level.READ and svc.level_of(svc.actions()["recipe_list"]) is Level.READ
    assert svc.level_of(svc.actions()["recipe_apply"]) is Level.RECIPE


# ── the plan ──────────────────────────────────────────────────────────────────────────────────────
def test_the_plan_shows_the_exact_commands_and_nothing_runs(make_service):
    ex = FakeExecutor()
    ex.images = set()                                                                    # the image is not on the machine
    p = plan(recipe_service(make_service, ex))
    assert p["steps"] == [{"step": 1, "description": f"pull the image {IMAGE}", "argv": list(PULL), "verify": list(INSPECT)}]
    assert p["applicable"] is True and p["reversible"] is True and p["undo"] == f"docker rmi {IMAGE}"
    assert p["already_done"] == [] and p["would_change"] and p["expires_in_seconds"] == PLAN_TTL_SECONDS
    assert len(p["plan_id"]) == 16 and len(p["hash"]) == 64
    assert ex.calls == [INSPECT]                                                         # only the read-only look; no pull


def test_the_plan_says_when_the_image_is_already_there(make_service):
    p = plan(recipe_service(make_service, FakeExecutor()))
    assert "already on this machine" in p["already_done"][0]


def test_the_plan_is_deterministic_but_each_plan_has_its_own_id(make_service):
    svc = recipe_service(make_service, FakeExecutor())
    a, b = plan(svc), plan(svc)
    assert a["hash"] == b["hash"] and a["plan_id"] != b["plan_id"]


@pytest.mark.parametrize("params,message", [
    ({}, "needs 'image'"), ({"image": 5}, "needs 'image'"), ({"image": "bad image"}, "needs 'image'"), ({"image": "x; rm -rf /"}, "needs 'image'"),
    ({"image": "$(id)"}, "needs 'image'"), ({"image": "--privileged"}, "needs 'image'"), ({"image": IMAGE, "extra": "1"}, "takes only 'image'"),
    ({"image": "not-listed:1"}, "allow-list"), ({"image": "Llama-cpp-rocm63:v2"}, "allow-list")])
def test_image_pull_only_takes_a_listed_image_and_nothing_else(make_service, params, message):
    ex = FakeExecutor()
    with pytest.raises(ActionError, match=message):
        plan(recipe_service(make_service, ex), params=params)
    assert ex.calls == []


def test_an_image_outside_the_allow_list_is_refused_with_the_list_of_allowed_ones(make_service):
    with pytest.raises(PermissionDenied, match="allowed: llama-cpp-rocm63:v2, other:1"):
        plan(recipe_service(make_service), params={"image": "evil:latest"})
    with pytest.raises(PermissionDenied, match="none: the owner has not listed any"):
        plan(recipe_service(make_service, recipe_images=[]))


def test_unknown_recipe(make_service):
    with pytest.raises(UnknownJobError, match="unknown recipe 'rm_rf'"):
        plan(recipe_service(make_service), recipe="rm_rf", params={})


# ── apply ─────────────────────────────────────────────────────────────────────────────────────────
def test_apply_runs_exactly_the_planned_steps_and_checks_them(make_service):
    ex = FakeExecutor({PULL: ok(PULL, "Status: Downloaded newer image")})
    svc = recipe_service(make_service, ex)
    p = plan(svc)
    ex.calls.clear()
    out = apply_and_wait(svc, p["plan_id"])
    assert out["state"] == "done" and out["result"]["ok"] is True
    assert ex.calls == [INSPECT, PULL, INSPECT]                                         # the re-look before running, the step, then its check, nothing else
    step = out["result"]["steps"][0]
    assert step["status"] == "ok" and step["verified"] is True and step["argv"] == list(PULL) and "Downloaded" in step["output"]


def test_a_plan_runs_once(make_service):
    ex = FakeExecutor({PULL: ok(PULL)})
    svc = recipe_service(make_service, ex)
    p = plan(svc)
    assert apply_and_wait(svc, p["plan_id"])["state"] == "done"
    with pytest.raises(UnknownJobError, match="already applied"):
        svc.dispatch("recipe_apply", {"plan_id": p["plan_id"]}, "t")


def test_a_failing_step_stops_the_rest_and_is_not_retried(make_service, monkeypatch):
    from ainode import recipes
    two = (recipes.Step("one", ("docker", "pull", IMAGE)), recipes.Step("two", ("echo", "two")), recipes.Step("three", ("echo", "three")))
    monkeypatch.setitem(recipes.RECIPES, "image_pull", recipes.Recipe("image_pull", "x", {}, lambda ctx, p: recipes.Draft(steps=two), lambda ctx, p: {}))
    ex = FakeExecutor({("docker", "pull", IMAGE): ok(PULL), ("echo", "two"): fail(("echo", "two"), "disk full\nno space left on device", 1)})
    svc = recipe_service(make_service, ex)
    out = apply_and_wait(svc, plan(svc, params={})["plan_id"])
    assert out["state"] == "failed" and "step 2/3 failed: no space left on device" in out["error"]
    assert [s["status"] for s in out["result"]["steps"]] == ["ok", "failed", "not_run"]
    assert ex.calls.count(("echo", "two")) == 1 and ("echo", "three") not in ex.calls                # no retry, nothing after the failure


def test_a_step_whose_check_fails_counts_as_failed(make_service):
    ex = FakeExecutor({PULL: ok(PULL)})
    ex.images = set()                                                                    # the pull "worked" but the image is still not there
    svc = recipe_service(make_service, ex)
    out = apply_and_wait(svc, plan(svc)["plan_id"])
    assert out["state"] == "failed" and "its check failed" in out["error"] and out["result"]["steps"][0]["verified"] is False


def test_a_failed_pull_reports_the_error(make_service):
    ex = FakeExecutor({PULL: fail(PULL, "Error response from daemon: pull access denied for llama-cpp-rocm63", 1)})
    svc = recipe_service(make_service, ex)
    out = apply_and_wait(svc, plan(svc)["plan_id"])
    assert out["state"] == "failed" and "pull access denied" in out["error"] and ex.calls.count(PULL) == 1


def test_an_expired_plan_is_refused(make_service):
    now = [1000.0]
    svc = recipe_service(make_service, FakeExecutor({PULL: ok(PULL)}))
    svc.recipes._clock = lambda: now[0]
    p = plan(svc)
    now[0] += PLAN_TTL_SECONDS + 1
    with pytest.raises(PermissionDenied, match="expired"):
        svc.dispatch("recipe_apply", {"plan_id": p["plan_id"]}, "t")
    now[0] = 1000.0 + PLAN_TTL_SECONDS - 1
    p2 = plan(svc)
    now[0] += PLAN_TTL_SECONDS - 5
    assert apply_and_wait(svc, p2["plan_id"])["state"] == "done"                        # still valid just before the end


def test_a_plan_whose_inputs_changed_is_refused(make_service):
    svc = recipe_service(make_service, FakeExecutor({PULL: ok(PULL)}))
    p = plan(svc)
    svc.config = __import__("dataclasses").replace(svc.config, recipe_images=("other:1",))      # the owner changed the list meanwhile
    svc.recipes.config = svc.config
    svc.recipes._ctx.config = svc.config
    with pytest.raises(PermissionDenied, match="allow-list"):
        svc.dispatch("recipe_apply", {"plan_id": p["plan_id"]}, "t")


def test_a_tampered_plan_is_refused(make_service):
    svc = recipe_service(make_service, FakeExecutor({PULL: ok(PULL)}))
    p = plan(svc)
    stored = svc.recipes._plans[p["plan_id"]]
    svc.recipes._plans[p["plan_id"]] = type(stored)(stored.plan_id, stored.recipe, stored.params, "0" * 64, stored.created, stored.expires, stored.draft)
    with pytest.raises(PermissionDenied, match="no longer matches"):
        svc.dispatch("recipe_apply", {"plan_id": p["plan_id"]}, "t")


def test_unknown_plan_ids(make_service):
    svc = recipe_service(make_service)
    for bad in ("nope", "", "../etc/passwd", "x" * 500):
        with pytest.raises(UnknownJobError, match="unknown plan"):
            svc.dispatch("recipe_apply", {"plan_id": bad}, "t")


def test_two_recipes_cannot_run_at_once(make_service):
    gate = threading.Event()
    ex = FakeExecutor(handler=lambda argv: (gate.wait(5) and ok(argv)) if argv == PULL else None)
    svc = recipe_service(make_service, ex)
    first = svc.dispatch("recipe_apply", {"plan_id": plan(svc)["plan_id"]}, "t")
    for _ in range(100):
        if svc.recipes.busy():
            break
        time.sleep(0.02)
    second = plan(svc)
    with pytest.raises(BusyError, match="another recipe"):
        svc.dispatch("recipe_apply", {"plan_id": second["plan_id"]}, "t")
    gate.set()
    assert svc.jobs.result(first["job_id"], 10)["state"] == "done"
    assert apply_and_wait(svc, second["plan_id"])["state"] == "done"                      # the refused plan was kept and can run now


# ── audit ─────────────────────────────────────────────────────────────────────────────────────────
def test_every_call_and_every_step_is_audited_in_order(make_service):
    svc = recipe_service(make_service, FakeExecutor({PULL: ok(PULL)}))
    p = plan(svc)
    job = apply_and_wait(svc, p["plan_id"])
    lines = svc.audit.tail(20)
    actions = [(l["source"], l["action"]) for l in lines]
    jid = job["job_id"]
    assert actions == [("t", "recipe_plan"), ("t", "recipe_apply"), ("recipe", f"recipe_apply.{jid}.step1"), ("job", f"recipe_apply.{jid}")]
    step = lines[2]
    assert step["args"] == {"recipe": "image_pull", "plan_id": p["plan_id"], "step": 1, "argv": list(PULL)} and step["ok"] is True
    assert lines[3]["ok"] is True


def test_a_failed_step_is_audited_as_failed(make_service):
    svc = recipe_service(make_service, FakeExecutor({PULL: fail(PULL, "denied")}))
    apply_and_wait(svc, plan(svc)["plan_id"])
    step = next(l for l in svc.audit.tail(20) if l["source"] == "recipe")
    assert step["ok"] is False and step["error"] == "denied"
    assert svc.audit.tail(1)[0]["ok"] is False


def test_refused_calls_are_audited_too(make_service):
    svc = recipe_service(make_service)
    with pytest.raises(ActionError):
        plan(svc, params={"image": "evil:1"})
    last = svc.audit.tail(1)[0]
    assert last["action"] == "recipe_plan" and last["ok"] is False and "allow-list" in last["error"]


# ── amd_gpu_access: detection only ────────────────────────────────────────────────────────────────
def amd_service(make_service, tmp_path, modules, groups="alice video render", smi_ok=True, **kw):
    proc = tmp_path / "proc"
    proc.mkdir(exist_ok=True)
    if modules is not None:
        (proc / "modules").write_text(modules)
    results = {("id", "-nG"): ok(("id",), groups + "\n"), ("id", "-un"): ok(("id",), "alice\n")}
    results[("rocm-smi", "--showid")] = ok(("rocm-smi",), "GPU[0]") if smi_ok else fail(("rocm-smi",), "not found", 127)
    svc = recipe_service(make_service, FakeExecutor(results), **kw)
    svc.recipes._ctx.proc_root = proc
    svc.recipes._ctx.host_root = tmp_path / "host"                 # the "/" of a stand-in machine: its /dev/kfd and /dev/dri are built by the test
    return svc


def host_files(tmp_path, *paths):
    for p in paths:
        f = tmp_path / "host" / p.lstrip("/")
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("")


def test_amd_gpu_access_reports_what_is_missing_and_offers_no_steps(make_service, tmp_path):
    svc = amd_service(make_service, tmp_path, "nvidia 1 0 - Live\n", groups="alice", smi_ok=False)
    p = plan(svc, "amd_gpu_access", {})
    assert p["steps"] == [] and p["applicable"] is False and "Nothing to apply" in p["note"]
    text = " | ".join(p["missing"])
    for expected in ("amdgpu kernel driver is not loaded", "/dev/kfd does not exist", "not in the group(s) render, video", "rocm-smi does not run", "never installs drivers"):
        assert expected in text, expected
    assert "sudo usermod -aG video,render alice" in text and "root helper" in text          # explained by hand; the helper is not installed here
    assert not any(c[0] in ("sudo", "usermod", "apt", "apt-get") for c in svc.executor.calls)


def test_amd_gpu_access_on_a_ready_machine(make_service, tmp_path):
    host_files(tmp_path, "/dev/kfd", "/dev/dri/renderD128", "/dev/dri/card1")
    svc = amd_service(make_service, tmp_path, "amdgpu 100 0 - Live 0x0\n")
    p = plan(svc, "amd_gpu_access", {})
    assert "the amdgpu kernel driver is loaded" in p["already_done"] and "rocm-smi runs" in p["already_done"]
    assert "render nodes present: /dev/dri/renderD128" in p["already_done"] and "/dev/kfd exists (the ROCm compute interface)" in p["already_done"]
    assert any("is in the groups video and render" in d for d in p["already_done"])
    assert p["missing"] == []


def test_amd_gpu_access_sees_only_the_stand_in_machine(make_service, tmp_path):
    """/dev/kfd exists on a real AMD node; the plan for a stand-in without it must still say it is missing."""
    p = plan(amd_service(make_service, tmp_path, "amdgpu 100 0 - Live 0x0\n"), "amd_gpu_access", {})
    assert "/dev/kfd exists (the ROCm compute interface)" not in p["already_done"] and any("/dev/kfd does not exist" in m for m in p["missing"])
    assert any("no /dev/dri/renderD* device" in m for m in p["missing"])


def test_amd_gpu_access_cannot_be_applied_and_takes_no_parameters(make_service, tmp_path):
    svc = amd_service(make_service, tmp_path, "amdgpu 1 0 - Live 0x0\n")
    p = plan(svc, "amd_gpu_access", {})
    with pytest.raises(BadArguments, match="only reports"):
        svc.dispatch("recipe_apply", {"plan_id": p["plan_id"]}, "t")
    with pytest.raises(BadArguments, match="takes no parameters"):
        plan(svc, "amd_gpu_access", {"anything": 1})


def test_an_unreadable_proc_modules_is_said_not_guessed(make_service, tmp_path):
    p = plan(amd_service(make_service, tmp_path, None), "amd_gpu_access", {})
    assert any("could not read /proc/modules" in m for m in p["missing"]) and not any("amdgpu kernel driver is loaded" in d for d in p["already_done"])


# ── the table ─────────────────────────────────────────────────────────────────────────────────────
def test_recipes_are_built_in_code_and_carry_no_free_text_parameters():
    assert set(RECIPES) == {"image_pull", "model_trash", "model_copy_ssh", "model_pull", "model_copy", "amd_gpu_access", "docker_install", "docker_group", "nvidia_container_toolkit", "wol_enable"}
    for r in RECIPES.values():
        assert callable(r.draft) and callable(r.validate)


def test_the_digest_depends_on_every_command():
    from ainode.recipes import Step
    base = digest_of("r", {"a": 1}, (Step("x", ("a", "b"), ("v",)),))
    assert base == digest_of("r", {"a": 1}, (Step("renamed description", ("a", "b"), ("v",)),))      # the wording is not part of what runs
    assert base != digest_of("r", {"a": 1}, (Step("x", ("a", "c"), ("v",)),))
    assert base != digest_of("r", {"a": 1}, (Step("x", ("a", "b"), ("w",)),))
    assert base != digest_of("r", {"a": 2}, (Step("x", ("a", "b"), ("v",)),))
    assert base != digest_of("q", {"a": 1}, (Step("x", ("a", "b"), ("v",)),))


# ── doctor ────────────────────────────────────────────────────────────────────────────────────────
def test_doctor_shows_the_recipe_state(tmp_path):
    from ainode.cli import run_doctor
    assert {c.name: c for c in run_doctor(str(write_config(tmp_path)), FakeExecutor(), check_port=False)}["recipes"].detail.startswith("off")
    from ainode.config import hash_token
    path = write_config(tmp_path, recipes_enabled=True, recipe_images=["a:1"], token_sha256=hash_token("t"))
    c = {c.name: c for c in run_doctor(str(path), FakeExecutor(), check_port=False)}["recipes"]
    assert c.status == "ok" and "image_pull may pull: a:1" in c.detail


# ── over the doors ────────────────────────────────────────────────────────────────────────────────
def test_over_rest_the_plan_and_the_apply_work_and_need_the_token(make_service):
    from starlette.testclient import TestClient
    from ainode.server import build_app
    svc = recipe_service(make_service, FakeExecutor({PULL: ok(PULL)}))
    anonymous = TestClient(build_app(svc), base_url="http://127.0.0.1:8700")
    assert anonymous.get("/api/recipe_list").status_code == 401
    c = TestClient(build_app(svc), base_url="http://127.0.0.1:8700", headers={"Authorization": f"Bearer {TOKEN}"})
    assert [r["id"] for r in c.get("/api/recipe_list").json()["result"]] == list(RECIPES)
    assert c.post("/api/recipe_apply", json={"plan_id": "nope"}).status_code == 404
    # recipe_plan is a read action, so REST gets it with GET and the arguments in the query string; params is a mapping and goes through MCP
    assert c.get("/api/recipe_plan", params={"recipe": "amd_gpu_access"}).status_code == 200


def test_over_mcp_the_plan_and_the_apply_work(make_service):
    import anyio
    from mcp.shared.memory import create_connected_server_and_client_session
    from ainode.server import build_app
    svc = recipe_service(make_service, FakeExecutor({PULL: ok(PULL)}))
    mcp = build_app(svc).state.mcp

    async def run():
        async with create_connected_server_and_client_session(mcp._mcp_server) as client:
            tools = {t.name: t for t in (await client.list_tools()).tools}
            assert tools["recipe_plan"].annotations.readOnlyHint is True and tools["recipe_apply"].annotations.readOnlyHint is False
            assert set(tools["recipe_plan"].inputSchema["properties"]) == {"recipe", "params"} and set(tools["recipe_apply"].inputSchema["properties"]) == {"plan_id"}
            planned = await client.call_tool("recipe_plan", {"recipe": "image_pull", "params": {"image": IMAGE}})
            assert not planned.isError and IMAGE in planned.content[0].text
            denied = await client.call_tool("recipe_plan", {"recipe": "image_pull", "params": {"image": "evil:1"}})
            assert denied.isError and "allow-list" in denied.content[0].text

    anyio.run(run)


def test_the_nodes_own_step_runner_also_enforces_exactly_n_lines(make_service, monkeypatch):
    """The rule that a key file holds exactly one `pub:` record is enforced where the node runs steps itself, not only in the root helper."""
    from ainode import recipes
    step = recipes.Step("check", ("echo", "x"), ("gpg-check",), exact_lines=(("pub:", 1),))
    monkeypatch.setitem(recipes.RECIPES, "image_pull", recipes.Recipe("image_pull", "x", {}, lambda ctx, p: recipes.Draft(steps=(step,)), lambda ctx, p: {}))
    for output, state in (("pub:a\nfpr:b\n", "done"), ("pub:a\npub:b\n", "failed"), ("fpr:b\n", "failed")):
        ex = FakeExecutor({("echo", "x"): ok(("echo",)), ("gpg-check",): ok(("gpg-check",), output)})
        svc = recipe_service(make_service, ex)
        assert apply_and_wait(svc, plan(svc, params={})["plan_id"])["state"] == state, output


def test_image_pull_takes_an_image_from_a_registry_on_the_lan(make_service):
    registry = "10.0.3.1:5000/llama-cpu-vulkan:avx2"                 # docs/images-via-registry.md
    svc = recipe_service(make_service, recipe_images=[registry])
    p = plan(svc, params={"image": registry})
    assert p["steps"][0]["argv"] == ["docker", "pull", registry]
    with pytest.raises(PermissionDenied, match="allow-list"):
        plan(svc, params={"image": "10.0.3.1:5000/other:1"})              # still only what the owner listed
