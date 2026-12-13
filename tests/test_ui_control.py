"""Loading and stopping models from the page: off unless the owner sets ui_control: true; only four actions; a trusted browser or the token; always audited."""
from pathlib import Path
import pytest

from ainode.config import ConfigError, load_config
from ainode.server import UI_ACTIONS

from conftest import FakeDocker, FakeExecutor, ok, prepare_presets, write_config
from test_server import client_for  # noqa: F401  (fixture)

TOKEN = "s3cret"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
HEADER = {"X-AINode-UI": "1"}


@pytest.fixture(autouse=True)
def _folders(tmp_path):
    prepare_presets(tmp_path)


def trusted(client_for, **kw):
    kw.setdefault("ui_control", True)
    svc, c = client_for(token=TOKEN, **kw)
    assert c.post("/ui/register", json={"name": "laptop"}, headers=AUTH).status_code == 200            # the browser now holds the cookie
    return svc, c


def act(c, action="preset_stop", args=None, headers=HEADER):
    return c.post("/ui/act", json={"action": action, "args": args if args is not None else {"preset": "example-model"}}, headers=headers)


# ── the switch ────────────────────────────────────────────────────────────────────────────────────
def test_it_is_off_by_default(tmp_path):
    assert load_config(write_config(tmp_path)).ui_control is False


def test_it_is_refused_without_a_token(tmp_path):
    with pytest.raises(ConfigError, match="ui_control: true is refused without a token"):
        load_config(write_config(tmp_path, ui_control=True))


@pytest.mark.parametrize("value", ["yes", 1, "true", []])
def test_it_must_be_a_boolean(tmp_path, value):
    with pytest.raises(ConfigError, match="ui_control must be true or false"):
        load_config(write_config(tmp_path, ui_control=value))


def test_node_info_tells_the_page_whether_it_may_act(client_for):
    _, off = client_for(token=TOKEN)
    assert off.get("/api/node_info", headers=AUTH).json()["result"]["ui_control"] is False
    _, on = client_for(token=TOKEN, ui_control=True)
    assert on.get("/api/node_info", headers=AUTH).json()["result"]["ui_control"] is True


def test_when_off_a_trusted_browser_cannot_post_and_the_token_is_told_why(client_for):
    svc, c = client_for(token=TOKEN)
    c.post("/ui/register", json={"name": "laptop"}, headers=AUTH)
    assert act(c).status_code == 401                                                   # the cookie opens nothing
    r = act(c, headers={**HEADER, **AUTH})
    assert r.status_code == 403 and "ui_control" in r.json()["error"]


# ── what it may do ────────────────────────────────────────────────────────────────────────────────
def test_the_page_may_only_load_stop_run_the_speed_test_power_the_node_set_image_engines_switch_the_shell_hash_models_and_recipes():
    assert UI_ACTIONS == ("preset_load_start", "model_load_start", "preset_stop", "profile_load_start", "profile_stop", "profile_save", "profile_trash", "node_benchmark_start",
                          "node_shutdown", "node_shutdown_cancel", "node_suspend", "node_wake", "image_engine_register", "image_engine_forget", "hardware_update", "shell_off", "shell_on", "model_checksum", "recipe_plan", "recipe_apply", "network_checks_set", "update_apply")


@pytest.mark.parametrize("action", ["recipe_list", "job_result", "node_info", "shell_run", "nope"])
def test_any_other_action_is_refused_even_for_a_trusted_browser_with_the_token(client_for, action):
    _, c = trusted(client_for)
    r = act(c, action, {}, headers={**HEADER, **AUTH})
    assert r.status_code == 403 and "the page may only" in r.json()["error"]


def test_a_trusted_browser_stops_a_model_and_it_is_audited_as_the_page(client_for):
    ex = FakeDocker()
    ex.running["ainode-example-model"] = "/dev/dri/card1 "
    svc, c = trusted(client_for, executor=ex)
    r = act(c)
    assert r.status_code == 200, r.text
    assert "ainode-example-model" not in ex.running
    line = [x for x in svc.audit.tail(20) if x["action"] == "preset_stop"][-1]
    assert line["source"] == "ui" and line["ok"] is True and line["args"] == {"preset": "example-model"}


def test_a_trusted_browser_starts_a_load_and_gets_a_job_to_follow(client_for):
    ex = FakeDocker()
    svc, c = trusted(client_for, executor=ex)
    r = act(c, "preset_load_start", {"preset": "example-model", "gpu": "0"})
    assert r.status_code == 200, r.text
    job = r.json()["result"]["job_id"]
    assert c.get("/api/job_result", params={"job_id": job, "wait": 5}).json()["result"]["state"] in ("done", "running")          # the cookie reads it, as the page does
    assert "ainode-example-model" in ex.running or ex.runs() == ["ainode-example-model"]


def test_the_token_works_too_for_a_script_that_sets_the_header(client_for):
    ex = FakeDocker()
    ex.running["ainode-example-model"] = "/dev/dri/card1 "
    _, c = client_for(token=TOKEN, ui_control=True, executor=ex)
    assert act(c, headers={**HEADER, **AUTH}).status_code == 200


# ── what the node asks of the request ─────────────────────────────────────────────────────────────
def test_the_header_a_foreign_page_cannot_send_is_required(client_for):
    ex = FakeDocker()
    ex.running["ainode-example-model"] = "/dev/dri/card1 "
    _, c = trusted(client_for, executor=ex)
    r = act(c, headers={})
    assert r.status_code == 403 and "X-AINode-UI" in r.json()["error"] and "ainode-example-model" in ex.running


def test_an_origin_that_is_not_the_nodes_own_is_refused(client_for):
    ex = FakeDocker()
    ex.running["ainode-example-model"] = "/dev/dri/card1 "
    _, c = trusted(client_for, executor=ex)
    r = act(c, headers={**HEADER, "Origin": "http://evil.example"})
    assert r.status_code == 403 and "another origin" in r.json()["error"] and "ainode-example-model" in ex.running
    own = act(c, headers={**HEADER, "Origin": c.base_url.__str__().rstrip("/")})
    assert own.status_code == 200 and "ainode-example-model" not in ex.running


@pytest.mark.parametrize("body", [None, [], {"args": {}}, {"action": 5}, {"action": "preset_stop", "args": []}])
def test_a_bad_body_is_a_400(client_for, body):
    _, c = trusted(client_for)
    r = c.post("/ui/act", json=body, headers=HEADER)
    assert r.status_code == 400


def test_the_permission_levels_still_apply_in_read_only_mode(client_for):
    ex = FakeDocker()
    ex.running["ainode-example-model"] = "/dev/dri/card1 "
    svc, c = trusted(client_for, executor=ex, mode="read_only")
    r = act(c)
    assert r.status_code == 403 and "read_only" in r.json()["error"] and "ainode-example-model" in ex.running
    assert [x for x in svc.audit.tail(20) if x["action"] == "preset_stop"][-1]["ok"] is False


def test_a_forgotten_browser_cannot_act(client_for):
    _, c = trusted(client_for)
    c.post("/ui/forget")
    assert act(c).status_code == 401


def test_the_page_carries_the_control_hooks_and_no_outside_scripts(client_for):
    _, c = client_for(token=TOKEN)
    page = c.get("/ui").text
    assert "/ui/act" in page and "X-AINode-UI" in page and 'id="control"' in page
    assert "<script src" not in page and "http://" not in page.replace("http://127.0.0.1", "") .split("<script>")[0]      # the page works on an isolated network


def test_the_benchmark_page_has_its_button_dialog_and_start_form():
    from pathlib import Path
    html = (Path(__file__).resolve().parent.parent / "src" / "ainode" / "web" / "index.html").read_text(encoding="utf-8")
    for needle in ('id="benchOpen"', '<dialog id="bench"', 'id="benchSummary"', 'id="benchHistory"', 'id="benchForm"', "node_benchmark_start", 'safe("benchmark_results"'):
        assert needle in html, needle
    assert 'fetch("http' not in html and "<script src" not in html and "<link" not in html                           # nothing is loaded from outside


def test_the_page_has_the_profile_dialog_and_its_buttons():
    from pathlib import Path
    html = (Path(__file__).resolve().parent.parent / "src" / "ainode" / "web" / "index.html").read_text(encoding="utf-8")
    for needle in ('<dialog id="prof"', 'id="profForm"', 'id="profSteps"', '"profile_save"', '"profile_trash"', '"New profile"', '"Remove"'):
        assert needle in html, needle


def test_the_page_shows_above_4g_and_resizable_bar_per_gpu_from_node_boot():
    from pathlib import Path
    html = (Path(__file__).resolve().parent.parent / "src" / "ainode" / "web" / "index.html").read_text(encoding="utf-8")
    for needle in ('safe("node_boot")', '"Above 4G"', '"Resizable BAR"', 'bars.above_4g', 'bars.large_bar', '"tag " + (on ? "ok" : "crit")'):
        assert needle in html, needle


def test_the_page_starts_a_checksum_of_a_model_file_and_its_result_is_kept(tmp_path, client_for):
    svc, c = trusted(client_for)
    folder = next(iter(svc.presets.values())).folders[0]
    (Path(folder) / "small.gguf").write_bytes(b"model")
    r = act(c, "model_checksum", {"folder": folder, "file": "small.gguf"})
    assert r.status_code == 200 and "job_id" in r.json()["result"]
    job = svc.jobs.result(r.json()["result"]["job_id"], 20)
    assert job["state"] == "done" and len(job["result"]["sha256"]) == 64 and job["result"]["matches"] is None


def test_the_page_plans_a_recipe_and_runs_the_plan_it_was_approved_with(client_for):
    image = "llama-cpp-rocm63:v2"
    pull, inspect = ("docker", "pull", image), ("docker", "image", "inspect", "--format", "{{.Id}}", image)
    ex = FakeExecutor({pull: ok(pull, "Status: Downloaded newer image")})
    svc, c = trusted(client_for, executor=ex, recipes_enabled=True, recipe_images=[image])
    planned = act(c, "recipe_plan", {"recipe": "image_pull", "params": {"image": image}})
    assert planned.status_code == 200, planned.text
    plan = planned.json()["result"]
    assert plan["applicable"] is True and plan["steps"][0]["argv"] == list(pull)
    started = act(c, "recipe_apply", {"plan_id": plan["plan_id"]})
    assert started.status_code == 200, started.text
    job = svc.jobs.result(started.json()["result"]["job_id"], 20)
    assert job["state"] == "done" and job["result"]["ok"] is True
    assert act(c, "recipe_apply", {"plan_id": plan["plan_id"]}).status_code != 200          # a plan runs once
