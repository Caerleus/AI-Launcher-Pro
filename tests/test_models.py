"""The model files on the machine: node_models (read-only) and the recipe model_trash (moves a file no preset uses, never deletes)."""
import pytest

from ainode.executor import SubprocessExecutor
from ainode.models import MODEL_FILE, TRASH_DIR, scan
from ainode.recipes import RecipeError
from ainode.service import PermissionDenied

from conftest import FakeExecutor, add_preset, prepare_presets

TOKEN = "model-test-token"


@pytest.fixture(autouse=True)
def _folders(tmp_path):
    prepare_presets(tmp_path)


def put(tmp_path, name, size=0, folder="models"):
    d = tmp_path / folder
    d.mkdir(exist_ok=True)
    (d / name).write_bytes(b"x" * size)
    return d / name


def rows(svc):
    return {m["file"]: m for m in svc.dispatch("node_models", {}, "t")["models"]}


# ── node_models ───────────────────────────────────────────────────────────────────────────────────
def test_a_model_has_its_size_and_the_presets_that_use_it(make_service, tmp_path):
    svc = make_service()                                  # the helper rewrites the example's model file when it builds the node: put files after it
    put(tmp_path, "example-model-Q4_K_M.gguf", 2000)
    out = svc.dispatch("node_models", {}, "t")
    m = next(x for x in out["models"] if x["file"] == "example-model-Q4_K_M.gguf")
    assert m["size_bytes"] == 2000 and m["used_by"] == ["example-model"] and m["kind"] == "model" and m["shards"] == 1 and m["modified"].endswith("Z")
    assert out["missing"] == []


def test_a_file_no_preset_uses_says_so(make_service, tmp_path):
    put(tmp_path, "forgotten.gguf", 5_000_000_000 // 1000)
    svc = make_service()
    assert rows(svc)["forgotten.gguf"]["used_by"] == []
    folder = svc.dispatch("node_models", {}, "t")["folders"][0]
    assert folder["unused_bytes"] == 5_000_000 and folder["models_bytes"] >= 5_000_000 and folder["free_bytes"] > 0 and folder["readable"] is True


def test_other_files_and_sub_folders_are_not_models(make_service, tmp_path):
    put(tmp_path, "notes.txt", 10)
    put(tmp_path, "inner.gguf", 10, folder="models/sub")
    assert not {"notes.txt", "inner.gguf"} & set(rows(make_service()))


def test_shards_are_one_model_and_a_preset_on_the_first_uses_them_all(make_service, tmp_path):
    add_preset(tmp_path, "big", 8300, file="big-00001-of-00002.gguf")
    put(tmp_path, "big-00001-of-00002.gguf", 300)
    put(tmp_path, "big-00002-of-00002.gguf", 200)
    put(tmp_path, "lone-00001-of-00002.gguf", 7)          # a shard group nothing uses
    r = rows(make_service())
    assert r["big-00001-of-00002.gguf"]["size_bytes"] == 500 and r["big-00001-of-00002.gguf"]["shards"] == 2
    assert r["big-00001-of-00002.gguf"]["files"] == ["big-00001-of-00002.gguf", "big-00002-of-00002.gguf"] and r["big-00001-of-00002.gguf"]["used_by"] == ["big"]
    assert "big-00002-of-00002.gguf" not in r and r["lone-00001-of-00002.gguf"]["used_by"] == []


@pytest.mark.parametrize("arg", [["--mmproj", "/models/proj-f16.gguf"], ["--mmproj=/models/proj-f16.gguf"]])
def test_an_mmproj_in_a_preset_counts_as_a_use_of_that_file(make_service, tmp_path, arg):
    add_preset(tmp_path, "vision", 8300, args=arg)
    put(tmp_path, "proj-f16.gguf", 40)
    put(tmp_path, "mmproj-other.gguf", 40)
    r = rows(make_service())
    assert r["proj-f16.gguf"]["used_by"] == ["vision"] and r["proj-f16.gguf"]["kind"] == "model"
    assert r["mmproj-other.gguf"]["used_by"] == [] and r["mmproj-other.gguf"]["kind"] == "mmproj"


def test_an_mmproj_outside_the_model_folder_is_ignored(make_service, tmp_path):
    add_preset(tmp_path, "vision", 8300, args=["--mmproj", "/etc/passwd.gguf", "--mmproj", "/models/../x.gguf"])
    assert all(m["used_by"] != ["vision"] or m["file"] == "vision.gguf" for m in make_service().dispatch("node_models", {}, "t")["models"])


def test_a_preset_whose_model_is_gone_is_listed(make_service, tmp_path):
    svc = make_service()
    (tmp_path / "models" / "example-model-Q4_K_M.gguf").unlink()
    out = svc.dispatch("node_models", {}, "t")
    assert out["missing"] == [{"preset": "example-model", "file": "example-model-Q4_K_M.gguf", "folders": [str(tmp_path / "models")]}]


def test_the_same_file_in_two_folders_is_used_only_where_the_node_would_find_it(make_service, tmp_path):
    second = tmp_path / "models2"
    second.mkdir()
    add_preset(tmp_path, "twin", 8300)
    import yaml
    path = tmp_path / "presets" / "twin.yaml"
    data = yaml.safe_load(path.read_text())
    data["folders"] = [str(tmp_path / "models"), str(second)]
    path.write_text(yaml.safe_dump(data))
    (second / "twin.gguf").write_bytes(b"y" * 9)
    out = make_service().dispatch("node_models", {}, "t")["models"]
    twin = [m for m in out if m["file"] == "twin.gguf"]
    assert {(m["folder"], tuple(m["used_by"])) for m in twin} == {(str(tmp_path / "models"), ("twin",)), (str(second), ())}


def test_an_unreadable_or_absent_folder_does_not_break_the_answer(make_service, tmp_path):
    add_preset(tmp_path, "ghost", 8300, folders=[str(tmp_path / "not-here")])
    out = make_service().dispatch("node_models", {}, "t")
    folders = {f["path"]: f for f in out["folders"]}
    assert folders[str(tmp_path / "not-here")]["readable"] is False and folders[str(tmp_path / "models")]["readable"] is True
    assert [m["preset"] for m in out["missing"]] == ["ghost"]


def test_the_trash_folder_is_counted_and_never_listed_as_a_model(make_service, tmp_path):
    put(tmp_path, "old.gguf", 123, folder=f"models/{TRASH_DIR}")
    svc = make_service()
    folder = svc.dispatch("node_models", {}, "t")["folders"][0]
    assert folder["trash_bytes"] == 123 and folder["trash_files"] == 1 and "old.gguf" not in rows(svc)


def test_node_models_works_in_read_only_mode_and_runs_no_command(make_service, tmp_path):
    ex = FakeExecutor()
    make_service(ex, mode="read_only").dispatch("node_models", {}, "t")
    assert ex.calls == []


@pytest.mark.parametrize("name", ["a.gguf", "Qwen3.8-27B-IQ3_S.gguf", "m-00001-of-00003.gguf", "x(1).gguf"])
def test_plain_model_names_are_accepted(name):
    assert MODEL_FILE.fullmatch(name)


@pytest.mark.parametrize("name", ["../a.gguf", "a/b.gguf", "a b.gguf", "a.bin", ".hidden.gguf", "a;rm.gguf", "", "a.gguf\n"])
def test_other_names_are_refused(name):
    assert not MODEL_FILE.fullmatch(name)


# ── model_trash ───────────────────────────────────────────────────────────────────────────────────
def trash_service(make_service, ex=None, **kw):
    return make_service(ex or SubprocessExecutor(), token=TOKEN, recipes_enabled=True, **kw)


def trash_plan(svc, file, folder=None, tmp_path=None):
    return svc.dispatch("recipe_plan", {"recipe": "model_trash", "params": {"folder": folder or str(tmp_path / "models"), "file": file}}, "t")


def run(svc, plan_id):
    return svc.jobs.result(svc.dispatch("recipe_apply", {"plan_id": plan_id}, "t")["job_id"], 20)


def test_the_plan_shows_a_rename_and_nothing_that_deletes(make_service, tmp_path):
    put(tmp_path, "old.gguf", 10)
    p = trash_plan(trash_service(make_service), "old.gguf", tmp_path=tmp_path)
    folder = str(tmp_path / "models")
    assert [s["argv"] for s in p["steps"]] == [["mkdir", "-p", f"{folder}/{TRASH_DIR}"], ["mv", "-n", "--", f"{folder}/old.gguf", f"{folder}/{TRASH_DIR}/old.gguf"]]
    assert not any(a in ("rm", "rmdir", "unlink", "shred", "cp") for s in p["steps"] for a in s["argv"][:1])
    assert p["reversible"] and f"mv {folder}/{TRASH_DIR}/old.gguf {folder}/old.gguf" in p["undo"] and "by hand" in p["after_apply"][0]
    assert (tmp_path / "models" / "old.gguf").exists() and not (tmp_path / "models" / TRASH_DIR).exists()          # planning changed nothing


def test_applying_moves_the_file_for_real_and_it_can_be_moved_back(make_service, tmp_path):
    put(tmp_path, "old.gguf", 10)
    svc = trash_service(make_service)
    result = run(svc, trash_plan(svc, "old.gguf", tmp_path=tmp_path)["plan_id"])
    assert result["state"] == "done"
    assert not (tmp_path / "models" / "old.gguf").exists() and (tmp_path / "models" / TRASH_DIR / "old.gguf").read_bytes() == b"x" * 10
    assert "old.gguf" not in rows(svc) and svc.dispatch("node_models", {}, "t")["folders"][0]["trash_bytes"] == 10


def test_every_shard_moves_together(make_service, tmp_path):
    put(tmp_path, "z-00001-of-00002.gguf", 5)
    put(tmp_path, "z-00002-of-00002.gguf", 6)
    svc = trash_service(make_service)
    p = trash_plan(svc, "z-00001-of-00002.gguf", tmp_path=tmp_path)
    assert len(p["steps"]) == 3
    assert run(svc, p["plan_id"])["state"] == "done"
    assert sorted(x.name for x in (tmp_path / "models" / TRASH_DIR).iterdir()) == ["z-00001-of-00002.gguf", "z-00002-of-00002.gguf"]


def test_a_model_a_preset_uses_is_refused_and_says_which(make_service, tmp_path):
    put(tmp_path, "example-model-Q4_K_M.gguf", 10)
    with pytest.raises(Exception, match="used by example-model"):
        trash_plan(trash_service(make_service), "example-model-Q4_K_M.gguf", tmp_path=tmp_path)
    assert (tmp_path / "models" / "example-model-Q4_K_M.gguf").exists()


def test_an_mmproj_a_preset_uses_is_refused_too(make_service, tmp_path):
    add_preset(tmp_path, "vision", 8300, args=["--mmproj", "/models/proj.gguf"])
    put(tmp_path, "proj.gguf", 3)
    with pytest.raises(Exception, match="used by vision"):
        trash_plan(trash_service(make_service), "proj.gguf", tmp_path=tmp_path)


@pytest.mark.parametrize("folder,file", [("/etc", "x.gguf"), ("{models}/..", "x.gguf"), ("{models}", "../x.gguf"), ("{models}", "missing.gguf"), ("{models}", "x.bin"), ("{models}", "a b.gguf")])
def test_only_a_listed_folder_and_a_plain_model_file_are_accepted(make_service, tmp_path, folder, file):
    put(tmp_path, "x.gguf", 1)
    svc = trash_service(make_service)
    with pytest.raises(Exception):
        svc.dispatch("recipe_plan", {"recipe": "model_trash", "params": {"folder": folder.format(models=tmp_path / "models"), "file": file}}, "t")


def test_unknown_parameters_are_refused(make_service, tmp_path):
    put(tmp_path, "x.gguf", 1)
    with pytest.raises(Exception, match="takes only"):
        trash_service(make_service).dispatch("recipe_plan", {"recipe": "model_trash", "params": {"folder": str(tmp_path / "models"), "file": "x.gguf", "dest": "/tmp"}}, "t")


def test_it_never_overwrites_a_file_already_set_aside(make_service, tmp_path):
    put(tmp_path, "old.gguf", 10)
    put(tmp_path, "old.gguf", 99, folder=f"models/{TRASH_DIR}")
    p = trash_plan(trash_service(make_service), "old.gguf", tmp_path=tmp_path)
    assert p["applicable"] is False and "already has old.gguf" in p["missing"][0]
    assert (tmp_path / "models" / TRASH_DIR / "old.gguf").read_bytes() == b"x" * 99


def test_a_plan_made_before_a_preset_took_the_file_no_longer_runs(make_service, tmp_path):
    put(tmp_path, "later.gguf", 4)
    svc = trash_service(make_service)
    p = trash_plan(svc, "later.gguf", tmp_path=tmp_path)
    add_preset(tmp_path, "later-user", 8300, file="later.gguf")
    svc.presets.update(__import__("ainode.presets", fromlist=["load_presets"]).load_presets(tmp_path / "presets"))
    with pytest.raises(Exception, match="used by later-user"):
        svc.dispatch("recipe_apply", {"plan_id": p["plan_id"]}, "t")
    assert (tmp_path / "models" / "later.gguf").exists()


def test_the_recipe_is_off_unless_the_owner_turned_recipes_on(make_service, tmp_path):
    put(tmp_path, "old.gguf", 10)
    with pytest.raises(Exception, match="recipes are off"):
        make_service(SubprocessExecutor()).dispatch("recipe_plan", {"recipe": "model_trash", "params": {"folder": str(tmp_path / "models"), "file": "old.gguf"}}, "t")
    assert (tmp_path / "models" / "old.gguf").exists()


def test_scan_alone_changes_nothing(make_service, tmp_path):
    put(tmp_path, "keep.gguf", 10)
    before = sorted(p.name for p in (tmp_path / "models").iterdir())
    scan(make_service().presets)
    assert sorted(p.name for p in (tmp_path / "models").iterdir()) == before


# ── what counts as a use: a file in use must never be offered to model_trash ─────────────────────
def refused(svc, tmp_path, file):
    with pytest.raises(PermissionDenied, match="is used by"):
        svc.dispatch("recipe_plan", {"recipe": "model_trash", "params": {"folder": str(tmp_path / "models"), "file": file}}, "t")


@pytest.mark.parametrize("arg", [["--model-draft", "/models/side.gguf"], ["-md", "/models/side.gguf"], ["--lora=/models/side.gguf"]])
def test_any_model_file_in_the_arguments_of_a_preset_is_in_use(make_service, tmp_path, arg):
    add_preset(tmp_path, "main", 8300, args=arg)
    put(tmp_path, "side.gguf", 40)
    svc = make_service(token=TOKEN, recipes_enabled=True)
    assert rows(svc)["side.gguf"]["used_by"] == ["main"]
    refused(svc, tmp_path, "side.gguf")


def test_a_model_chosen_directly_in_a_profile_is_in_use(make_service, tmp_path):
    from ainode.profiles import Profile
    path = put(tmp_path, "free.gguf", 40)
    svc = make_service(token=TOKEN, recipes_enabled=True)
    assert rows(svc)["free.gguf"]["used_by"] == []
    svc.profiles["p"] = Profile.model_validate({"id": "p", "steps": [{"file": str(path), "image": "i:1", "gpu": "0"}]})       # saved while the node runs
    assert rows(svc)["free.gguf"]["used_by"] == ["profile p"]
    assert next(m for m in svc.dispatch("model_search", {}, "t")["models"] if m["file"] == "free.gguf")["used_by"] == ["profile p"]
    refused(svc, tmp_path, "free.gguf")


def test_the_target_of_a_link_a_preset_uses_is_in_use_too(make_service, tmp_path):
    add_preset(tmp_path, "linked", 8300, file="link.gguf")
    target = put(tmp_path, "kept-elsewhere.gguf", 40)
    link = tmp_path / "models" / "link.gguf"
    link.unlink(missing_ok=True)
    link.symlink_to(target)
    svc = make_service(token=TOKEN, recipes_enabled=True)
    assert rows(svc)["kept-elsewhere.gguf"]["used_by"] == ["linked"]
    refused(svc, tmp_path, "kept-elsewhere.gguf")


def test_a_file_a_command_preset_names_is_in_use():
    from ainode.models import uses
    from ainode.presets import Preset
    p = Preset.model_validate({"id": "c", "port": 8300, "gpus": {"0": {}}, "command": {"start": ["/opt/s", "--model=/data/a.gguf"], "stop": ["/opt/s"], "env": {"DRAFT": "/data/b.gguf"}}})
    found = uses({"c": p})
    assert found["/data/a.gguf"] == {"c"} and found["/data/b.gguf"] == {"c"}
