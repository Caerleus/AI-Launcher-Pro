import pytest
import yaml

from ainode.profiles import load_profiles
from ainode.service import ActionFailed, BadArguments, PermissionDenied

from conftest import GPUS, FakeDocker, add_preset, add_profile, prepare_presets

TWO = [{"preset": "example-model", "gpu": "0"}, {"preset": "small-model", "gpu": "1", "context": 4096}]


@pytest.fixture
def world(tmp_path):
    prepare_presets(tmp_path)
    add_preset(tmp_path, "small-model", 8085)
    return tmp_path


def save(svc, **kw):
    return svc.dispatch("profile_save", {"id": "duo", "steps": TWO, **kw}, "t")


def test_a_new_profile_is_written_listed_and_read_back_by_the_loader(world, make_service):
    svc = make_service(FakeDocker(), gpus=GPUS)
    out = save(svc, description="two models")
    assert out == {"profile": "duo", "created": True, "file": "duo.yaml", "previous": None}
    assert svc.dispatch("profile_list", {}, "t")[0]["steps"] == [{"preset": "example-model", "gpu": "0"}, {"preset": "small-model", "gpu": "1", "context": 4096}]
    assert yaml.safe_load((world / "profiles" / "duo.yaml").read_text())["description"] == "two models"
    assert set(load_profiles(world / "profiles", svc.presets, svc.config)) == {"duo"}           # the node starts again with it


def test_replacing_sets_the_old_file_aside_and_never_deletes(world, make_service):
    add_profile(world, "duo", TWO)
    svc = make_service(FakeDocker(), gpus=GPUS)
    out = svc.dispatch("profile_save", {"id": "duo", "steps": [{"preset": "example-model", "gpu": "0"}]}, "t")
    assert out["created"] is False and out["previous"].startswith("duo.") and out["previous"].endswith(".yaml")
    kept = list((world / "profiles" / "_to_delete").glob("duo.*.yaml"))
    assert len(kept) == 1 and len(yaml.safe_load(kept[0].read_text())["steps"]) == 2
    assert len(yaml.safe_load((world / "profiles" / "duo.yaml").read_text())["steps"]) == 1


def test_an_invalid_profile_changes_nothing(world, make_service):
    svc = make_service(FakeDocker(), gpus=GPUS)
    for steps, text in (([{"preset": "nope", "gpu": "0"}], "unknown preset"),
                        ([{"preset": "example-model", "gpu": "0"}, {"preset": "small-model", "gpu": "0"}], "already used"),
                        ([{"preset": "example-model", "gpu": "9"}], "gpu"),
                        ([], "steps")):
        with pytest.raises(BadArguments, match=text):
            svc.dispatch("profile_save", {"id": "duo", "steps": steps}, "t")
    with pytest.raises(BadArguments):
        svc.dispatch("profile_save", {"id": "../x", "steps": TWO}, "t")
    assert not (world / "profiles").exists() or not list((world / "profiles").glob("*.yaml"))
    assert svc.dispatch("profile_list", {}, "t") == []


def test_a_running_profile_cannot_be_replaced_or_removed(world, make_service):
    add_profile(world, "duo", TWO)
    ex = FakeDocker()
    ex.running = {"ainode-small-model": "/dev/dri/renderD129 "}
    svc = make_service(ex, gpus=GPUS)
    with pytest.raises(BadArguments, match="stop it first"):
        save(svc)
    with pytest.raises(BadArguments, match="stop it first"):
        svc.dispatch("profile_trash", {"profile": "duo"}, "t")
    assert (world / "profiles" / "duo.yaml").exists()


def test_trash_moves_the_file_and_forgets_the_profile(world, make_service):
    add_profile(world, "duo", TWO)
    svc = make_service(FakeDocker(), gpus=GPUS)
    out = svc.dispatch("profile_trash", {"profile": "duo"}, "t")
    assert out["profile"] == "duo" and out["moved_to"].startswith("duo.")
    assert not (world / "profiles" / "duo.yaml").exists() and len(list((world / "profiles" / "_to_delete").glob("duo.*.yaml"))) == 1
    assert svc.dispatch("profile_list", {}, "t") == []
    with pytest.raises(BadArguments, match="unknown profile"):
        svc.dispatch("profile_trash", {"profile": "duo"}, "t")


def test_a_file_put_there_by_hand_with_the_same_name_is_not_overwritten(world, make_service):
    svc = make_service(FakeDocker(), gpus=GPUS)
    (world / "profiles").mkdir()
    (world / "profiles" / "duo.yaml").write_text("not: [valid", encoding="utf-8")          # put there by hand after the node started
    with pytest.raises(BadArguments, match="exists"):
        save(svc)
    assert (world / "profiles" / "duo.yaml").read_text() == "not: [valid"


def test_both_actions_are_refused_in_read_only_mode(world, make_service):
    add_profile(world, "duo", TWO)
    svc = make_service(FakeDocker(), gpus=GPUS, mode="read_only")
    with pytest.raises(PermissionDenied):
        save(svc)
    with pytest.raises(PermissionDenied):
        svc.dispatch("profile_trash", {"profile": "duo"}, "t")
    assert (world / "profiles" / "duo.yaml").exists()
