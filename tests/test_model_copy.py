"""Getting a model onto the node: the recipe model_copy_ssh (rsync over ssh, resumable, checked, renamed last), the `.part` listing and model_checksum."""
import hashlib
import shutil
from collections import namedtuple

import pytest

from ainode.config import ConfigError, load_config
from ainode.executor import CommandResult, SubprocessExecutor

from conftest import prepare_presets, write_config

TOKEN = "copy-test-token"
CONTENT = b"gguf-model-bytes" * 100                    # 1600 bytes
SHA = hashlib.sha256(CONTENT).hexdigest()
LISTING = "-rw-r--r--          1,600 2026/11/20 10:00:00 big.gguf\n"


class Rsync(SubprocessExecutor):
    """The node's real commands (stat, mv, test, sh) on a temp folder; only rsync and ssh are played: the 'other machine' holds big.gguf."""

    def __init__(self, listing=LISTING, list_fail=None, transfer_fail=False):
        self.calls, self.listing, self.list_fail, self.transfer_fail = [], listing, list_fail, transfer_fail

    def run(self, argv, timeout=30.0):
        argv = tuple(argv)
        self.calls.append(argv)
        if argv[:2] == ("rsync", "--version") or argv[:2] == ("ssh", "-V"):
            return CommandResult(argv, 0, "version\n", "")
        if argv[:2] == ("rsync", "--list-only"):
            return CommandResult(argv, 1, "", self.list_fail) if self.list_fail else CommandResult(argv, 0, self.listing, "")
        if argv[0] == "rsync":
            if self.transfer_fail:
                return CommandResult(argv, 23, "", "rsync error: some files could not be transferred")
            dest = argv[-1]
            have = len(open(dest, "rb").read()) if shutil.os.path.exists(dest) else 0
            with open(dest, "ab" if have else "wb") as f:           # --partial --inplace: continue after what is there
                f.write(CONTENT[have:])
            return CommandResult(argv, 0, "", "")
        return super().run(argv, timeout)


@pytest.fixture
def lab(tmp_path):
    prepare_presets(tmp_path)
    (tmp_path / "lab.key").write_text("key")
    (tmp_path / "lab.known").write_text("host key")
    return {"lab": {"user": "models", "address": "172.16.2.20", "key_file": "lab.key", "known_hosts_file": "lab.known", "remote_dir": "/"}}


def node(make_service, lab, ex=None, **kw):
    return make_service(ex or Rsync(), token=TOKEN, recipes_enabled=True, ssh_sources=lab, **kw)


def plan(svc, tmp_path, file="big.gguf", **extra):
    return svc.dispatch("recipe_plan", {"recipe": "model_copy_ssh", "params": {"source": "lab", "folder": str(tmp_path / "models"), "file": file, **extra}}, "t")


def run(svc, plan_id):
    return svc.jobs.result(svc.dispatch("recipe_apply", {"plan_id": plan_id}, "t")["job_id"], 20)


def test_the_plan_says_exactly_what_will_be_copied_and_with_which_key(make_service, tmp_path, lab):
    p = plan(node(make_service, lab), tmp_path)
    folder = str(tmp_path / "models")
    assert p["applicable"] and p["missing"] == []
    transfer = p["steps"][0]
    assert "(1600 bytes)" in transfer["description"] and transfer["argv"][0] == "rsync" and "--partial" in transfer["argv"] and "--inplace" in transfer["argv"]
    ssh = transfer["argv"][transfer["argv"].index("-e") + 1]
    assert "BatchMode=yes" in ssh and "StrictHostKeyChecking=yes" in ssh and f"UserKnownHostsFile={tmp_path / 'lab.known'}" in ssh and f"-i {tmp_path / 'lab.key'}" in ssh
    assert transfer["argv"][-2:] == ["models@172.16.2.20:/big.gguf", f"{folder}/big.gguf.part"]
    assert p["steps"][-1]["argv"] == ["mv", "-n", "--", f"{folder}/big.gguf.part", f"{folder}/big.gguf"]
    assert not any(s["argv"][0] in ("rm", "rmdir", "unlink", "shred", "cp", "sudo") for s in p["steps"])
    assert not (tmp_path / "models" / "big.gguf.part").exists()           # planning copies nothing


def test_applying_copies_checks_and_renames_last(make_service, tmp_path, lab):
    svc = node(make_service, lab)
    done = run(svc, plan(svc, tmp_path, sha256=SHA)["plan_id"])
    assert done["state"] == "done", done
    assert (tmp_path / "models" / "big.gguf").read_bytes() == CONTENT and not (tmp_path / "models" / "big.gguf.part").exists()
    out = svc.dispatch("node_models", {}, "t")
    assert any(m["file"] == "big.gguf" and m["size_bytes"] == 1600 for m in out["models"]) and out["downloading"] == []


def test_a_wrong_sha256_stops_before_the_rename_and_the_part_file_stays_visible(make_service, tmp_path, lab):
    svc = node(make_service, lab)
    done = run(svc, plan(svc, tmp_path, sha256="0" * 64)["plan_id"])
    assert done["state"] == "failed"
    assert not (tmp_path / "models" / "big.gguf").exists() and (tmp_path / "models" / "big.gguf.part").exists()
    d = svc.dispatch("node_models", {}, "t")["downloading"]
    assert d[0]["file"] == "big.gguf" and d[0]["part"] == "big.gguf.part" and d[0]["size_bytes"] == 1600


def test_a_failed_transfer_leaves_no_final_file(make_service, tmp_path, lab):
    svc = node(make_service, lab, Rsync(transfer_fail=True))
    assert run(svc, plan(svc, tmp_path)["plan_id"])["state"] == "failed" and not (tmp_path / "models" / "big.gguf").exists()


def test_a_stopped_copy_continues_from_the_part_file(make_service, tmp_path, lab):
    (tmp_path / "models").mkdir(exist_ok=True)
    (tmp_path / "models" / "big.gguf.part").write_bytes(CONTENT[:500])
    svc = node(make_service, lab)
    p = plan(svc, tmp_path)
    assert "already holds 500 of 1600 bytes" in p["already_done"][0]
    assert run(svc, p["plan_id"])["state"] == "done" and (tmp_path / "models" / "big.gguf").read_bytes() == CONTENT


def test_a_part_file_larger_than_the_source_is_not_continued(make_service, tmp_path, lab):
    (tmp_path / "models").mkdir(exist_ok=True)
    (tmp_path / "models" / "big.gguf.part").write_bytes(b"x" * 5000)
    p = plan(node(make_service, lab), tmp_path)
    assert not p["applicable"] and "larger" in p["missing"][0]


def test_an_existing_model_is_never_overwritten(make_service, tmp_path, lab):
    svc = node(make_service, lab)
    (tmp_path / "models" / "big.gguf").write_bytes(b"mine")
    p = plan(svc, tmp_path)
    assert not p["applicable"] and "never overwrites" in p["missing"][0] and (tmp_path / "models" / "big.gguf").read_bytes() == b"mine"


def test_a_plan_is_refused_if_the_file_appears_before_it_is_applied(make_service, tmp_path, lab):
    svc = node(make_service, lab)
    p = plan(svc, tmp_path)
    (tmp_path / "models" / "big.gguf").write_bytes(b"mine")
    with pytest.raises(Exception):
        svc.dispatch("recipe_apply", {"plan_id": p["plan_id"]}, "t")
    assert (tmp_path / "models" / "big.gguf").read_bytes() == b"mine"


def test_missing_key_or_host_keys_or_a_file_that_is_not_there_say_what_to_do(make_service, tmp_path, lab):
    (tmp_path / "lab.key").unlink()
    p = plan(node(make_service, lab), tmp_path)
    assert not p["applicable"] and "never creates a key" in p["missing"][0]
    (tmp_path / "lab.key").write_text("key")
    assert "cannot read big.gguf" in plan(node(make_service, lab, Rsync(list_fail="ssh: connect to host failed")), tmp_path)["missing"][0]
    assert "not a regular file" in plan(node(make_service, lab, Rsync(listing="drwxr-xr-x 4,096 2026/11/20 10:00:00 big.gguf\n")), tmp_path)["missing"][0]


def test_not_enough_free_space_is_said_before_anything_is_copied(make_service, tmp_path, lab, monkeypatch):
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr("ainode.recipes.shutil.disk_usage", lambda p: usage(10_000, 9_900, 100))
    p = plan(node(make_service, lab), tmp_path)
    assert not p["applicable"] and "not enough free space" in p["missing"][0]


@pytest.mark.parametrize("params", [{"source": "other"}, {"folder": "/etc"}, {"file": "../x.gguf"}, {"file": "a b.gguf"}, {"file": "x.bin"}, {"sha256": "ABC"}, {"extra": "1"}])
def test_only_a_listed_source_a_model_folder_and_a_plain_file_name_are_accepted(make_service, tmp_path, lab, params):
    svc = node(make_service, lab)
    base = {"source": "lab", "folder": str(tmp_path / "models"), "file": "big.gguf"}
    with pytest.raises(Exception):
        svc.dispatch("recipe_plan", {"recipe": "model_copy_ssh", "params": {**base, **params}}, "t")


def test_a_node_without_ssh_sources_refuses_the_recipe(make_service, tmp_path):
    prepare_presets(tmp_path)
    with pytest.raises(Exception, match="ssh_sources"):
        make_service(Rsync(), token=TOKEN, recipes_enabled=True).dispatch(
            "recipe_plan", {"recipe": "model_copy_ssh", "params": {"source": "lab", "folder": str(tmp_path / "models"), "file": "big.gguf"}}, "t")


# ── model_checksum (the way in by hand: the owner copies the file, the node hashes it) ────────────
def checksum(svc, tmp_path, **kw):
    started = svc.dispatch("model_checksum", {"folder": str(tmp_path / "models"), "file": "big.gguf", **kw}, "t")
    return svc.jobs.result(started["job_id"], 20)


def test_model_checksum_hashes_a_model_and_compares_with_the_one_on_its_page(make_service, tmp_path):
    svc = make_service()
    (tmp_path / "models" / "big.gguf").write_bytes(CONTENT)
    ok = checksum(svc, tmp_path, expected=SHA)
    assert ok["state"] == "done" and ok["result"] == {"folder": str(tmp_path / "models"), "file": "big.gguf", "size_bytes": 1600, "sha256": SHA, "matches": True}
    assert checksum(svc, tmp_path, expected="0" * 64)["result"]["matches"] is False
    assert checksum(svc, tmp_path)["result"]["matches"] is None


@pytest.mark.parametrize("args", [{"folder": "/etc", "file": "big.gguf"}, {"file": "big.gguf.part"}, {"file": "../x.gguf"}, {"file": "missing.gguf"}, {"expected": "xyz"}])
def test_model_checksum_reads_only_model_files_of_the_listed_folders(make_service, tmp_path, args):
    svc = make_service()
    (tmp_path / "models" / "big.gguf").write_bytes(CONTENT)
    (tmp_path / "models" / "big.gguf.part").write_bytes(CONTENT)
    with pytest.raises(Exception):
        svc.dispatch("model_checksum", {"folder": str(tmp_path / "models"), "file": "big.gguf", **args}, "t")


# ── the owner's list of machines in config.yaml ───────────────────────────────────────────────────
GOOD = {"user": "models", "address": "172.16.2.20", "key_file": "lab.key", "known_hosts_file": "lab.known", "remote_dir": "/"}


def test_ssh_sources_are_read_with_paths_next_to_the_config(tmp_path):
    cfg = load_config(write_config(tmp_path, ssh_sources={"lab": {**GOOD, "port": 2222}}))
    s = cfg.ssh_sources[0]
    assert (s.name, s.user, s.port, s.remote_dir) == ("lab", "models", 2222, "/") and s.key_file == (tmp_path / "lab.key").resolve()
    assert load_config(write_config(tmp_path)).ssh_sources == ()


@pytest.mark.parametrize("bad", [{"Lab": GOOD}, {"lab": {**GOOD, "user": "root"}}, {"lab": {**GOOD, "address": "-oProxyCommand=x"}}, {"lab": {**GOOD, "address": "a b"}},
                                 {"lab": {**GOOD, "port": 0}}, {"lab": {**GOOD, "key_file": "my key"}}, {"lab": {**GOOD, "remote_dir": "models"}},
                                 {"lab": {**GOOD, "remote_dir": "/a/../b"}}, {"lab": {**GOOD, "extra": 1}}, {"lab": {k: v for k, v in GOOD.items() if k != "key_file"}}, ["lab"]])
def test_a_bad_ssh_source_is_refused_at_load(tmp_path, bad):
    with pytest.raises(ConfigError):
        load_config(write_config(tmp_path, ssh_sources=bad))
