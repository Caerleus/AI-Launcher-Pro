"""Getting a model onto the node, way 2: the node's own door (model_share, the share token, /share/models) and the recipe model_copy that uses it."""
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from ainode.audit import AuditLog
from ainode.config import ConfigError, hash_token, load_config
from ainode.executor import CommandResult, SubprocessExecutor
from ainode.presets import load_presets
from ainode.profiles import load_profiles
from ainode.server import build_app
from ainode.service import NodeService
from ainode import tokens

from conftest import PORT, FakeExecutor, prepare_presets, write_config

MAIN = "main-token"
SHARE = "share-token"
CONTENT = bytes(range(256)) * 8                                  # 2048 bytes
SHA = hashlib.sha256(CONTENT).hexdigest()
BASE = f"http://127.0.0.1:{PORT}"


def sender(tmp_path, hermetic_machine, **overrides):
    """A node that serves its models: its own folder, config and audit log (tmp_path/'sender')."""
    home = tmp_path / "sender"
    home.mkdir()
    cfg = load_config(write_config(home, token_sha256=hash_token(MAIN), model_share=True, share_token_sha256=hash_token(SHARE), **overrides))
    svc = NodeService(cfg, load_presets(cfg.presets_dir), FakeExecutor(), AuditLog(cfg.audit_log), health_probe=lambda h, p: True, sleep=lambda s: None,
                      profiles=load_profiles(cfg.profiles_dir, load_presets(cfg.presets_dir), cfg),
                      proc_root=hermetic_machine / "proc", sys_root=hermetic_machine / "sys", dev_root=hermetic_machine / "dev", host_root=hermetic_machine / "host")
    return svc, home / "models"


def client(svc, token=SHARE):
    return TestClient(build_app(svc), base_url=BASE, headers={"Authorization": f"Bearer {token}"} if token else {})


@pytest.fixture
def door(tmp_path, hermetic_machine):
    svc, models = sender(tmp_path, hermetic_machine)
    (models / "big.gguf").write_bytes(CONTENT)
    return svc, models


# ── the sending side ──────────────────────────────────────────────────────────────────────────────
def test_a_node_that_does_not_share_says_nothing_about_it(tmp_path, hermetic_machine):
    home = tmp_path / "off"
    home.mkdir()
    cfg = load_config(write_config(home, token_sha256=hash_token(MAIN)))
    svc = NodeService(cfg, load_presets(cfg.presets_dir), FakeExecutor(), AuditLog(cfg.audit_log), health_probe=lambda h, p: True, sleep=lambda s: None,
                      proc_root=hermetic_machine / "proc", sys_root=hermetic_machine / "sys", dev_root=hermetic_machine / "dev", host_root=hermetic_machine / "host")
    for token in (SHARE, MAIN, None):
        assert client(svc, token).get("/share/models").status_code == 404


def test_only_the_share_token_opens_the_door_and_the_door_opens_nothing_else(door):
    svc, _ = door
    assert client(svc, None).get("/share/models").status_code == 401
    assert client(svc, "wrong").get("/share/models").status_code == 401
    assert client(svc, MAIN).get("/share/models").status_code == 401                 # the main token is not the share token
    assert client(svc, SHARE).get("/share/models").status_code == 200
    for path in ("/api/node_info", "/api/node_models", "/api/audit_tail", "/mcp"):
        assert client(svc, SHARE).get(path).status_code == 401, path                  # and the share token opens nothing but the door
    assert client(svc, MAIN).get("/api/node_info").status_code == 200


def test_the_listing_carries_a_hash_only_when_model_checksum_has_computed_it(door):
    svc, models = door
    c = client(svc)
    row = next(f for f in c.get("/share/models").json()["files"] if f["file"] == "big.gguf")
    assert row == {"file": "big.gguf", "size_bytes": 2048, "sha256": None}
    job = svc.dispatch("model_checksum", {"folder": str(models), "file": "big.gguf"}, "t")
    assert svc.jobs.result(job["job_id"], 20)["state"] == "done"
    assert next(f for f in c.get("/share/models").json()["files"] if f["file"] == "big.gguf")["sha256"] == SHA
    (models / "big.gguf").write_bytes(CONTENT + b"changed")                       # a changed file is not vouched for by the old hash
    assert next(f for f in c.get("/share/models").json()["files"] if f["file"] == "big.gguf")["sha256"] is None


def test_the_cache_survives_a_restart(door, tmp_path, hermetic_machine):
    svc, models = door
    svc.jobs.result(svc.dispatch("model_checksum", {"folder": str(models), "file": "big.gguf"}, "t")["job_id"], 20)
    assert svc.config.hashes_file.is_file()
    from ainode.models import HashCache
    assert HashCache(svc.config.hashes_file).get(models / "big.gguf") == SHA


def test_the_whole_file_a_range_and_the_size_are_served(door):
    svc, _ = door
    c = client(svc)
    assert c.get("/share/models/big.gguf").content == CONTENT
    part = c.get("/share/models/big.gguf", headers={"Range": "bytes=500-"})
    assert part.status_code == 206 and part.content == CONTENT[500:] and part.headers["content-range"] == "bytes 500-2047/2048"
    head = c.head("/share/models/big.gguf")
    assert head.status_code == 200 and head.headers["content-length"] == "2048"


def test_only_a_model_file_directly_in_a_preset_folder_is_served(door, tmp_path):
    svc, models = door
    (models / "big.gguf.part").write_bytes(b"half")
    (models / "_to_delete").mkdir()
    (models / "_to_delete" / "old.gguf").write_bytes(b"old")
    (tmp_path / "secret.gguf").write_bytes(b"secret")
    os.symlink(tmp_path / "secret.gguf", models / "link.gguf")
    c = client(svc)
    listed = {f["file"] for f in c.get("/share/models").json()["files"]}
    assert "big.gguf" in listed and not listed & {"big.gguf.part", "old.gguf", "link.gguf", "secret.gguf"}
    for name in ("big.gguf.part", "old.gguf", "link.gguf", "..%2Fsecret.gguf", "..%2F..%2Fetc%2Fpasswd", "x.bin", "missing.gguf", "%2Fetc%2Fpasswd"):
        assert c.get(f"/share/models/{name}").status_code == 404, name


def test_every_use_and_every_refusal_is_audited_without_the_token(door):
    svc, _ = door
    client(svc, "wrong-token-value").get("/share/models/big.gguf")
    c = client(svc)
    c.get("/share/models")
    c.get("/share/models/big.gguf", headers={"Range": "bytes=0-9"})
    log = svc.audit.path.read_text()
    lines = [json.loads(x) for x in log.splitlines()]
    assert [(l["action"], l["ok"]) for l in lines if l["source"] == "share"] == [("share_get", False), ("share_list", True), ("share_get", True)]
    assert lines[-1]["args"]["range"] == "bytes=0-9" and lines[-1]["client"]
    assert SHARE not in log and "wrong-token-value" not in log


def test_the_host_check_still_applies_to_the_door(door):
    svc, _ = door
    assert TestClient(build_app(svc), base_url="http://evil.example:8700", headers={"Authorization": f"Bearer {SHARE}"}).get("/share/models").status_code == 421


# ── config and tokens ─────────────────────────────────────────────────────────────────────────────
def test_sharing_needs_its_own_token(tmp_path):
    with pytest.raises(ConfigError, match="share_token_sha256"):
        load_config(write_config(tmp_path, model_share=True))
    with pytest.raises(ConfigError, match="different token"):
        load_config(write_config(tmp_path, model_share=True, token_sha256=hash_token("same"), share_token_sha256=hash_token("same")))
    for bad in ("abc", 5, "G" * 64):
        with pytest.raises(ConfigError):
            load_config(write_config(tmp_path, share_token_sha256=bad))
    with pytest.raises(ConfigError, match="model_share"):
        load_config(write_config(tmp_path, model_share="yes"))
    assert load_config(write_config(tmp_path)).model_share is False


def test_sharing_on_an_exposed_node_needs_tls(tmp_path):
    with pytest.raises(ConfigError, match="TLS"):
        load_config(write_config(tmp_path, model_share=True, share_token_sha256=hash_token(SHARE), token_sha256=hash_token(MAIN), network="any", bind="0.0.0.0"))


def test_share_peers_are_read_with_the_token_file_next_to_the_config(tmp_path):
    cfg = load_config(write_config(tmp_path, share_peers={"node_c": {"address": "10.0.3.1", "port": 8080, "token_file": "node_c.curl"}}))
    p = cfg.share_peers[0]
    assert (p.name, p.address, p.port, p.tls) == ("node_c", "10.0.3.1", 8080, False) and p.token_file == (tmp_path / "node_c.curl").resolve()
    assert load_config(write_config(tmp_path)).share_peers == ()


@pytest.mark.parametrize("bad", [{"Node_c": {}}, {"node_c": {"address": "a b", "port": 8080, "token_file": "t"}}, {"node_c": {"address": "-x", "port": 8080, "token_file": "t"}},
                                 {"node_c": {"address": "10.0.0.1", "port": 0, "token_file": "t"}}, {"node_c": {"address": "10.0.0.1", "port": 8080, "token_file": "my file"}},
                                 {"node_c": {"address": "10.0.0.1", "port": 8080, "token_file": "t", "tls": "yes"}}, {"node_c": {"address": "10.0.0.1", "port": 8080, "token_file": "t", "x": 1}},
                                 {"node_c": {"address": "10.0.0.1", "token_file": "t"}}, ["node_c"]])
def test_a_bad_share_peer_is_refused_at_load(tmp_path, bad):
    with pytest.raises(ConfigError):
        load_config(write_config(tmp_path, share_peers=bad))


def test_ainode_token_share_writes_the_share_hash_and_leaves_the_main_token_alone(tmp_path):
    cfg_path = write_config(tmp_path, token_sha256=hash_token(MAIN))
    r = tokens.write_token(cfg_path, share=True)
    assert r.token_file.name == "share_token.txt" and r.token_file.stat().st_mode & 0o777 == 0o600
    cfg = load_config(cfg_path)
    assert cfg.token_sha256 == hash_token(MAIN) and cfg.share_token_sha256 == hash_token(r.token) and cfg.share_token_sha256 != cfg.token_sha256
    assert tokens.check_token(cfg_path, share=True)[0] is True
    assert tokens.check_token(cfg_path)[0] is False or tokens.check_token(cfg_path)[1].endswith("token_sha256 in the config")      # token.txt does not exist here
    assert len(re.findall(r"^share_token_sha256:", cfg_path.read_text(), re.M)) == 1
    tokens.write_token(cfg_path, share=True, force=True)
    assert len(re.findall(r"^share_token_sha256:", cfg_path.read_text(), re.M)) == 1


# ── the receiving side: the recipe model_copy, with the other node played by a real door ──────────
class Neighbour(SubprocessExecutor):
    """The receiving node's real commands (stat, mv, sh); curl is played by calling the sender's real door in memory (token from the --config file, -C - as a Range)."""

    def __init__(self, door_client_factory):
        self.factory, self.calls = door_client_factory, []

    def run(self, argv, timeout=30.0):
        argv = tuple(argv)
        self.calls.append(argv)
        if argv[:2] == ("curl", "--version"):
            return CommandResult(argv, 0, "curl 8\n", "")
        if argv[0] != "curl":
            return super().run(argv, timeout)
        token = re.search(r"Bearer (\S+)\"", Path(argv[argv.index("--config") + 1]).read_text()).group(1)
        url = argv[-1]
        path = "/" + url.split("/", 3)[3]
        headers = {}
        dest = argv[argv.index("-o") + 1] if "-o" in argv else None
        have = os.path.getsize(dest) if dest and os.path.exists(dest) else 0
        if have:
            headers["Range"] = f"bytes={have}-"
        r = self.factory(token).get(path, headers=headers)
        if r.status_code >= 400:
            return CommandResult(argv, 22, "", f"curl: (22) The requested URL returned error: {r.status_code}")
        if dest is None:
            return CommandResult(argv, 0, r.text, "")
        with open(dest, "ab" if have else "wb") as f:
            f.write(r.content)
        return CommandResult(argv, 0, "", "")


@pytest.fixture
def pair(tmp_path, hermetic_machine, make_service):
    """The sender (a node with big.gguf, already hashed) and the receiver (the node under test, with the sender in share_peers)."""
    svc, models = sender(tmp_path, hermetic_machine)
    (models / "big.gguf").write_bytes(CONTENT)
    svc.jobs.result(svc.dispatch("model_checksum", {"folder": str(models), "file": "big.gguf"}, "t")["job_id"], 20)
    tok = tmp_path / "node_c.curl"
    tok.write_text(f'header = "Authorization: Bearer {SHARE}"\n')
    tok.chmod(0o600)
    ex = Neighbour(lambda token: client(svc, token))
    recv = make_service(ex, token=MAIN, recipes_enabled=True, share_peers={"node_c": {"address": "127.0.0.1", "port": PORT, "token_file": "node_c.curl"}})
    return svc, models, recv, ex


def plan(recv, tmp_path, file="big.gguf", peer="node_c"):
    return recv.dispatch("recipe_plan", {"recipe": "model_copy", "params": {"peer": peer, "folder": str(tmp_path / "models"), "file": file}}, "t")


def run(svc, plan_id):
    return svc.jobs.result(svc.dispatch("recipe_apply", {"plan_id": plan_id}, "t")["job_id"], 20)


def test_the_plan_names_the_other_nodes_hash_and_the_token_stays_in_its_file(pair, tmp_path):
    _, _, recv, ex = pair
    p = plan(recv, tmp_path)
    assert p["applicable"] and p["missing"] == []
    dl, check, mv = p["steps"]
    assert dl["argv"][-1] == f"{BASE}/share/models/big.gguf" and "(2048 bytes)" in dl["description"] and "-C" in dl["argv"] and "--config" in dl["argv"]
    assert check["argv"][-2:] == [SHA, str(tmp_path / "models" / "big.gguf.part")] and mv["argv"][-1] == str(tmp_path / "models" / "big.gguf")
    assert SHARE not in json.dumps(p) and all(SHARE not in " ".join(c) for c in ex.calls)
    assert not (tmp_path / "models" / "big.gguf.part").exists()


def test_applying_copies_through_the_door_checks_and_renames_last(pair, tmp_path):
    _, _, recv, _ = pair
    done = run(recv, plan(recv, tmp_path)["plan_id"])
    assert done["state"] == "done", done
    assert (tmp_path / "models" / "big.gguf").read_bytes() == CONTENT and not (tmp_path / "models" / "big.gguf.part").exists()


def test_a_stopped_copy_continues_with_a_range(pair, tmp_path):
    _, _, recv, ex = pair
    (tmp_path / "models" / "big.gguf.part").write_bytes(CONTENT[:700])
    p = plan(recv, tmp_path)
    assert "already holds 700 of 2048 bytes" in p["already_done"][0]
    assert run(recv, p["plan_id"])["state"] == "done" and (tmp_path / "models" / "big.gguf").read_bytes() == CONTENT


def test_a_file_that_changed_on_the_other_node_after_the_plan_is_refused_at_apply(pair, tmp_path):
    svc, models, recv, _ = pair
    p = plan(recv, tmp_path)
    (models / "big.gguf").write_bytes(bytes(reversed(CONTENT)))                    # the same size, other bytes: the other node's cached hash no longer applies
    with pytest.raises(Exception, match="no longer matches"):
        recv.dispatch("recipe_apply", {"plan_id": p["plan_id"]}, "t")
    assert not (tmp_path / "models" / "big.gguf").exists() and not (tmp_path / "models" / "big.gguf.part").exists()


def test_a_file_the_other_node_has_not_hashed_is_not_copied(pair, tmp_path):
    svc, models, recv, _ = pair
    (models / "new.gguf").write_bytes(b"n" * 100)
    p = plan(recv, tmp_path, "new.gguf")
    assert not p["applicable"] and "model_checksum" in p["missing"][0] and "has not hashed" in p["missing"][0]


def test_a_file_the_other_node_does_not_share_or_a_wrong_token_or_a_closed_door_say_what_to_do(pair, tmp_path):
    svc, models, recv, _ = pair
    assert "not among the files" in plan(recv, tmp_path, "nothing.gguf")["missing"][0]
    (tmp_path / "node_c.curl").write_text('header = "Authorization: Bearer nope"\n')
    p = plan(recv, tmp_path)
    assert not p["applicable"] and "cannot read the share listing" in p["missing"][0] and "model_share: true" in p["missing"][0] and "401" in p["missing"][0]


def test_the_token_file_must_exist_and_be_private(pair, tmp_path):
    _, _, recv, _ = pair
    (tmp_path / "node_c.curl").chmod(0o644)
    assert "chmod 600" in plan(recv, tmp_path)["missing"][0]
    (tmp_path / "node_c.curl").unlink()
    assert "does not exist" in plan(recv, tmp_path)["missing"][0]


def test_an_existing_model_is_never_overwritten_and_not_enough_space_is_said_first(pair, tmp_path, monkeypatch):
    _, _, recv, _ = pair
    from collections import namedtuple
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr("ainode.recipes.shutil.disk_usage", lambda p: usage(10_000, 9_900, 100))
    assert "not enough free space" in plan(recv, tmp_path)["missing"][0]
    (tmp_path / "models" / "big.gguf").write_bytes(b"mine")
    assert "never overwrites" in plan(recv, tmp_path)["missing"][0]


@pytest.mark.parametrize("params", [{"peer": "other"}, {"folder": "/etc"}, {"file": "../x.gguf"}, {"file": "a b.gguf"}, {"file": "x.bin"}, {"extra": "1"}])
def test_only_a_listed_peer_a_model_folder_and_a_plain_file_name_are_accepted(pair, tmp_path, params):
    _, _, recv, _ = pair
    base = {"peer": "node_c", "folder": str(tmp_path / "models"), "file": "big.gguf"}
    with pytest.raises(Exception):
        recv.dispatch("recipe_plan", {"recipe": "model_copy", "params": {**base, **params}}, "t")


def test_a_node_without_share_peers_refuses_the_recipe(make_service, tmp_path):
    with pytest.raises(Exception, match="share_peers"):
        make_service(FakeExecutor(), token=MAIN, recipes_enabled=True).dispatch(
            "recipe_plan", {"recipe": "model_copy", "params": {"peer": "node_c", "folder": str(tmp_path / "models"), "file": "big.gguf"}}, "t")
