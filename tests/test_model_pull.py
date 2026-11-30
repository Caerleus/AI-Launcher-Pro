"""Getting a model onto the node from Hugging Face: the recipe model_pull (the Hub's commit pinned, curl, resumable, SHA-256 checked, renamed last)."""
import hashlib
import json
import shutil
from collections import namedtuple

import pytest

from ainode.config import ConfigError, load_config
from ainode.executor import CommandResult, SubprocessExecutor

from conftest import prepare_presets, write_config

TOKEN = "pull-test-token"
CONTENT = b"gguf-model-bytes" * 100                    # 1600 bytes
SHA = hashlib.sha256(CONTENT).hexdigest()
COMMIT = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
REPO = "acme/tiny-GGUF"


def hub(sha=SHA, size=1600, commit=COMMIT, name="big.gguf", lfs=True):
    sib = {"rfilename": name, "size": size}
    if lfs:
        sib["lfs"] = {"sha256": sha, "size": size}
    return json.dumps({"id": REPO, "sha": commit, "siblings": [{"rfilename": "README.md", "size": 10}, sib]})


class Curl(SubprocessExecutor):
    """The node's real commands (stat, mv, test, sh) on a temp folder; only curl is played: the Hub answers with `answer` and serves CONTENT."""

    def __init__(self, answer=None, api_fail=None, download_fail=False, corrupt=False):
        self.calls, self.answer, self.api_fail, self.download_fail, self.corrupt = [], answer or hub(), api_fail, download_fail, corrupt

    def run(self, argv, timeout=30.0):
        argv = tuple(argv)
        self.calls.append(argv)
        if argv[:2] == ("curl", "--version"):
            return CommandResult(argv, 0, "curl 8\n", "")
        if argv[0] == "curl" and "/api/models/" in argv[-1]:
            return CommandResult(argv, 22, "", self.api_fail) if self.api_fail else CommandResult(argv, 0, self.answer, "")
        if argv[0] == "curl":
            if self.download_fail:
                return CommandResult(argv, 56, "", "curl: (56) connection reset")
            dest = argv[argv.index("-o") + 1]
            have = len(open(dest, "rb").read()) if shutil.os.path.exists(dest) else 0
            data = (b"X" * len(CONTENT) if self.corrupt else CONTENT)
            with open(dest, "ab" if have else "wb") as f:           # -C -: continue after what is there
                f.write(data[have:])
            return CommandResult(argv, 0, "", "")
        return super().run(argv, timeout)


def node(make_service, ex=None, repos=(REPO,), **kw):
    return make_service(ex or Curl(), token=TOKEN, recipes_enabled=True, hf_repos=list(repos), **kw)


def plan(svc, tmp_path, file="big.gguf", repo=REPO, **extra):
    return svc.dispatch("recipe_plan", {"recipe": "model_pull", "params": {"repo": repo, "folder": str(tmp_path / "models"), "file": file, **extra}}, "t")


def run(svc, plan_id):
    return svc.jobs.result(svc.dispatch("recipe_apply", {"plan_id": plan_id}, "t")["job_id"], 20)


@pytest.fixture(autouse=True)
def presets(tmp_path):
    prepare_presets(tmp_path)


def test_the_plan_pins_the_commit_and_shows_the_hash_the_hub_states(make_service, tmp_path):
    p = plan(node(make_service), tmp_path)
    folder = str(tmp_path / "models")
    assert p["applicable"] and p["missing"] == []
    dl, check, mv = p["steps"]
    assert "(1600 bytes)" in dl["description"] and dl["argv"][0] == "curl" and "-C" in dl["argv"] and "-f" not in dl["argv"][:1] and "-fL" in dl["argv"]
    assert dl["argv"][-1] == f"https://huggingface.co/{REPO}/resolve/{COMMIT}/big.gguf" and dl["argv"][-3:-1] == ["-o", f"{folder}/big.gguf.part"]
    assert check["argv"][-2:] == [SHA, f"{folder}/big.gguf.part"] and "sha256sum" in check["argv"][2]
    assert mv["argv"] == ["mv", "-n", "--", f"{folder}/big.gguf.part", f"{folder}/big.gguf"]
    assert not any(s["argv"][0] in ("rm", "rmdir", "unlink", "shred", "cp", "sudo") for s in p["steps"])
    assert not (tmp_path / "models" / "big.gguf.part").exists()           # planning downloads nothing


def test_applying_downloads_checks_and_renames_last(make_service, tmp_path):
    svc = node(make_service)
    done = run(svc, plan(svc, tmp_path)["plan_id"])
    assert done["state"] == "done", done
    assert (tmp_path / "models" / "big.gguf").read_bytes() == CONTENT and not (tmp_path / "models" / "big.gguf.part").exists()
    assert any(m["file"] == "big.gguf" and m["size_bytes"] == 1600 for m in svc.dispatch("node_models", {}, "t")["models"])


def test_a_download_that_does_not_match_the_hub_hash_is_never_renamed(make_service, tmp_path):
    svc = node(make_service, Curl(corrupt=True))
    done = run(svc, plan(svc, tmp_path)["plan_id"])
    assert done["state"] == "failed"
    assert not (tmp_path / "models" / "big.gguf").exists() and (tmp_path / "models" / "big.gguf.part").exists()
    assert svc.dispatch("node_models", {}, "t")["downloading"][0]["part"] == "big.gguf.part"


def test_a_failed_download_leaves_no_final_file(make_service, tmp_path):
    svc = node(make_service, Curl(download_fail=True))
    assert run(svc, plan(svc, tmp_path)["plan_id"])["state"] == "failed" and not (tmp_path / "models" / "big.gguf").exists()


def test_a_stopped_download_continues_from_the_part_file(make_service, tmp_path):
    (tmp_path / "models" / "big.gguf.part").write_bytes(CONTENT[:500])
    svc = node(make_service)
    p = plan(svc, tmp_path)
    assert "already holds 500 of 1600 bytes" in p["already_done"][0] and "continues" in p["already_done"][0]
    assert run(svc, p["plan_id"])["state"] == "done" and (tmp_path / "models" / "big.gguf").read_bytes() == CONTENT


def test_a_complete_part_file_skips_the_download_and_is_still_checked(make_service, tmp_path):
    (tmp_path / "models" / "big.gguf.part").write_bytes(CONTENT)
    svc = node(make_service)
    p = plan(svc, tmp_path)
    assert len(p["steps"]) == 2 and p["steps"][0]["argv"][0] == "sh" and "only the check" in p["already_done"][0]
    assert run(svc, p["plan_id"])["state"] == "done"


def test_a_part_file_larger_than_the_hub_file_is_not_continued(make_service, tmp_path):
    (tmp_path / "models" / "big.gguf.part").write_bytes(b"x" * 5000)
    p = plan(node(make_service), tmp_path)
    assert not p["applicable"] and "larger" in p["missing"][0]


def test_an_existing_model_is_never_overwritten(make_service, tmp_path):
    (tmp_path / "models" / "big.gguf").write_bytes(b"mine")
    p = plan(node(make_service), tmp_path)
    assert not p["applicable"] and "never overwrites" in p["missing"][0] and (tmp_path / "models" / "big.gguf").read_bytes() == b"mine"


def test_a_plan_is_refused_if_the_file_appears_before_it_is_applied(make_service, tmp_path):
    svc = node(make_service)
    p = plan(svc, tmp_path)
    (tmp_path / "models" / "big.gguf").write_bytes(b"mine")
    with pytest.raises(Exception):
        svc.dispatch("recipe_apply", {"plan_id": p["plan_id"]}, "t")
    assert (tmp_path / "models" / "big.gguf").read_bytes() == b"mine"


def test_a_hub_that_cannot_be_reached_points_to_the_other_ways(make_service, tmp_path):
    p = plan(node(make_service, Curl(api_fail="curl: (6) Could not resolve host: huggingface.co")), tmp_path)
    assert not p["applicable"] and "Could not resolve host" in p["missing"][0] and "model_copy_ssh" in p["missing"][0] and "model_checksum" in p["missing"][0]


@pytest.mark.parametrize("answer, word", [
    ("not json", "not what was expected"),
    (json.dumps({"siblings": []}), "not what was expected"),
    (hub(commit="main"), "no commit"),
    (hub(name="other.gguf"), "not a file at the top"),
    (hub(lfs=False), "no SHA-256"),
    (hub(sha="XYZ"), "no SHA-256"),
    (hub(size=0), "no SHA-256"),
])
def test_an_answer_the_node_cannot_trust_means_nothing_is_downloaded(make_service, tmp_path, answer, word):
    p = plan(node(make_service, Curl(answer=answer)), tmp_path)
    assert not p["applicable"] and word in p["missing"][0]


def test_not_enough_free_space_is_said_before_anything_is_downloaded(make_service, tmp_path, monkeypatch):
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr("ainode.recipes.shutil.disk_usage", lambda p: usage(10_000, 9_900, 100))
    p = plan(node(make_service), tmp_path)
    assert not p["applicable"] and "not enough free space" in p["missing"][0]


@pytest.mark.parametrize("params", [{"repo": "evil/other"}, {"repo": "acme"}, {"repo": "../x/y"}, {"folder": "/etc"}, {"file": "../x.gguf"}, {"file": "a b.gguf"}, {"file": "x.bin"}, {"extra": "1"}])
def test_only_a_listed_repo_a_model_folder_and_a_plain_file_name_are_accepted(make_service, tmp_path, params):
    svc = node(make_service)
    base = {"repo": REPO, "folder": str(tmp_path / "models"), "file": "big.gguf"}
    with pytest.raises(Exception):
        svc.dispatch("recipe_plan", {"recipe": "model_pull", "params": {**base, **params}}, "t")


def test_a_node_without_hf_repos_refuses_the_recipe(make_service, tmp_path):
    with pytest.raises(Exception, match="hf_repos"):
        make_service(Curl(), token=TOKEN, recipes_enabled=True).dispatch(
            "recipe_plan", {"recipe": "model_pull", "params": {"repo": REPO, "folder": str(tmp_path / "models"), "file": "big.gguf"}}, "t")


# ── the token for restricted repos: a file curl reads, never an argument, never the text of the plan ──
def test_the_token_stays_in_a_file_that_curl_reads(make_service, tmp_path):
    tok = tmp_path / "hf.curl"
    tok.write_text('header = "Authorization: Bearer hf_SECRET"\n')
    tok.chmod(0o600)
    ex = Curl()
    svc = node(make_service, ex, hf_token_file="hf.curl")
    p = plan(svc, tmp_path)
    assert p["applicable"]
    assert "hf_SECRET" not in json.dumps(p) and all("hf_SECRET" not in " ".join(c) for c in ex.calls)
    assert p["steps"][0]["argv"][p["steps"][0]["argv"].index("--config") + 1] == str(tok.resolve())
    api = next(c for c in ex.calls if "/api/models/" in c[-1])
    assert "--config" in api                                                # a restricted repo's page needs it too


def test_a_token_file_that_others_can_read_or_that_is_missing_stops_the_plan(make_service, tmp_path):
    svc = node(make_service, hf_token_file="hf.curl")
    assert "does not exist" in plan(svc, tmp_path)["missing"][0]
    tok = tmp_path / "hf.curl"
    tok.write_text("header = x\n")
    tok.chmod(0o644)
    assert "chmod 600" in plan(node(make_service, hf_token_file="hf.curl"), tmp_path)["missing"][0]


# ── the owner's list in config.yaml ───────────────────────────────────────────────────────────────
def test_hf_repos_and_the_token_file_are_read_from_the_config(tmp_path):
    cfg = load_config(write_config(tmp_path, hf_repos=[REPO, REPO, "unsloth/Qwen3-4B-GGUF"], hf_token_file="hf.curl"))
    assert cfg.hf_repos == (REPO, "unsloth/Qwen3-4B-GGUF") and cfg.hf_token_file == (tmp_path / "hf.curl").resolve()
    off = load_config(write_config(tmp_path))
    assert off.hf_repos == () and off.hf_token_file is None


@pytest.mark.parametrize("bad", [{"hf_repos": "acme/x"}, {"hf_repos": ["acme"]}, {"hf_repos": ["acme/x/y"]}, {"hf_repos": ["-a/b"]}, {"hf_repos": [1]},
                                 {"hf_token_file": "my file"}, {"hf_token_file": 5}])
def test_a_bad_hf_setting_is_refused_at_load(tmp_path, bad):
    with pytest.raises(ConfigError):
        load_config(write_config(tmp_path, **bad))
