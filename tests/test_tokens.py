import os
import stat

import pytest

from ainode import tokens
from ainode.cli import main, run_doctor
from ainode.config import find_duplicate_keys, hash_token, load_config

from conftest import PORT, FakeExecutor, write_config

H = "a" * 64


def active_lines(path):
    return [ln for ln in path.read_text().splitlines() if ln.startswith("token_sha256")]


# ── editing the config as text ────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("existing", [0, 1, 3])
def test_exactly_one_active_line_whatever_there_was(existing):
    text = "# my node\nname: n   # keep me\n" + "".join(f"token_sha256: {'b' * 64}\n" for _ in range(existing)) + "port: 8700\n"
    out = tokens.set_token_line(text, H)
    assert [ln for ln in out.splitlines() if ln.startswith("token_sha256")] == [f"token_sha256: {H}"]
    assert "# my node" in out and "name: n   # keep me" in out and "port: 8700" in out         # comments and layout survive


def test_a_commented_out_line_is_left_alone_and_a_missing_final_newline_is_handled():
    out = tokens.set_token_line("name: n\n# token_sha256: old   # paste here\nport: 8700", H)
    assert "# token_sha256: old   # paste here" in out and out.endswith(f"token_sha256: {H}\n") and "port: 8700\ntoken_sha256" in out


# ── writing ───────────────────────────────────────────────────────────────────────────────────────
def test_write_creates_a_private_file_and_a_matching_hash(tmp_path):
    cfg = write_config(tmp_path)
    old = os.umask(0)                                              # even with a wide-open umask the file must be 0600
    try:
        r = tokens.write_token(cfg)
    finally:
        os.umask(old)
    assert r.token_file == tmp_path / "token.txt" and stat.S_IMODE(r.token_file.stat().st_mode) == 0o600
    assert r.token_file.read_text().strip() == r.token
    assert active_lines(cfg) == [f"token_sha256: {hash_token(r.token)}"]
    assert load_config(cfg).token_matches(r.token)


def test_refuses_to_overwrite_a_token_file_and_changes_nothing(tmp_path):
    cfg = write_config(tmp_path)
    tokens.write_token(cfg)
    before, token_before = cfg.read_bytes(), (tmp_path / "token.txt").read_bytes()
    with pytest.raises(tokens.TokenError, match="--force"):
        tokens.write_token(cfg)
    assert cfg.read_bytes() == before and (tmp_path / "token.txt").read_bytes() == token_before


def test_force_replaces_both_and_the_old_token_stops_working(tmp_path):
    cfg = write_config(tmp_path)
    first = tokens.write_token(cfg)
    second = tokens.write_token(cfg, force=True)
    assert first.token != second.token and len(active_lines(cfg)) == 1
    assert not load_config(cfg).token_matches(first.token) and load_config(cfg).token_matches(second.token)


def test_custom_token_file_and_permissions_fixed_on_force(tmp_path):
    cfg = write_config(tmp_path)
    target = tmp_path / "secrets" / "node.token"
    target.parent.mkdir()
    target.write_text("old")
    target.chmod(0o644)
    tokens.write_token(cfg, target, force=True)
    assert stat.S_IMODE(target.stat().st_mode) == 0o600


def test_config_that_would_become_invalid_yaml_is_not_touched(tmp_path):
    cfg = write_config(tmp_path)
    cfg.write_text("name: [unclosed\n")
    with pytest.raises(tokens.TokenError):
        tokens.write_token(cfg)
    assert cfg.read_text() == "name: [unclosed\n" and not (tmp_path / "token.txt").exists()


# ── checking ──────────────────────────────────────────────────────────────────────────────────────
def test_check_works_both_ways(tmp_path):
    cfg = write_config(tmp_path)
    assert tokens.check_token(cfg)[0] is False                      # no token configured yet
    tokens.write_token(cfg)
    assert tokens.check_token(cfg)[0] is True
    (tmp_path / "token.txt").write_text("not-the-token\n")
    ok, why = tokens.check_token(cfg)
    assert ok is False and "does NOT match" in why
    (tmp_path / "token.txt").unlink()
    assert "not found" in tokens.check_token(cfg)[1]


# ── command line ──────────────────────────────────────────────────────────────────────────────────
def test_cli_write_never_prints_the_token_unless_asked(tmp_path, capsys):
    cfg = write_config(tmp_path)
    assert main(["token", "--write", str(cfg)]) == 0
    token = (tmp_path / "token.txt").read_text().strip()
    out = capsys.readouterr().out
    assert token not in out and "token.txt" in out
    assert main(["token", "--write", str(cfg), "--force", "--print"]) == 0
    assert (tmp_path / "token.txt").read_text().strip() in capsys.readouterr().out


def test_cli_check_exit_codes(tmp_path, capsys):
    cfg = write_config(tmp_path)
    main(["token", "--write", str(cfg)])
    assert main(["token", "--check", str(cfg)]) == 0
    (tmp_path / "token.txt").write_text("wrong\n")
    assert main(["token", "--check", str(cfg)]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_plain_token_command_still_prints_a_pair(capsys):
    assert main(["token"]) == 0
    assert "token_sha256:" in capsys.readouterr().out


# ── doctor ────────────────────────────────────────────────────────────────────────────────────────
def doctor(cfg):
    return {c.name: c for c in run_doctor(str(cfg), FakeExecutor(), check_port=False)}


def test_doctor_catches_duplicate_keys(tmp_path):
    cfg = write_config(tmp_path)
    with cfg.open("a") as f:
        f.write(f"token_sha256: {H}\ntoken_sha256: {'c' * 64}\n")
    d = doctor(cfg)
    assert d["duplicate keys"].status == "fail" and "token_sha256" in d["duplicate keys"].detail and "line" in d["duplicate keys"].detail


def test_duplicates_are_found_in_nested_mappings_too(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("gpus:\n  '0': [/dev/a]\n  '0': [/dev/b]\n")
    assert len(find_duplicate_keys(f)) == 1 and "gpus.0" in find_duplicate_keys(f)[0]


def test_doctor_token_file_checks(tmp_path):
    cfg = write_config(tmp_path)
    tokens.write_token(cfg)
    d = doctor(cfg)
    assert d["token file"].status == "ok" and "token file permissions" not in d
    (tmp_path / "token.txt").chmod(0o644)
    assert doctor(cfg)["token file permissions"].status == "warn"
    (tmp_path / "token.txt").write_text("other\n")
    assert doctor(cfg)["token file"].status == "fail"


def test_doctor_without_a_token_file_says_nothing_about_it(tmp_path):
    assert "token file" not in doctor(write_config(tmp_path))


# ── audit client address ──────────────────────────────────────────────────────────────────────────
def test_rest_calls_record_the_client_address(make_service):
    from starlette.testclient import TestClient
    from ainode.server import build_app
    svc = make_service()
    with TestClient(build_app(svc), base_url=f"http://127.0.0.1:{PORT}") as c:
        assert c.get("/api/node_info").status_code == 200
    entry = svc.audit.tail(5)[-1]
    assert entry["source"] == "rest" and entry["client"] == "testclient"
