"""`lan_trust` (low protection): callers from a declared private LAN need no token; levels 2/3 may be on without one, but then ONLY that LAN is answered."""
import pytest
from starlette.testclient import TestClient

from ainode.cli import run_doctor
from ainode.config import ConfigError, hash_token, load_config
from ainode.server import build_app

from conftest import PORT, FakeExecutor, write_config

LAN = ["10.0.3.0/24", "10.0.4.0/24"]
BASE = f"http://127.0.0.1:{PORT}"


def cfg_of(tmp_path, **overrides):
    return load_config(write_config(tmp_path, **overrides))


def client_at(make_service, address, **kwargs):
    svc = make_service(**kwargs)
    c = TestClient(build_app(svc), base_url=BASE, client=(address, 50000))
    c.__enter__()
    return svc, c


def test_default_is_off_and_nothing_changes(tmp_path):
    cfg = cfg_of(tmp_path)
    assert cfg.lan_trust == () and cfg.lan_trusted("10.0.4.1") is False and cfg.lan_guard is False


def test_lan_trusted_matches_only_declared_networks(tmp_path):
    cfg = cfg_of(tmp_path, lan_trust=LAN)
    assert cfg.lan_trusted("10.0.4.1") and cfg.lan_trusted("::ffff:10.0.3.7")
    assert not cfg.lan_trusted("172.16.1.9") and not cfg.lan_trusted("8.8.8.8") and not cfg.lan_trusted(None) and not cfg.lan_trusted("testclient")


@pytest.mark.parametrize("bad", ["8.8.8.0/24", "100.64.0.0/10", "0.0.0.0/0", "not-a-network"])
def test_public_or_wide_networks_are_refused(tmp_path, bad):
    with pytest.raises(ConfigError):
        cfg_of(tmp_path, lan_trust=[bad])


def test_a_tailscale_range_is_accepted_only_if_declared_trusted(tmp_path):
    assert cfg_of(tmp_path, trusted_networks=["100.64.0.0/10"], lan_trust=["100.64.0.0/10"]).lan_trust


def test_refused_with_network_any(tmp_path):
    with pytest.raises(ConfigError, match="network: any"):
        cfg_of(tmp_path, network="any", bind="127.0.0.1", token_sha256=hash_token("t"), lan_trust=LAN)


@pytest.mark.parametrize("key,value", [("recipes_enabled", True), ("ui_control", True)])
def test_levels_need_a_token_unless_lan_trust(tmp_path, key, value):
    with pytest.raises(ConfigError):
        cfg_of(tmp_path, **{key: value})
    assert cfg_of(tmp_path, lan_trust=LAN, **{key: value}).lan_guard is True


def test_with_a_token_there_is_no_lan_guard(tmp_path):
    assert cfg_of(tmp_path, lan_trust=LAN, recipes_enabled=True, token_sha256=hash_token("t")).lan_guard is False


def test_no_token_and_levels_on_answers_only_the_lan(make_service):
    _, inside = client_at(make_service, "10.0.4.1", lan_trust=LAN, recipes_enabled=True)
    _, outside = client_at(make_service, "172.16.1.9", lan_trust=LAN, recipes_enabled=True)
    assert inside.get("/api/node_info").status_code == 200
    r = outside.get("/api/node_info")
    assert r.status_code == 403 and "lan_trust" in r.json()["error"]
    assert outside.get("/health").status_code == 200          # the green dot stays open


def test_with_a_token_the_lan_skips_it_and_others_still_need_it(make_service):
    _, inside = client_at(make_service, "10.0.4.1", token="s3cret", lan_trust=LAN)
    _, outside = client_at(make_service, "172.16.1.9", token="s3cret", lan_trust=LAN)
    assert inside.get("/api/node_info").status_code == 200
    assert outside.get("/api/node_info").status_code == 401
    assert outside.get("/api/node_info", headers={"Authorization": "Bearer s3cret"}).status_code == 200


def test_from_the_lan_the_shell_still_needs_a_browser_the_owner_registered(make_service):
    # no token is asked on the LAN, but turning the shell on still needs the registered browser's cookie
    _, c = client_at(make_service, "10.0.4.1", token="s3cret", lan_trust=LAN, ui_control=True)
    body = {"action": "shell_on", "args": {"word": "ACCETTO"}}
    r = c.post("/ui/act", json=body, headers={"X-AINode-UI": "1"})
    assert r.status_code == 403 and "a token alone is not enough" in r.json()["error"]
    assert c.post("/ui/register", json={"name": "laptop"}, headers={"Authorization": "Bearer s3cret"}).status_code == 200
    r = c.post("/ui/act", json=body, headers={"X-AINode-UI": "1"})
    assert r.status_code == 200 and r.json()["result"]["shell"]["state"] == "on"


def test_doctor_warns_about_low_protection(tmp_path):
    checks = {c.name: c for c in run_doctor(str(write_config(tmp_path, lan_trust=LAN, recipes_enabled=True)), FakeExecutor(), check_port=False)}
    assert checks["low protection"].status == "warn" and "WITHOUT a token" in checks["low protection"].detail
