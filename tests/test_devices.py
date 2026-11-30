import json

import pytest

from ainode.cli import main as cli_main
from ainode.devices import MAX_DEVICES, DeviceError, DeviceStore, clean_name

from conftest import write_config
from test_server import client_for  # noqa: F401  (fixture)

TOKEN = "s3cret"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


# ── the store ────────────────────────────────────────────────────────────────────────────────
def test_register_keeps_only_a_hash_and_verifies(tmp_path):
    store = DeviceStore(tmp_path / "devices.json")
    device_id, cookie = store.register("Owner's laptop", "172.16.2.5")
    assert store.verify(cookie, "172.16.2.5") == device_id
    text = (tmp_path / "devices.json").read_text()
    assert cookie.partition(".")[2] not in text                      # the secret is not on disk, only its hash
    assert store.list()[0]["name"] == "Owner's laptop"


@pytest.mark.parametrize("cookie", [None, "", "nodot", "abc.def", "."])
def test_verify_refuses_garbage(tmp_path, cookie):
    store = DeviceStore(tmp_path / "devices.json")
    store.register("x", None)
    assert store.verify(cookie) is None


def test_wrong_secret_and_revoked_device_are_refused(tmp_path):
    store = DeviceStore(tmp_path / "devices.json")
    device_id, cookie = store.register("x", None)
    assert store.verify(f"{device_id}.wrong") is None
    assert store.revoke(device_id) is True and store.revoke(device_id) is False
    assert store.verify(cookie) is None


def test_limit_and_name_cleaning(tmp_path):
    store = DeviceStore(tmp_path / "devices.json")
    for i in range(MAX_DEVICES):
        store.register(f"d{i}", None)
    with pytest.raises(DeviceError, match="revoke one first"):
        store.register("one more", None)
    assert clean_name("  a\x00b\n" + "z" * 100) == "ab" + "z" * 38 and clean_name(None) == "browser"


def test_last_seen_is_not_written_on_every_request(tmp_path):
    now = [1000.0]
    store = DeviceStore(tmp_path / "devices.json", clock=lambda: now[0])
    _, cookie = store.register("x", "1.1.1.1")
    store.verify(cookie, "2.2.2.2")
    first = json.loads((tmp_path / "devices.json").read_text())["devices"][0]["last_ip"]
    now[0] += 5
    store.verify(cookie, "3.3.3.3")
    assert json.loads((tmp_path / "devices.json").read_text())["devices"][0]["last_ip"] == first == "2.2.2.2"


# ── through the web page's door ──────────────────────────────────────────────────────────────
def test_register_needs_the_token(client_for):
    _, c = client_for(token=TOKEN)
    assert c.post("/ui/register", json={"name": "x"}).status_code == 401
    assert c.get("/api/node_info").status_code == 401


def test_registered_browser_reads_without_the_token(client_for):
    svc, c = client_for(token=TOKEN)
    r = c.post("/ui/register", json={"name": "laptop"}, headers=AUTH)
    assert r.status_code == 200
    set_cookie = r.headers["set-cookie"].lower()
    assert "httponly" in set_cookie and "samesite=strict" in set_cookie
    assert c.get("/api/node_info").json()["result"]["name"] == "test-node"        # the cookie alone, no Authorization header
    assert any(line["action"] == "device_register" and line["source"] == "ui" for line in svc.audit.tail(10))


def test_the_cookie_cannot_do_more_than_read(client_for):
    _, c = client_for(token=TOKEN)
    c.post("/ui/register", json={"name": "laptop"}, headers=AUTH)
    assert c.post("/api/node_shutdown").status_code == 401           # no POST actions
    assert c.post("/mcp", json={}).status_code == 401                # no MCP
    assert c.post("/ui/register", json={"name": "again"}).status_code == 401   # cannot register more browsers


def test_forget_and_revoke_end_the_trust(client_for):
    svc, c = client_for(token=TOKEN)
    c.post("/ui/register", json={"name": "laptop"}, headers=AUTH)
    assert c.get("/api/node_info").status_code == 200
    assert c.post("/ui/forget").json()["result"]["forgotten"] is True
    assert c.get("/api/node_info").status_code == 401
    c.post("/ui/register", json={"name": "laptop"}, headers=AUTH)
    assert c.get("/api/node_info").status_code == 200
    store = DeviceStore(svc.config.devices_file)
    store.revoke(store.list()[0]["id"])
    assert c.get("/api/node_info").status_code == 401


def test_a_node_without_token_has_nothing_to_register(client_for):
    _, c = client_for()
    assert c.post("/ui/register", json={}).status_code == 400


def test_cli_lists_and_revokes(tmp_path, capsys):
    config = write_config(tmp_path)
    store = DeviceStore(tmp_path / "devices.json")
    device_id, _ = store.register("office", "10.0.0.9")
    assert cli_main(["devices", "--config", str(config)]) == 0
    assert device_id in capsys.readouterr().out
    assert cli_main(["devices", "--config", str(config), "--revoke", device_id]) == 0
    assert cli_main(["devices", "--config", str(config), "--revoke", device_id]) == 1
    assert cli_main(["devices", "--config", str(config)]) == 0 and "No trusted devices" in capsys.readouterr().out


def test_a_trusted_browsers_page_reads_are_not_audited_one_by_one(client_for):
    svc, c = client_for(token=TOKEN)
    c.post("/ui/register", json={"name": "laptop"}, headers=AUTH)
    before = len(svc.audit.tail(500))
    for _ in range(3):
        assert c.get("/api/node_info").status_code == 200           # the cookie, as the page does every few seconds
    assert len(svc.audit.tail(500)) == before
    assert c.get("/api/node_info", headers=AUTH).status_code == 200      # the same read with the token (an MCP client or a script) is recorded
    assert len(svc.audit.tail(500)) == before + 1
    assert c.get("/api/audit_tail", params={"count": "many"}).status_code == 422
    assert svc.audit.tail(1)[0]["ok"] is False                       # failures are always recorded
