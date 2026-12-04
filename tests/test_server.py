import anyio
import pytest
from mcp.shared.memory import create_connected_server_and_client_session
from starlette.testclient import TestClient

from ainode.executor import CommandResult
from ainode.server import build_app

from conftest import PORT, FakeExecutor, ok

BASE = f"http://127.0.0.1:{PORT}"
SHUTDOWN = ("sudo", "-n", "/usr/sbin/shutdown", "-h", "+1", "Shutdown-requested-by-ainode")


@pytest.fixture
def client_for(make_service):
    clients = []

    def make(**kwargs):
        svc = make_service(**kwargs)
        c = TestClient(build_app(svc), base_url=BASE)
        c.__enter__()
        clients.append(c)
        return svc, c
    yield make
    for c in clients:
        c.__exit__(None, None, None)


def test_health_needs_no_token_and_says_nothing_else(client_for):
    _, c = client_for(token="s3cret")
    r = c.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "alive", "node": "test-node"}


def test_ui_page_is_served(client_for):
    _, c = client_for(token="s3cret")
    r = c.get("/ui")
    assert r.status_code == 200 and "AI node" in r.text
    assert r.headers["cache-control"] == "no-cache"                                   # a browser must not show the page of the node's previous version


def test_rest_read_and_level_one(client_for):
    _, c = client_for(executor=FakeExecutor({SHUTDOWN: CommandResult(SHUTDOWN, 0, "ok", "")}))
    assert c.get("/api/node_info").json()["result"]["name"] == "test-node"
    assert c.post("/api/node_shutdown").json()["result"]["done"] is True
    assert c.get("/api/audit_tail", params={"count": 5}).json()["result"][0]["action"] == "node_info"


def test_rest_refuses_level_one_in_read_only_mode(client_for):
    _, c = client_for(mode="read_only")
    r = c.post("/api/node_shutdown")
    assert r.status_code == 403 and "read_only" in r.json()["error"]


def test_rest_bad_arguments(client_for):
    _, c = client_for()
    assert c.get("/api/audit_tail", params={"count": "many"}).status_code == 422


def test_token_is_required_everywhere_but_health_and_ui(client_for):
    svc, c = client_for(token="s3cret")
    assert c.get("/api/node_info").status_code == 401
    assert c.get("/api/node_info", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert c.post("/mcp", json={}).status_code == 401
    assert c.get("/api/node_info", headers={"Authorization": "Bearer s3cret"}).status_code == 200
    assert "s3cret" not in (svc.config.audit_log.read_text() if svc.config.audit_log.exists() else "")


def test_wrong_host_header_is_refused(client_for):
    _, c = client_for()
    assert c.get("/api/node_info", headers={"Host": "evil.example:8700"}).status_code == 421
    assert c.get("/health", headers={"Host": "evil.example"}).status_code == 421


def test_mcp_tools_mirror_the_actions_with_read_only_hints(make_service):
    svc = make_service()
    mcp = build_app(svc).state.mcp

    async def run():
        async with create_connected_server_and_client_session(mcp._mcp_server) as client:
            tools = {t.name: t for t in (await client.list_tools()).tools}
            assert set(tools) == set(svc.actions())
            assert tools["node_info"].annotations.readOnlyHint is True
            assert tools["node_shutdown"].annotations.readOnlyHint is False
            res = await client.call_tool("node_info", {})
            assert not res.isError and "test-node" in res.content[0].text
            denied = await client.call_tool("audit_tail", {"count": "many"})
            assert denied.isError

    anyio.run(run)
    assert any(e["source"] == "mcp" and e["action"] == "node_info" for e in svc.audit.tail(20))


def test_mcp_respects_read_only_mode(make_service):
    svc = make_service(FakeExecutor(), mode="read_only")
    mcp = build_app(svc).state.mcp

    async def run():
        async with create_connected_server_and_client_session(mcp._mcp_server) as client:
            res = await client.call_tool("node_shutdown", {})
            assert res.isError and "read_only" in res.content[0].text

    anyio.run(run)


def test_rest_load_job_flow(client_for):
    def handler(argv):
        return ok(argv, "id") if argv[:2] in (("docker", "run"), ("docker", "rm"), ("docker", "ps")) else None
    _, c = client_for(executor=FakeExecutor(handler=handler))
    started = c.post("/api/preset_load_start", json={"preset": "example-model", "gpu": "0"})
    assert started.status_code == 200
    done = c.get("/api/job_result", params={"job_id": started.json()["result"]["job_id"], "wait": 10}).json()["result"]
    assert done["state"] == "done" and done["result"]["ready"] is True
    assert c.post("/api/preset_load_start", json={"preset": "nope", "gpu": "0"}).status_code == 422
    assert c.get("/api/job_result", params={"job_id": "nope"}).status_code == 404


def test_mcp_tools_do_not_expose_the_internal_context_argument(make_service):
    svc = make_service()
    mcp = build_app(svc).state.mcp

    async def run():
        async with create_connected_server_and_client_session(mcp._mcp_server) as client:
            tools = {t.name: t for t in (await client.list_tools()).tools}
            assert "ctx" not in tools["audit_tail"].inputSchema.get("properties", {})
            assert set(tools["audit_tail"].inputSchema["properties"]) == {"count"}
            assert set(tools["preset_load_start"].inputSchema["properties"]) == {"preset", "gpu", "context"}

    anyio.run(run)


def test_mcp_over_real_http_records_the_client_address(make_service):
    """The in-memory tests cannot see a request, so this one starts the real server on a loopback port."""
    import socket
    import threading
    import time

    import uvicorn
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    svc = make_service(token="s3cret", port=port)
    server = uvicorn.Server(uvicorn.Config(build_app(svc), host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    try:
        async def run():
            async with streamablehttp_client(f"http://127.0.0.1:{port}/mcp", headers={"Authorization": "Bearer s3cret"}) as (r, w, _):
                async with ClientSession(r, w) as client:
                    await client.initialize()
                    assert not (await client.call_tool("node_info", {})).isError
        anyio.run(run)
    finally:
        server.should_exit = True
        thread.join(timeout=5)
    entry = [e for e in svc.audit.tail(20) if e["source"] == "mcp" and e["action"] == "node_info"][-1]
    assert entry["client"] == "127.0.0.1"


def test_ui_page_has_a_theme_switch_and_both_palettes(client_for):
    _, c = client_for(token="s3cret")
    html = c.get("/ui").text
    assert 'id="theme"' in html and 'data-theme="dark"' in html and "prefers-color-scheme: dark" in html
