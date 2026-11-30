"""The Python snippet in clients/claude-desktop/README.md must really list a node's tools, so the README cannot drift from the node."""
import re
import socket
import threading
import time

import uvicorn

from ainode.server import build_app

from conftest import REPO

README = REPO / "clients" / "claude-desktop" / "README.md"


def snippet() -> str:
    text = README.read_text(encoding="utf-8")
    m = re.search(r"<!-- snippet:list-tools -->\n```python\n(.*?)```", text, re.S)
    assert m, "the list-tools snippet marker is missing from the README"
    return m.group(1)


def serve(svc, port):
    server = uvicorn.Server(uvicorn.Config(build_app(svc), host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            return server, thread
        time.sleep(0.05)
    raise AssertionError("test server did not start")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_the_readme_snippet_lists_the_tools_of_a_node_with_a_token(make_service, monkeypatch, capsys):
    port = free_port()
    svc = make_service(token="s3cret", port=port)
    server, thread = serve(svc, port)
    try:
        monkeypatch.setenv("NODE_URL", f"http://127.0.0.1:{port}/mcp")
        monkeypatch.setenv("NODE_TOKEN", "s3cret")
        exec(compile(snippet(), str(README), "exec"), {"__name__": "snippet"})
    finally:
        server.should_exit = True
        thread.join(timeout=5)
    out = capsys.readouterr().out
    assert f"{len(svc.actions())} tools:" in out and "preset_load_start" in out and "profile_list" in out


def test_the_readme_snippet_works_without_a_token_too(make_service, monkeypatch, capsys):
    port = free_port()
    svc = make_service(port=port)
    server, thread = serve(svc, port)
    try:
        monkeypatch.setenv("NODE_URL", f"http://127.0.0.1:{port}/mcp")
        monkeypatch.delenv("NODE_TOKEN", raising=False)
        exec(compile(snippet(), str(README), "exec"), {"__name__": "snippet"})
    finally:
        server.should_exit = True
        thread.join(timeout=5)
    assert "node_info" in capsys.readouterr().out
