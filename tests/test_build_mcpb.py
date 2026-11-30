import hashlib
import importlib.util
import inspect
import ipaddress
import json
import re
import zipfile
from pathlib import Path

import pytest

from conftest import REPO

SPEC = importlib.util.spec_from_file_location("build_mcpb", REPO / "scripts" / "build_mcpb.py")
build_mcpb = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(build_mcpb)


def test_archive_holds_exactly_the_manifest_and_the_placeholder(tmp_path):
    out = build_mcpb.build(out=tmp_path / "ai-node.mcpb")
    with zipfile.ZipFile(out) as z:
        assert z.namelist() == ["manifest.json", "bridge.js"]
        assert z.testzip() is None
        manifest = json.loads(z.read("manifest.json"))                      # valid JSON
        assert manifest == json.loads((REPO / "clients" / "claude-desktop" / "manifest.json").read_text())
        assert z.read("bridge.js").decode().startswith("// placeholder")


def test_the_build_is_reproducible(tmp_path):
    a = build_mcpb.build(out=tmp_path / "a.mcpb").read_bytes()
    b = build_mcpb.build(out=tmp_path / "b.mcpb").read_bytes()
    assert hashlib.sha256(a).digest() == hashlib.sha256(b).digest()


def test_the_default_output_is_ignored_by_git():
    default_out = inspect.signature(build_mcpb.build).parameters["out"].default
    assert default_out == REPO / "dist" / "ai-node.mcpb" and "dist/" in (REPO / ".gitignore").read_text().splitlines()


@pytest.mark.parametrize("content,problem", [("{not json", "not valid JSON"), ('{"name": "x"}', "lacks"),
                                              ('{"manifest_version":"0.3","name":"x","version":"1","server":{}}', "server.mcp_config")])
def test_a_broken_manifest_stops_the_build(tmp_path, content, problem):
    src = tmp_path / "src"
    src.mkdir()
    (src / "manifest.json").write_text(content)
    (src / "bridge.js").write_text("// x\n")
    with pytest.raises(build_mcpb.BuildError, match=problem):
        build_mcpb.build(src, tmp_path / "out.mcpb")
    assert not (tmp_path / "out.mcpb").exists()


def test_a_missing_placeholder_stops_the_build(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "manifest.json").write_text((REPO / "clients" / "claude-desktop" / "manifest.json").read_text())
    with pytest.raises(build_mcpb.BuildError, match="bridge.js"):
        build_mcpb.build(src, tmp_path / "out.mcpb")


def test_command_line_reports_errors_with_exit_code_1(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(build_mcpb, "SOURCE", tmp_path)                   # an empty folder: no manifest
    assert build_mcpb.main(["--out", str(tmp_path / "o.mcpb")]) == 1
    assert "build_mcpb:" in capsys.readouterr().err


# ── the manifest itself ───────────────────────────────────────────────────────────────────────────
def manifest():
    return json.loads((REPO / "clients" / "claude-desktop" / "manifest.json").read_text())


def test_the_manifest_asks_for_a_private_http_address():
    m = manifest()
    field = m["user_config"]["node_url"]
    assert field["required"] is True
    host = re.match(r"^http://([\d.]+):\d+/mcp$", field["default"]).group(1)
    assert ipaddress.ip_address(host).is_private
    cfg = m["server"]["mcp_config"]
    assert cfg["command"] == "npx" and "--allow-http" in cfg["args"] and "${user_config.node_url}" in cfg["args"]
    assert m["compatibility"]["platforms"] == ["linux"] and m["server"]["entry_point"] == "bridge.js"


def test_the_token_is_an_optional_sensitive_field_passed_as_the_authorization_header_argument():
    """Owner: the environment variable form did not work in Claude Desktop (the node answered 401), so the token is an argument."""
    m = manifest()
    token = m["user_config"]["node_token"]
    assert token["sensitive"] is True and token["required"] is False and "default" not in token        # never prefilled
    cfg = m["server"]["mcp_config"]
    assert "env" not in cfg
    args = cfg["args"]
    assert args[args.index("--header") + 1] == "Authorization: Bearer ${user_config.node_token}"        # the app substitutes the field in the argument
    assert sum("node_token" in a for a in args) == 1
    assert list(m["user_config"]) == ["node_url", "node_token"]


def expand(m, user_config):
    """What the app does with the manifest: replaces ${user_config.x} in the arguments and the environment."""
    def sub(text):
        return re.sub(r"\$\{user_config\.(\w+)\}", lambda g: user_config.get(g.group(1), ""), text)
    cfg = m["server"]["mcp_config"]
    return [cfg["command"], *[sub(a) for a in cfg["args"]]], {k: sub(v) for k, v in cfg.get("env", {}).items()}


TOKEN = "tkn-" + "Zq8Lw3xR5vN2mK7pD9sH4jF6bC1aE0yG"


def test_the_app_puts_the_token_in_the_header_argument_and_nowhere_else():
    """Known trade-off: an argument shows in the process list of the machine that runs Claude Desktop (not on the network)."""
    argv, env = expand(manifest(), {"node_url": "http://127.0.0.1:1/mcp", "node_token": TOKEN})
    assert env == {} and argv[argv.index("--header") + 1] == "Authorization: Bearer " + TOKEN
    assert sum(TOKEN in a for a in argv) == 1


def test_an_empty_token_gives_a_header_a_node_without_a_token_ignores():
    argv, env = expand(manifest(), {"node_url": "http://127.0.0.1:1/mcp"})
    assert env == {} and argv[argv.index("--header") + 1] == "Authorization: Bearer "


def _mcp_remote_ready() -> bool:
    import shutil
    import subprocess
    if shutil.which("npx") is None:
        return False
    try:
        return subprocess.run(["npx", "-y", "mcp-remote", "--help"], capture_output=True, timeout=120).returncode in (0, 1)
    except Exception:
        return False


@pytest.fixture(scope="module")
def mcp_remote():
    if not _mcp_remote_ready():
        pytest.skip("needs npx and mcp-remote (network)")


def run_through_mcp_remote(make_service, tmp_path, node_token, client_token):
    """A real node on a loopback port, the real mcp-remote started from the manifest, one initialize + tools/list over its stdio."""
    import json as _json
    import os
    import socket
    import subprocess
    import threading
    import time

    import uvicorn
    from ainode.server import build_app
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    svc = make_service(token=node_token, port=port)                              # the node checks the Host header against its own port
    server = uvicorn.Server(uvicorn.Config(build_app(svc), host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)
    argv, env = expand(manifest(), {"node_url": f"http://127.0.0.1:{port}/mcp", **({"node_token": client_token} if client_token else {})})
    p = subprocess.Popen(argv, env={**os.environ, **env}, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=tmp_path)
    try:
        def send(obj):
            p.stdin.write(_json.dumps(obj) + "\n")
            p.stdin.flush()
        send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}})
        send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tools, deadline, retries = None, time.time() + 90, 0
        import select
        while tools is None and time.time() < deadline and p.poll() is None:
            if select.select([p.stdout], [], [], 1)[0]:
                line = p.stdout.readline()
                if line.strip().startswith("{") and _json.loads(line).get("id") == 2:
                    reply = _json.loads(line)
                    if "result" in reply:
                        tools = reply["result"]["tools"]
                    elif retries < 3:                           # the bridge answered before the session was ready: ask again
                        retries += 1
                        time.sleep(1)
                        send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        cmdlines = [Path(f"/proc/{d}/cmdline").read_bytes() for d in os.listdir("/proc") if d.isdigit() and Path(f"/proc/{d}/cmdline").exists()]
        return tools, cmdlines, svc
    finally:
        p.kill()
        out, err = p.communicate()
        server.should_exit = True
        run_through_mcp_remote.logs = out + err


def test_through_the_real_mcp_remote_a_node_with_a_token_answers_and_the_token_stays_out_of_logs(make_service, tmp_path, mcp_remote):
    tools, _, svc = run_through_mcp_remote(make_service, tmp_path, TOKEN, TOKEN)
    assert tools and "node_status" in {t["name"] for t in tools}
    assert TOKEN not in run_through_mcp_remote.logs                             # not in mcp-remote's output
    assert TOKEN not in svc.audit.path.read_text() if svc.audit.path.exists() else True      # nor in the node's audit log


def test_through_the_real_mcp_remote_a_node_without_a_token_also_works_with_the_field_left_empty(make_service, tmp_path, mcp_remote):
    tools, _, _ = run_through_mcp_remote(make_service, tmp_path, None, None)
    assert tools, run_through_mcp_remote.logs
    assert "node_status" in {t["name"] for t in tools}


def test_through_the_real_mcp_remote_a_wrong_token_gets_no_tools(make_service, tmp_path, mcp_remote):
    tools, _, _ = run_through_mcp_remote(make_service, tmp_path, TOKEN, "wrong-" + TOKEN)
    assert not tools
