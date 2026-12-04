# Claude Desktop (Linux) client for an AI node

Claude Desktop loads MCP servers in one of two ways, depending on its version:
- **Extensions** (older versions; an `mcpServers` entry was ignored there): this folder holds the extension, see "Build and install".
- **`mcpServers` in `claude_desktop_config.json`** (versions with plugins instead of extensions, where there is no extensions page): see "Without extensions" below.

The extension is a small package that points the app at a node's MCP address. It starts `npx -y mcp-remote <node url> --allow-http`,
a bridge between the app (stdio) and the node (MCP over HTTP). Node.js 20 or newer must be installed on the machine that runs the app.

- `manifest.json`: the extension (two settings: `node_url`, and the optional `node_token`). The node must stay on a private IPv4 address, so `--allow-http` is used.
- `bridge.js`: a one-line placeholder the manifest format requires; the real server starts from `mcp_config`.

## Build and install
```
python scripts/build_mcpb.py          # -> dist/ai-node.mcpb (git ignores dist/)
```
In Claude Desktop: **Settings > Extensions > Install extension**, pick `dist/ai-node.mcpb`. The app warns that the extension is unsigned.
Then set the node address (for example `http://172.16.2.20:8700/mcp`) and, if the node has a token, the token (see "A node with a token").

## Without extensions: an `mcpServers` entry
In a version of the app that has no extensions page, add the node to `~/.config/Claude/claude_desktop_config.json` (keep a copy of the file first), then quit the app completely and start it again:
```json
{"mcpServers": {"ai-node-<name>": {
  "command": "npx",
  "args": ["-y", "mcp-remote", "http://<node address>:8700/mcp", "--allow-http", "--header", "Authorization:${AUTH_HEADER}"],
  "env": {"AUTH_HEADER": "Bearer <the content of the node's token.txt>"}}}}
```
Leave out `--header` and `env` for a node without a token. Unlike the extension, the token is read from an environment variable here, so it is not on the command line of `mcp-remote`; it is stored in clear in this file, so keep it readable by your user only (`chmod 600`). This form worked on Claude Desktop 18 (Linux) against a node with a token (the node answered and its tools appeared); no test in the repository runs it.

## Gotchas learned on the first real install (NODE_B, Linux)
These two come from the owner's install on the real app; they were not reproduced when this file was written.

1. **The required field `node_url` is not filled from the manifest default.** If the extension log says
   `No MCP config found for extension ...`, open the extension's settings, type the node address and save it.
2. **The app keeps the tool list of an MCP server in memory.** After the node gains new tools, disabling and re-enabling the
   extension is **not** enough, and neither is opening the app again (a second launch just exits, because the app is already running).
   Quit the app completely (menu Quit, or Ctrl+Q), check that `pgrep -f claude-desktop` prints nothing, then start it again.

## See what the node really offers (bypassing the client)
When the app shows fewer tools than expected, ask the node directly: an `initialize`, then `tools/list`, on `/mcp`, with
`Content-Type: application/json` and `Accept: application/json, text/event-stream`. The node answers with an event stream, so the reply is on a `data:` line.
The Python below needs nothing installed; the token (if the node has one) is read from the `NODE_TOKEN` environment variable of that shell, not typed in the script.

<!-- snippet:list-tools -->
```python
import json, os, urllib.request

URL = os.environ.get("NODE_URL", "http://172.16.2.20:8700/mcp")
TOKEN = os.environ.get("NODE_TOKEN", "")          # leave empty when the node has no token
HEAD = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
if TOKEN:
    HEAD["Authorization"] = "Bearer " + TOKEN


def post(body, session=None):
    req = urllib.request.Request(URL, json.dumps(body).encode(), {**HEAD, **({"Mcp-Session-Id": session} if session else {})})
    with urllib.request.urlopen(req, timeout=15) as r:
        text = r.read().decode()
        data = next((line[5:].strip() for line in text.splitlines() if line.startswith("data:")), text)   # the reply may be an event stream
        return r.headers.get("Mcp-Session-Id"), (json.loads(data) if data.strip() else None)


session, _ = post({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                   "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "check", "version": "1"}}})
post({"jsonrpc": "2.0", "method": "notifications/initialized"}, session)
_, reply = post({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, session)
print(len(reply["result"]["tools"]), "tools:", ", ".join(t["name"] for t in reply["result"]["tools"]))
```
Run it with `NODE_URL=http://172.16.2.20:8700/mcp python3 list_tools.py` (add `NODE_TOKEN="$(cat token.txt)"` for a node with a token).

The same with `curl` (node without a token; the session id comes back in a header and must be sent on the next calls):
```
URL=http://172.16.2.20:8700/mcp; H='Content-Type: application/json'; A='Accept: application/json, text/event-stream'
SID=$(curl -si -X POST "$URL" -H "$H" -H "$A" -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"check","version":"1"}}}' | awk 'tolower($1)=="mcp-session-id:" {print $2}' | tr -d '\r')
curl -s -X POST "$URL" -H "$H" -H "$A" -H "Mcp-Session-Id: $SID" -d '{"jsonrpc":"2.0","method":"notifications/initialized"}'
curl -s -X POST "$URL" -H "$H" -H "$A" -H "Mcp-Session-Id: $SID" -d '{"jsonrpc":"2.0","id":2,"method":"tools/list"}'
```
With a token, give curl the header from a file so the token does not appear in the process list: `printf 'Authorization: Bearer %s\n' "$(cat token.txt)" > hdr.txt`
and add `-H @hdr.txt` to each call (curl 7.55 or newer). Without the header the node answers `401`.

## Harmless lines in the node's log
These appear in the log of the node (`ainode serve`) when a client connects through `mcp-remote`:

| Line | Why |
|---|---|
| `POST /mcp ... 404` (and `GET /mcp ... 404`) right after the node restarted | the client still holds the old session id; it opens a new session and carries on (checked: the request that followed the restart succeeded) |
| `GET /mcp ... 400` | the client's first `GET /mcp` arrives without a session id |
| `GET /.well-known/oauth-* ... 404` (also `openid-configuration`) | the client checks whether the server uses OAuth; the node has none. On a node **with a token** these probes get `401` instead of `404`, because everything except `/health` and `/ui` needs the token |

## A node with a token
The node can require `Authorization: Bearer <token>` (`ainode token --write config.yaml`). The extension has an **optional, sensitive field `node_token`** (version 1.1.0 and later). Leave it empty for a node without a token;
for a node with one, paste the token into the field (the content of the node's `token.txt`; the field is stored by the app as a sensitive setting).

How it reaches the node: the manifest passes `--header 'Authorization: Bearer ${user_config.node_token}'` to `mcp-remote` as an **argument**, and the app substitutes the field.
Trade-off, chosen because the environment-variable form did not work in Claude Desktop (the node answered 401): the token is then **in the command line** of the `mcp-remote` process, so it shows in `ps` and `/proc/<pid>/cmdline` of the machine that runs Claude Desktop (not on the network). Use it on a computer you alone use.

What is checked by the test suite (`tests/test_build_mcpb.py`), with the real `mcp-remote` started from the manifest's own arguments and environment against a real node on a loopback port (the test is skipped when `npx` or the network is not there):
- a node with a token answers `tools/list` through `mcp-remote`; the token is not in `mcp-remote`'s output and not in the node's audit log (it is in the process's command line, see above);
- a node without a token works with the field left empty (the header is then `Authorization: Bearer `, which a node without a token ignores);
- a wrong token gets no tools.
`mcp-remote` writes only the header **name** to its log (`Using custom headers: Authorization`), never the value.

**Not verified (it needs the real app).** Two things, and the token must never reach a log:
- How Claude Desktop substitutes `${user_config.node_token}` in `env` when the optional field is **left empty**: an empty value (what the tests assume), the literal text `${user_config.node_token}` (a node without a token still ignores it, a node with a token answers `401`), or an error.
- Whether the app writes an extension's environment, arguments or settings into its own log files.
After the first start with a token, look for it in the app's logs before trusting the setup: `grep -rl "<the token>" ~/.config/Claude/logs` must print nothing. If it prints a file, remove the extension and its saved setting and do not use it.

Findings behind this design (`mcp-remote` 0.15.2, Node 22): with no header, `mcp-remote` falls back to OAuth discovery and exits without a tool; with the token in the `--header` argument it works but the token is visible in `ps`; the form with `AUTH_HEADER` in the environment kept the token out of the arguments but did not work from the extension in Claude Desktop (401), so the extension does not use it; the same form worked from an `mcpServers` entry (see "Without extensions").

## A node with a self-signed certificate (HTTPS)
If the node serves HTTPS (`tls_cert` / `tls_key` in its config) with a certificate that no public authority signed, `mcp-remote` (Node.js) does not trust it.
Never switch certificate checking off (`NODE_TLS_REJECT_UNAUTHORIZED=0`, `--insecure` and the like): give Node the certificate instead, with `NODE_EXTRA_CA_CERTS`.

Checked with `mcp-remote` 0.15.2 on Node 22 against a real node with a throw-away certificate, run from a shell:

| Situation | Result |
|---|---|
| Self-signed certificate, no `NODE_EXTRA_CA_CERTS` | fails at once: `Fatal error: TypeError: fetch failed`, cause `DEPTH_ZERO_SELF_SIGNED_CERT` ("self-signed certificate"); no tool is returned |
| `NODE_EXTRA_CA_CERTS=/path/to/cert.pem` (the node's own certificate file) | works: `initialize` and the whole tool list, by IP address and by name |
| The certificate does not list the address or name in the URL | fails with `ERR_TLS_CERT_ALTNAME_INVALID` ("Hostname/IP does not match certificate's altnames"), even though the certificate is trusted |
| `NODE_EXTRA_CA_CERTS` points at another certificate | fails with `DEPTH_ZERO_SELF_SIGNED_CERT` again |
| `NODE_EXTRA_CA_CERTS` points at a file that does not exist | Node prints `Warning: Ignoring extra certs from ..., load failed` and the connection fails as in the first row |

So the certificate must carry the address or name clients use as a *subject alternative name*, and that name must also be in the node's `allowed_hosts` if it is not the node's IP address. For example:
```
openssl req -x509 -newkey rsa:2048 -nodes -keyout key.pem -out cert.pem -days 365 -subj "/CN=ai-node" \
  -addext "subjectAltName=DNS:node.lan,IP:172.16.2.20"
```
and `tls_cert: cert.pem`, `tls_key: key.pem`, `allowed_hosts: [node.lan]` in the node's config; copy only `cert.pem` (never the key) to the machine that runs the app.
The manifest default is an `http://` address; with TLS set `node_url` to `https://...`.

**Not verified** (it needs the real app): how to give `NODE_EXTRA_CA_CERTS` to the extension that Claude Desktop starts. The usual way is to set the variable for the process
that launches the app (for example starting the app from a shell where it is exported, or in the desktop entry); I did not test that the app passes its environment on to the
extension, nor that a variable set in the manifest's `env` (it would need a new `user_config` field for the path) is honoured. I also did not test Node's option to use the system certificate store.

## What was and was not verified
Checked here, with `mcp-remote` 0.15.2 on Node 22 against the real node (open and with a token): the tool list over MCP (the full list, not counted here), the harmless log lines above,
the session recovery after a restart, the token handling facts above, and both snippets (Python, `curl`). The Python snippet is also run by the test suite.

Not checked, because it needs the real app or a real network (the self-signed certificate case above is checked from a shell only): installing the `.mcpb` and how Claude Desktop treats it (including the two gotchas, taken from the owner's report),
`--allow-http` for a LAN address (here `mcp-remote` also worked without it on `127.0.0.1`; the manifest keeps it because the node speaks plain `http://` on the LAN, which is the setup of the owner's install),
and anything on Windows or macOS (the manifest says `linux`).
