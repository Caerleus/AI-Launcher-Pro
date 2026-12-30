"""One process, one port: MCP (/mcp), REST (/api/<action>), health (/health) and the control room (/ui)."""
from __future__ import annotations

import functools
import inspect
import typing
from importlib import resources
from urllib.parse import urlparse

import anyio
from mcp.server.fastmcp import Context, FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse

from .config import url_host
from .devices import COOKIE_NAME, DeviceError, DeviceStore
from .permissions import Level
from .service import ActionError, NodeService

# Reachable without a token: the green dot, and the page itself (the page asks for the token to call the API).
_OPEN_PATHS = {"/health", "/ui"}
# The node's own door (model_share): a neighbour node fetches model files with a token of its own, the SHARE token, which opens nothing else. The guard leaves these paths to the
# handlers (they check that token and nothing else); the Host check above still applies to them.
SHARE_PREFIX = "/share/"
# What a trusted browser's page may DO, when the owner turned `ui_control` on: load and stop models, keep the node's profiles (save, set aside), run the speed test,
# power the node, and find or forget an image's engine. Nothing else (no recipe, no shell). The same permission levels still apply.
UI_ACTIONS = ("preset_load_start", "model_load_start", "preset_stop", "profile_load_start", "profile_stop", "profile_save", "profile_trash", "node_benchmark_start",
              "node_shutdown", "node_shutdown_cancel", "node_suspend", "node_wake", "image_engine_register", "image_engine_forget", "hardware_update", "shell_off", "shell_on", "model_checksum", "recipe_plan", "recipe_apply", "network_checks_set", "update_apply", "archive_trash")


class GuardMiddleware:
    """Pure ASGI middleware (safe with streaming MCP responses).

    - Host header must be acceptable (`NodeConfig.allows_host`): the node's own address and port, or a name listed in
      `allowed_hosts`; stops a web page on another machine from steering a browser at the node through a rebinding trick.
    - When a token is configured, everything except _OPEN_PATHS needs `Authorization: Bearer <token>`, unless the caller's address is inside `lan_trust` (low protection).
    - Without a token but with levels 2/3 or ui_control on (only allowed with `lan_trust`), callers outside `lan_trust` are refused (403).
    """

    def __init__(self, app, service: NodeService, devices: DeviceStore | None = None):
        self.app, self.service, self.devices = app, service, devices

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        if not self.service.config.allows_host(headers.get("host")):
            return await self._reject(scope, receive, send, 421, "unexpected Host header")
        if scope["path"] not in _OPEN_PATHS and not scope["path"].startswith(SHARE_PREFIX):
            cfg = self.service.config
            client = scope["client"][0] if scope.get("client") else None
            if cfg.lan_trusted(client):
                self._device(scope, headers)                     # low protection: no token needed here, but a registered browser is still known as one
            elif cfg.lan_guard:
                return await self._reject(scope, receive, send, 403, "outside lan_trust: this node runs without a token and only answers its trusted LAN")
            elif cfg.token_sha256:
                auth = headers.get("authorization", "")
                presented = auth[7:] if auth.lower().startswith("bearer ") else None
                if cfg.token_matches(presented):
                    self._device(scope, headers)           # the page sends the token too: a registered browser is still known as one
                elif not self._trusted_read(scope, headers):
                    return await self._reject(scope, receive, send, 401, "missing or wrong token")
        return await self.app(scope, receive, send)

    def _trusted_read(self, scope, headers) -> bool:
        """A registered browser (cookie) may READ: GET /api/... (those routes exist only for level 0 actions) and forget itself. Nothing else."""
        method, path = scope["method"], scope["path"]
        if not ((method == "GET" and path.startswith("/api/")) or (method == "POST" and path == "/ui/forget")
                or (method == "POST" and path == "/ui/act" and self.service.config.ui_control)):
            return False
        device = self._device(scope, headers)
        if device is not None:
            scope["ainode_device"] = device                      # only a cookie-only read is quiet in the audit log, as before
        return device is not None

    def _device(self, scope, headers):
        """The registered browser this request comes from (its cookie checked), or None; the handlers then see scope["ainode_browser"]."""
        if self.devices is None:
            return None
        cookies = {}
        for part in headers.get("cookie", "").split(";"):
            name, _, value = part.strip().partition("=")
            cookies[name] = value
        client = scope["client"][0] if scope.get("client") else None
        device = self.devices.verify(cookies.get(COOKIE_NAME), client)
        if device is not None:
            scope["ainode_browser"] = device                     # a registered browser, cookie checked: with or without the token
        return device

    @staticmethod
    async def _reject(scope, receive, send, status: int, message: str):
        await JSONResponse({"error": message}, status_code=status)(scope, receive, send)


def _client_of(ctx) -> str | None:
    """Address of the MCP caller when the call came over HTTP (None for in-memory sessions)."""
    try:
        request = ctx.request_context.request if ctx is not None else None
        return request.client.host if request is not None and request.client else None
    except Exception:
        return None


def _register_mcp_tools(mcp: FastMCP, service: NodeService) -> None:
    for name, fn in service.actions().items():
        read_only = service.level_of(fn) is Level.READ

        def make(name=name, fn=fn):
            @functools.wraps(fn)
            async def tool(*, ctx: Context | None = None, **kwargs):
                try:
                    return await anyio.to_thread.run_sync(functools.partial(service.dispatch, name, kwargs, "mcp", _client_of(ctx)))
                except ActionError as e:
                    raise ValueError(str(e)) from None
            # FastMCP injects the request context into a parameter annotated `Context`; the tool's visible arguments stay those of the action
            sig = inspect.signature(fn)
            tool.__signature__ = sig.replace(parameters=[*sig.parameters.values(),
                                                         inspect.Parameter("ctx", inspect.Parameter.KEYWORD_ONLY, annotation=Context, default=None)])
            tool.__annotations__ = {**typing.get_type_hints(fn), "ctx": Context}          # FastMCP finds the Context parameter from these
            return tool

        mcp.tool(name=name, description=inspect.getdoc(fn),
                 annotations=ToolAnnotations(readOnlyHint=read_only, openWorldHint=False))(make())


def _register_rest_routes(mcp: FastMCP, service: NodeService) -> None:
    def make(name: str, read_only: bool):
        async def handler(request: Request):
            args = dict(request.query_params)
            if not read_only:
                raw = await request.body()
                if raw:
                    try:
                        body = await request.json()
                    except ValueError:
                        return JSONResponse({"error": "body must be JSON"}, status_code=400)
                    if not isinstance(body, dict):
                        return JSONResponse({"error": "body must be a JSON object"}, status_code=400)
                    args.update(body)
            client = request.client.host if request.client else None
            # The page refreshes every few seconds: its reads are not logged one by one. Only for reads: a header proves nothing, so an action asked here never counts as the page's (that is /ui/act)
            page = read_only and ("ainode_device" in request.scope or request.headers.get("x-ainode-ui") == "1")
            try:
                result = await anyio.to_thread.run_sync(functools.partial(service.dispatch, name, args, "ui" if page else "rest", client, page))
            except ActionError as e:
                return JSONResponse({"error": str(e)}, status_code=e.http_status)
            return JSONResponse({"result": result})
        return handler

    for name, fn in service.actions().items():
        read_only = service.level_of(fn) is Level.READ
        mcp.custom_route(f"/api/{name}", methods=["GET"] if read_only else ["POST"])(make(name, read_only))


def build_app(service: NodeService):
    cfg = service.config
    # The MCP SDK has its own Host/Origin check. It is given the exact names the node answers to; when the node listens on every
    # interface it cannot know them (any local IP is valid), so it is switched off there and GuardMiddleware, which runs first
    # and applies the same rule to every route, is the only check.
    hosts = [] if cfg.bind.is_unspecified else [f"{url_host(cfg.bind)}:{cfg.port}"]
    hosts += [f"{h}:{cfg.port}" for h in cfg.allowed_hosts]
    mcp = FastMCP(f"ai-node-{cfg.name}", host=str(cfg.bind), port=cfg.port,
                  transport_security=TransportSecuritySettings(
                      enable_dns_rebinding_protection=not cfg.bind.is_unspecified, allowed_hosts=hosts,
                      allowed_origins=[f"{scheme}://{h}" for h in hosts for scheme in ("http", "https")]))
    _register_mcp_tools(mcp, service)
    _register_rest_routes(mcp, service)

    @mcp.custom_route("/health", methods=["GET"])
    async def health(request: Request):
        # The node's name is given only on a private network: an exposed node tells a stranger nothing but that it is up.
        return JSONResponse({"status": "alive"} if cfg.network == "any" else {"status": "alive", "node": cfg.name})

    @mcp.custom_route("/ui", methods=["GET"])
    async def ui(request: Request):
        return HTMLResponse(resources.files("ainode").joinpath("web/index.html").read_text(encoding="utf-8"),
                            headers={"Cache-Control": "no-cache"})                         # the page changes with the node's version: the browser asks again every time

    def share_denied(request: Request, action: str, args: dict):
        """None when the door is open to this request, else the JSON response to give. Every refusal and every use is audited; the token itself never is."""
        client = request.client.host if request.client else None
        if not cfg.model_share:
            return JSONResponse({"error": "not found"}, status_code=404)            # a node that does not share says nothing about it
        auth = request.headers.get("authorization", "")
        presented = auth[7:] if auth.lower().startswith("bearer ") else None
        if not cfg.share_token_matches(presented):
            service.audit.record(source="share", action=action, args=args, ok=False, error="missing or wrong share token", client=client)
            return JSONResponse({"error": "missing or wrong share token"}, status_code=401)
        return None

    @mcp.custom_route("/share/models", methods=["GET"])
    async def share_models(request: Request):
        denied = share_denied(request, "share_list", {})
        if denied is not None:
            return denied
        files = await anyio.to_thread.run_sync(service.share_listing)
        service.audit.record(source="share", action="share_list", args={"files": len(files)}, ok=True, client=request.client.host if request.client else None)
        return JSONResponse({"node": cfg.name, "files": files})

    @mcp.custom_route("/share/models/{file}", methods=["GET", "HEAD"])
    async def share_file(request: Request):
        name = request.path_params.get("file", "")
        denied = share_denied(request, "share_get", {"file": name})
        if denied is not None:
            return denied
        client = request.client.host if request.client else None
        path = await anyio.to_thread.run_sync(service.share_path, name)
        if path is None:
            service.audit.record(source="share", action="share_get", args={"file": name}, ok=False, error="not a shared file", client=client)
            return JSONResponse({"error": "not a shared file"}, status_code=404)
        if request.method == "GET":                                      # the range the neighbour asked for is in the audit line: a resumed download is visible there
            service.audit.record(source="share", action="share_get", args={"file": name, "range": request.headers.get("range")}, ok=True, client=client)
        return FileResponse(path, media_type="application/octet-stream")   # Starlette answers Range (so a stopped copy resumes), HEAD and If-Range

    devices = DeviceStore(cfg.devices_file)

    @mcp.custom_route("/ui/register", methods=["POST"])
    async def register_device(request: Request):
        # Reaches here only with the token (the guard asks for it): the page sends it once, and keeps nothing of it.
        if not cfg.token_sha256:
            return JSONResponse({"error": "this node has no token, so there is nothing to register"}, status_code=400)
        try:
            body = await request.json() if await request.body() else {}
        except ValueError:
            body = {}
        client = request.client.host if request.client else None
        try:
            device_id, cookie = await anyio.to_thread.run_sync(devices.register, body.get("name") if isinstance(body, dict) else None, client)
        except DeviceError as e:
            return JSONResponse({"error": str(e)}, status_code=409)
        service.audit.record(source="ui", action="device_register", args={"device": device_id, "name": body.get("name") if isinstance(body, dict) else None},
                             ok=True, client=client)
        response = JSONResponse({"result": {"device": device_id}})
        response.set_cookie(COOKIE_NAME, cookie, max_age=365 * 24 * 3600, httponly=True, samesite="strict", secure=cfg.tls, path="/")
        return response

    @mcp.custom_route("/ui/forget", methods=["POST"])
    async def forget_device(request: Request):
        device_id = request.cookies.get(COOKIE_NAME, "").partition(".")[0]
        if device_id:
            await anyio.to_thread.run_sync(devices.revoke, device_id)
        response = JSONResponse({"result": {"forgotten": bool(device_id)}})
        response.delete_cookie(COOKIE_NAME, path="/")
        return response

    @mcp.custom_route("/ui/act", methods=["POST"])
    async def act(request: Request):
        # The page's own buttons: load and stop a model or a profile (UI_ACTIONS), only when the owner set ui_control: true. A trusted browser (cookie, SameSite=Strict)
        # or the token gets here; on top of that the request must carry a header a foreign page cannot add, and an Origin, if sent, must be this node's own.
        if not cfg.ui_control:
            return JSONResponse({"error": "control from the page is off: the owner sets ui_control: true in config.yaml (a token is required)"}, status_code=403)
        if request.headers.get("x-ainode-ui") != "1":
            return JSONResponse({"error": "missing the X-AINode-UI header"}, status_code=403)
        origin = request.headers.get("origin")
        if origin and urlparse(origin).netloc != request.headers.get("host"):
            return JSONResponse({"error": "a request from another origin is refused"}, status_code=403)
        try:
            body = await request.json()
        except ValueError:
            body = None
        if not isinstance(body, dict) or not isinstance(body.get("action"), str) or not isinstance(body.get("args", {}), dict):
            return JSONResponse({"error": "send {\"action\": ..., \"args\": {...}}"}, status_code=400)
        if body["action"] not in UI_ACTIONS:
            return JSONResponse({"error": f"the page may only: {', '.join(UI_ACTIONS)}"}, status_code=403)
        if body["action"] in ("shell_on", "update_apply") and "ainode_browser" not in request.scope:
            return JSONResponse({"error": "this needs a browser the owner registered (ainode devices): a token alone is not enough"}, status_code=403)
        client = request.client.host if request.client else None
        try:
            result = await anyio.to_thread.run_sync(functools.partial(service.dispatch, body["action"], body.get("args", {}), "ui", client))
        except ActionError as e:
            return JSONResponse({"error": str(e)}, status_code=e.http_status)
        return JSONResponse({"result": result})

    app = mcp.streamable_http_app()
    app.add_middleware(GuardMiddleware, service=service, devices=devices)
    app.state.mcp = mcp          # lets tests talk to the MCP server in memory
    return app
