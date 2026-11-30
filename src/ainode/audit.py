"""Append-only record of every call, whichever door it came through (MCP, REST, CLI)."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

_SECRET_WORDS = ("token", "password", "secret", "key", "authorization")


def _redact(value):
    if isinstance(value, dict):
        return {k: ("***" if any(w in str(k).lower() for w in _SECRET_WORDS) else _redact(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact(v) for v in value]
    return value


class AuditLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def record(self, *, source: str, action: str, args: dict, ok: bool, error: str | None = None, client: str | None = None) -> None:
        line = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "source": source, "action": action}
        if client:
            line["client"] = client                     # the address the call came from (REST and MCP over HTTP)
        line.update({"args": _redact(args), "ok": ok})
        if error:
            line["error"] = error
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")

    def tail(self, n: int = 50) -> list[dict]:
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            return []
        return [json.loads(x) for x in lines[-max(1, min(n, 500)):]]
