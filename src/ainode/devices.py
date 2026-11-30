"""Browsers the owner has registered as trusted, so the web page does not ask for the token again after a refresh.

How it works: the page asks for the token ONCE; the node then hands that browser its own random secret in a cookie and keeps only
the SHA-256 of it. The cookie is good for reading (GET /api/<read action>) and nothing else: no MCP, no POST, no level 1 or 2
action, so a stolen cookie can look but not touch. The owner can list and revoke devices with `ainode devices`. The token itself is
never stored in the browser.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import tempfile
import threading
import time
from pathlib import Path

COOKIE_NAME = "ainode_device"
MAX_DEVICES = 20
MAX_NAME = 40
_TOUCH_EVERY = 60.0                      # seconds: how often last_seen is written to disk


def _hash(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def clean_name(name: object) -> str:
    text = "".join(ch for ch in str(name or "") if ch.isprintable()).strip()
    return text[:MAX_NAME] or "browser"


class DeviceError(Exception):
    pass


class DeviceStore:
    def __init__(self, path: Path, clock=time.time):
        self.path, self._clock = Path(path), clock
        self._lock = threading.Lock()
        self._touched: dict[str, float] = {}

    def _load(self) -> list[dict]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        rows = data.get("devices") if isinstance(data, dict) else None
        return [r for r in rows if isinstance(r, dict) and r.get("id") and r.get("sha256")] if isinstance(rows, list) else []

    def _save(self, rows: list[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=self.path.name + ".")
        try:
            if hasattr(os, "fchmod"):
                os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"devices": rows}, f, indent=1)
            os.replace(tmp, self.path)
        except OSError:
            Path(tmp).unlink(missing_ok=True)
            raise

    def register(self, name: object, client: str | None) -> tuple[str, str]:
        """-> (device id, cookie value). The cookie value is shown here and nowhere else."""
        with self._lock:
            rows = self._load()
            if len(rows) >= MAX_DEVICES:
                raise DeviceError(f"{MAX_DEVICES} devices are already registered: revoke one first (ainode devices --revoke ID)")
            device_id, secret = secrets.token_hex(6), secrets.token_urlsafe(32)
            now = int(self._clock())
            rows.append({"id": device_id, "name": clean_name(name), "sha256": _hash(secret), "created": now, "last_seen": now, "last_ip": client})
            try:
                self._save(rows)
            except OSError as e:
                raise DeviceError(f"cannot write {self.path}: {e.strerror}") from None
            return device_id, f"{device_id}.{secret}"

    def verify(self, cookie: str | None, client: str | None = None) -> str | None:
        """The device id when the cookie is a registered, not revoked secret; None otherwise."""
        if not cookie or "." not in cookie:
            return None
        device_id, _, secret = cookie.partition(".")
        with self._lock:
            rows = self._load()
            row = next((r for r in rows if r["id"] == device_id), None)
            if row is None or not hmac.compare_digest(str(row["sha256"]), _hash(secret)):
                return None
            now = self._clock()
            if now - self._touched.get(device_id, 0.0) >= _TOUCH_EVERY:      # not on every request: the page polls
                self._touched[device_id] = now
                row["last_seen"], row["last_ip"] = int(now), client or row.get("last_ip")
                try:
                    self._save(rows)
                except OSError:
                    pass                                                       # a read-only disk must not lock the owner out
            return device_id

    def list(self) -> list[dict]:
        return [{k: r.get(k) for k in ("id", "name", "created", "last_seen", "last_ip")} for r in self._load()]

    def revoke(self, device_id: str) -> bool:
        with self._lock:
            rows = self._load()
            kept = [r for r in rows if r["id"] != device_id]
            if len(kept) == len(rows):
                return False
            self._save(kept)
            return True
