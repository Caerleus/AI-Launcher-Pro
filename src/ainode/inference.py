"""What a llama.cpp server says about its own work: Prometheus text from /metrics (needs `--metrics`) and the slot list from /slots.

Readers and parsers only. Counters are turned into rates by comparing two readings (see `rates`), so a model that is idle shows no speed
instead of a misleading average.
"""
from __future__ import annotations

import json
import re

_LINE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{[^}]*\})?\s+([-+0-9.eEInfNa]+)\s*$")
WANTED = {
    "llamacpp:prompt_tokens_total": "prompt_tokens", "llamacpp:prompt_seconds_total": "prompt_seconds",
    "llamacpp:tokens_predicted_total": "generated_tokens", "llamacpp:tokens_predicted_seconds_total": "generated_seconds",
    "llamacpp:prompt_tokens_seconds": "prompt_tps_avg", "llamacpp:predicted_tokens_seconds": "generated_tps_avg",
    "llamacpp:requests_processing": "requests_processing", "llamacpp:requests_deferred": "requests_deferred",
    "llamacpp:kv_cache_usage_ratio": "kv_cache_ratio", "llamacpp:kv_cache_tokens": "kv_cache_tokens",
    "llamacpp:n_decode_total": "decode_calls",
}


def parse_metrics(text: str) -> dict:
    """Prometheus text -> the few numbers the page shows (missing ones are simply absent)."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        m = _LINE.match(line.strip())
        if m and m.group(1) in WANTED:
            try:
                out[WANTED[m.group(1)]] = float(m.group(2))
            except ValueError:
                continue
    return out


def parse_slots(text: str) -> dict | None:
    """/slots -> {"total": n, "busy": n, "context": n_ctx of the first slot}; None when it is not the list llama-server prints."""
    try:
        rows = json.loads(text)
    except ValueError:
        return None
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        return None
    busy = sum(1 for r in rows if r.get("is_processing"))
    ctx = next((r.get("n_ctx") for r in rows if isinstance(r.get("n_ctx"), int)), None)
    return {"total": len(rows), "busy": busy, "context": ctx}


def rates(previous: dict | None, now: dict) -> dict:
    """Tokens per second WHILE WORKING between two readings: tokens added divided by the seconds the server spent on them.
    None for a kind of work that did not happen in between (or after a restart, when the counters went back)."""
    out: dict[str, float | None] = {"prompt_tps": None, "generated_tps": None}
    if not previous:
        return out
    for kind in ("prompt", "generated"):
        tokens = now.get(f"{kind}_tokens", 0) - previous.get(f"{kind}_tokens", 0)
        seconds = now.get(f"{kind}_seconds", 0) - previous.get(f"{kind}_seconds", 0)
        if tokens > 0 and seconds > 0:
            out[f"{kind}_tps"] = round(tokens / seconds, 1)
    return out
