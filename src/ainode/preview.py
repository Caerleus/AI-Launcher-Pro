"""A preview of the exact `docker run` a preset would start, and which engine argument wins when two of them say different things.

The launcher always writes its own llama-server arguments first (`-ngl 99`, `--flash-attn on`, `--parallel 1`, `--jinja`, the cache types...)
and the preset's `args` (then the backend extras) come last. llama-server reads its arguments in order, so the LAST one wins: a preset with
`-ngl auto` really runs with `auto`, and the `-ngl 99` before it is dead text. That was seen on NODE_A (the `flint-stock` preset) and nothing in the node said so.

Nothing here runs anything. Environment values that look like secrets are hidden in what is shown (never in what is run).
"""
from __future__ import annotations

import re
import shlex

# key -> (how it is shown, every spelling llama-server accepts, takes a value)
_OPTIONS: dict[str, tuple[str, tuple[str, ...], bool]] = {
    "model": ("-m", ("-m", "--model"), True),
    "ctx-size": ("--ctx-size", ("-c", "--ctx-size"), True),
    "cache-type-k": ("--cache-type-k", ("-ctk", "--cache-type-k"), True),
    "cache-type-v": ("--cache-type-v", ("-ctv", "--cache-type-v"), True),
    "flash-attn": ("--flash-attn", ("-fa", "--flash-attn"), True),
    "gpu-layers": ("-ngl", ("-ngl", "--gpu-layers", "--n-gpu-layers"), True),
    "parallel": ("--parallel", ("-np", "--parallel"), True),
    "threads": ("--threads", ("-t", "--threads"), True),
    "host": ("--host", ("--host",), True),
    "port": ("--port", ("--port",), True),
    "jinja": ("--jinja", ("--jinja", "--no-jinja"), False),
    "metrics": ("--metrics", ("--metrics", "--no-metrics"), False),
}
_BY_SPELLING = {spelling: key for key, (_, spellings, _) in _OPTIONS.items() for spelling in spellings}
_SECRET_ENV = re.compile(r"KEY|TOKEN|SECRET|PASS", re.IGNORECASE)


def parse(args: tuple[str, ...] | list[str], source: str) -> list[dict]:
    """The known options in a list of engine arguments, in order. Unknown options are skipped (they cannot be compared)."""
    out, i = [], 0
    while i < len(args):
        token = args[i]
        name, eq, inline = token.partition("=") if token.startswith("--") else (token, "", "")
        key = _BY_SPELLING.get(name)
        if key is None:
            i += 1
            if token.startswith("-") and i < len(args) and not args[i].startswith("-"):
                i += 1                                          # the value of an option this module does not know
            continue
        takes_value = _OPTIONS[key][2]
        if not takes_value:
            value, i = ("off" if name.startswith("--no-") else "on"), i + 1
        elif eq:
            value, i = inline, i + 1
        else:
            value, i = (args[i + 1] if i + 1 < len(args) else None), i + 2
        out.append({"key": key, "flag": _OPTIONS[key][0], "written_as": token, "value": value, "from": source})
    return out


def masked(argv: list[str] | tuple[str, ...]) -> list[str]:
    """argv for display: the value of `--env NAME=value` is hidden when NAME looks like a key, token, secret or password."""
    out = []
    for i, a in enumerate(argv):
        if i and argv[i - 1] == "--env" and "=" in a:
            name, _, _ = a.partition("=")
            a = f"{name}=***" if _SECRET_ENV.search(name) else a
        out.append(a)
    return out


def describe(plan) -> dict:
    """What `plan` (a launcher.LoadPlan) would run, and which of its engine arguments are replaced by a later one."""
    sources = [("node", plan.node_args), ("preset", plan.preset_args), (f"backend {plan.backend}", plan.backend_args)]
    seen: dict[str, list[dict]] = {}
    for source, args in sources:
        for occurrence in parse(args, source):
            seen.setdefault(occurrence["key"], []).append(occurrence)
    effective, overridden, warnings = [], [], []
    for key, chain in seen.items():
        last = chain[-1]
        effective.append({"flag": last["flag"], "value": last["value"], "from": last["from"]})
        earlier = [o for o in chain[:-1] if o["value"] != last["value"]]
        if not earlier:
            continue
        overridden.append({"flag": last["flag"], "wins": {"value": last["value"], "from": last["from"], "written_as": last["written_as"]},
                           "replaced": [{"value": o["value"], "from": o["from"]} for o in earlier]})
        shown = last["flag"]
        if key in ("host", "port"):
            warnings.append(f"{last['from']} changes {shown} to {last['value']}: the node publishes the container's port 8080 and waits for /health there, so the model may never become reachable")
        elif key == "model":
            warnings.append(f"{last['from']} replaces -m: the file loaded is {last['value']}, not the one the preset names")
    return {"preset": plan.preset_id, "gpu": plan.gpu, "context": plan.context, "container": plan.container, "image": plan.image, "backend": plan.backend,
            "port": plan.host_port, "model_dir": plan.model_dir,
            "command": shlex.join(masked(plan.argv)), "argv": masked(plan.argv),
            "engine_args": {"node": list(plan.node_args), "preset": list(plan.preset_args), "backend": list(plan.backend_args)},
            "effective": effective, "overridden": overridden, "warnings": warnings,
            "rule": "llama-server reads its arguments in order and the last one wins: preset args come after the node's, backend extras after those"}
