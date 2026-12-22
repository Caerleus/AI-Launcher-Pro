"""The load test of gpu_health: a short, fixed job on each idle card, to see its clocks under load and to measure a canary speed.

An idle card sits at its lowest clocks, so only a load tells a healthy card from one that is stuck. The owner names the job in `gpu_health.load_test` of config.yaml:
an image, the command to run in it (llama-bench on a small model is what the node was built for) and the folders it needs. The node starts it the way it starts a model
(`docker run` with the card's devices), one card at a time, only on cards no model is using, while it reads the clocks every second; then it removes the container.
Nothing is installed and nothing is kept but one small file with the best speed each card has shown (`baseline_file`): a card that later does much worse than that is slow.
"""
from __future__ import annotations

import json
import os
import re
import statistics
from dataclasses import dataclass
from pathlib import Path

_KEYS = {"image", "command", "volumes", "timeout_seconds", "at_start", "start_delay_seconds", "canary_min_pct", "baseline_file", "sibling_speed_warn_pct", "sibling_speed_crit_pct", "results_file"}


@dataclass(frozen=True)
class LoadTestSettings:
    image: str
    command: tuple[str, ...]                  # run inside `image`; the first word is the program (it replaces the image's entrypoint)
    volumes: tuple[str, ...] = ()             # `host:container[:ro]`, as docker takes them
    timeout_seconds: int = 120                # the job is stopped after this long
    at_start: bool = True                     # run once, a while after the node starts (a reboot of the machine included)
    start_delay_seconds: int = 60             # wait before that run: docker and the network need time after a boot
    canary_min_pct: int = 70                  # a prefill / generation speed under this % of the card's best is "slow"
    sibling_speed_warn_pct: int = 75          # the cards of one model run the same job in one pass: a card under this % of the best of them (prefill or generation) is warn
    sibling_speed_crit_pct: int = 50          # ... and under this % it is crit. They need no saved baseline, so the first run already tells a slow card from its siblings
    baseline_file: str = "gpu_canary.json"    # next to config.yaml; delete it to forget the best speeds (after a change of the model or of the power cap)
    results_file: str = "gpu_load_test.json"  # next to config.yaml: the last pass, so `ainode gpu-health` can show what the running node found


def parse_load_test(raw) -> LoadTestSettings | None:
    """The `load_test:` block of `gpu_health:`; ValueError says what to fix. None (or an empty block) = no load test."""
    if not raw:
        return None
    if not isinstance(raw, dict):
        raise ValueError("gpu_health.load_test must be a mapping (image, command, volumes, ...)")
    if unknown := sorted(set(raw) - _KEYS):
        raise ValueError(f"gpu_health.load_test: unknown key(s) {', '.join(unknown)}")
    image, command, volumes = raw.get("image"), raw.get("command"), raw.get("volumes") or []
    if not isinstance(image, str) or not image.strip() or image.startswith("-"):
        raise ValueError("gpu_health.load_test.image must be the name of a docker image")
    if (not isinstance(command, list) or not command or any(not isinstance(w, str) or not w for w in command) or len(command) > 64
            or command[0].startswith("-")):
        raise ValueError("gpu_health.load_test.command must be a list of words, the first one the program to run in the image (for example /app/llama-bench)")
    if not isinstance(volumes, list) or len(volumes) > 8 or any(not isinstance(v, str) or not re.fullmatch(r"/[^:\s]+:/[^:\s]+(:ro)?", v) for v in volumes):
        raise ValueError("gpu_health.load_test.volumes must be a list of /host/folder:/folder/in/container[:ro]")
    values: dict = {}
    for key, low, high in (("timeout_seconds", 10, 900), ("start_delay_seconds", 0, 3600), ("canary_min_pct", 1, 100), ("sibling_speed_warn_pct", 1, 100), ("sibling_speed_crit_pct", 1, 100)):
        if key in raw:
            v = raw[key]
            if isinstance(v, bool) or not isinstance(v, int) or not low <= v <= high:
                raise ValueError(f"gpu_health.load_test.{key} must be a whole number between {low} and {high}")
            values[key] = v
    if values.get("sibling_speed_crit_pct", 50) > values.get("sibling_speed_warn_pct", 75):
        raise ValueError("gpu_health.load_test.sibling_speed_crit_pct must not be above sibling_speed_warn_pct")
    if "at_start" in raw:
        if not isinstance(raw["at_start"], bool):
            raise ValueError("gpu_health.load_test.at_start must be true or false")
        values["at_start"] = raw["at_start"]
    for key in ("baseline_file", "results_file"):
        if key in raw:
            if not isinstance(raw[key], str) or not re.fullmatch(r"[\w.-]+", raw[key]):
                raise ValueError(f"gpu_health.load_test.{key} must be a file name (it is kept next to config.yaml)")
            values[key] = raw[key]
    return LoadTestSettings(image.strip(), tuple(command), tuple(volumes), **values)


def parse_bench(text: str) -> dict:
    """llama-bench's output (`-o json`, or its table) -> {"pp_tps": prefill speed, "tg_tps": generation speed}; what it does not show is left out."""
    out: dict[str, float] = {}
    try:
        rows = json.loads(text[text.index("["):text.rindex("]") + 1])
    except ValueError:
        rows = None
    if isinstance(rows, list):
        for r in rows:
            try:
                ts = float(r["avg_ts"])
                if int(r.get("n_prompt", 0)) > 0 and int(r.get("n_gen", 0)) == 0:
                    out["pp_tps"] = max(out.get("pp_tps", 0), ts)
                elif int(r.get("n_gen", 0)) > 0:
                    out["tg_tps"] = max(out.get("tg_tps", 0), ts)
            except (KeyError, TypeError, ValueError):
                continue
        if out:
            return out
    for kind, value in re.findall(r"\|\s*(pp|tg)\d+\s*\|\s*([\d.]+)", text):
        key = f"{kind}_tps"
        out[key] = max(out.get(key, 0), float(value))
    return out


def judge_samples(samples: list[dict], busy_min: int, clock_min: int, mem_min: int, need: int) -> dict:
    """What the clocks did while the job ran: `loaded` readings (busy at or over busy_min), the median core and memory clock as % of the top state, and `stuck`.
    `stuck` is None when it is not known, and `unknown` says why: `not_loaded` (fewer than `need` loaded readings: the job did not load the card) or `no_readings` (this driver gives
    no load or no clocks at all, which says nothing about the card). A clock the driver does not give is left out of the judgement."""
    loaded = [s for s in samples if s.get("busy_pct") is not None and s["busy_pct"] >= busy_min]
    core = [s["sclk_pct"] for s in loaded if s.get("sclk_pct") is not None]
    mem = [s["mclk_pct"] for s in loaded if s.get("mclk_pct") is not None]
    out = {"readings": len(samples), "loaded": len(loaded), "sclk_pct_median": statistics.median(core) if core else None,
           "mclk_pct_median": statistics.median(mem) if mem else None, "stuck": None, "unknown": None}
    if samples and all(s.get("busy_pct") is None for s in samples) or loaded and not core and not mem:
        out["unknown"] = "no_readings"
    elif len(loaded) < need:
        out["unknown"] = "not_loaded"
    else:
        out["stuck"] = any(median is not None and median < floor for median, floor in ((out["sclk_pct_median"], clock_min), (out["mclk_pct_median"], mem_min)))
    return out


def compare_siblings(runs: dict[str, dict]) -> dict[str, dict]:
    """The speed of each card of a model as a % of the best card of that model in the same pass: {address: {"pp_pct": .., "tg_pct": ..}}.
    `runs` is {address: {"model": vendor:device, "stuck": bool | None, "pp_tps": .., "tg_tps": ..}}. A model with one card gives nothing (nobody to compare with); a card whose
    clocks were found stuck is never the reference. The numbers come from this pass alone, so a card cannot be "the best by definition" because nothing was saved before."""
    out: dict[str, dict] = {}
    by_model: dict[str, list[str]] = {}
    for address, r in runs.items():
        if r.get("model") and any(k in r for k in ("pp_tps", "tg_tps")):
            by_model.setdefault(r["model"], []).append(address)
    for members in by_model.values():
        if len(members) < 2:
            continue
        best = {k: max((runs[a][k] for a in members if k in runs[a] and runs[a].get("stuck") is not True), default=0) for k in ("pp_tps", "tg_tps")}
        for a in members:
            pct = {f"{k[:2]}_pct": round(100 * runs[a][k] / best[k]) for k in ("pp_tps", "tg_tps") if k in runs[a] and best[k]}
            if pct:
                out[a] = pct
    return out


def write_json(path: Path, data) -> None:
    """Through a temporary file and a rename, so a power cut leaves the old file or the new one. A failing write is ignored: these files are a convenience."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass


class Baseline:
    """The best prefill and generation speed each card has shown, by the card's `unique_id` (its PCI address when the driver gives none: a card that moves then starts again), kept in a small JSON file; a file that cannot be read starts again empty."""

    def __init__(self, path: Path | None):
        self.path = path
        self.best: dict[str, dict[str, float]] = {}
        try:
            data = json.loads(path.read_text(encoding="utf-8")) if path else {}
            self.best = {str(a): {k: float(v) for k, v in d.items() if k in ("pp_tps", "tg_tps")} for a, d in data.items()}
        except (OSError, ValueError, AttributeError, TypeError):
            self.best = {}

    def compare(self, card: str, measured: dict) -> dict:
        """{"pp_pct": share of the best prefill speed, "tg_pct": the same for generation} for what was measured, against the best before this run."""
        before = self.best.get(card, {})
        return {f"{k[:2]}_pct": round(100 * measured[k] / before[k]) for k in ("pp_tps", "tg_tps") if k in measured and before.get(k)}

    def remember(self, card: str, measured: dict) -> None:
        """Raises the best speeds of a card that ran fine (never called for a stuck card, so a bad run cannot become the reference)."""
        best = self.best.setdefault(card, {})
        for k in ("pp_tps", "tg_tps"):
            if k in measured and measured[k] > best.get(k, 0):
                best[k] = measured[k]
        self._save()

    def forget_slot(self, address: str) -> None:
        """Drops a best speed kept under a PCI address (older versions did): it may be of another card that was in that slot."""
        if self.best.pop(address, None) is not None:
            self._save()

    def _save(self) -> None:
        if self.path:
            write_json(self.path, self.best)
