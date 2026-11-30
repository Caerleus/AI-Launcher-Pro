"""Spotting a model that was started for a GPU but is really running on the CPU.

Two independent signs, both cheap:
- the model server's own start-up log says how many layers it put on the GPU ("offloaded 0/33 layers to GPU") or that it found no usable GPU;
- the speed while it works falls far below what this preset usually does (learned in memory since the node started, so it is empty after a restart).
"""
from __future__ import annotations

import re
import statistics
from collections import deque

_OFFLOAD = re.compile(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers\s+to\s+GPU", re.I)
_NO_GPU = re.compile(r"no usable GPU found|failed to initialize (?:CUDA|ROCm|HIP|Vulkan)|ggml_cuda_init: failed|no GPU (?:device )?(?:found|detected)", re.I)


def gpu_use_from_log(text: str) -> dict | None:
    """{"offloaded": n, "total": m} from the last 'offloaded n/m layers' line, {"no_gpu": True} when the log says there is none, None when it says nothing yet."""
    found = _OFFLOAD.findall(text)
    if found:
        n, m = found[-1]
        return {"offloaded": int(n), "total": int(m)}
    return {"no_gpu": True} if _NO_GPU.search(text) else None


def on_cpu_warning(preset: str, use: dict | None) -> str | None:
    if use is None:
        return None
    if use.get("no_gpu"):
        return f"model {preset} was started for a GPU but its log says no usable GPU was found: it is running on the CPU"
    if use["offloaded"] == 0 and use["total"] > 0:
        return f"model {preset} was started for a GPU but its log says 0 of {use['total']} layers are on the GPU: it is running on the CPU"
    return None


class SpeedBaseline:
    """The usual generation speed of each preset (tokens per second while working) and a test for 'far below it'."""

    RECENT, MINIMUM_HISTORY, FRACTION = 3, 12, 0.35

    def __init__(self, keep: int = 300):
        self._keep = keep
        self._speeds: dict[str, deque[float]] = {}

    def record(self, preset: str, tokens_per_second: float | None) -> None:
        if tokens_per_second and tokens_per_second > 0:
            self._speeds.setdefault(preset, deque(maxlen=self._keep)).append(float(tokens_per_second))

    def forget(self, preset: str) -> None:
        self._speeds.pop(preset, None)

    def slow(self, preset: str) -> tuple[float, float] | None:
        """(current, usual) when the last few readings are far below the earlier ones, else None."""
        v = list(self._speeds.get(preset, ()))
        if len(v) < self.MINIMUM_HISTORY + self.RECENT:
            return None
        usual, current = statistics.median(v[:-self.RECENT]), statistics.median(v[-self.RECENT:])
        return (round(current, 1), round(usual, 1)) if usual > 0 and current < self.FRACTION * usual else None
