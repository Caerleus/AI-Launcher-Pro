"""A built-in speed test for a model that is already loaded, and the file that remembers the results so presets can be compared.

The test sends real requests to the model server (`/completion` with the prompt cache off, temperature 0) and reads the speeds the server itself measured
(`timings`): prefill is how fast it reads the prompt, generation how fast it writes. Nothing is installed and nothing outside the model server is touched.
Each result is one line of JSON in `benchmarks_file` (default benchmarks.jsonl next to config.yaml); a line that cannot be read is skipped, never fatal.
No result is ever thrown away: a full file moves to the archive, and is still read from there.
"""
from __future__ import annotations

import json
import statistics
import threading
import time
from pathlib import Path
from typing import Callable

from .statefile import archive, archived

FILLER = "The quick brown fox jumps over the lazy dog near the quiet river bank. "
MAX_PROMPT_TOKENS, MAX_GENERATE_TOKENS, MAX_REPEATS = 32768, 1024, 5
MIN_PROMPT_TOKENS = 16
STATS_ENV = "LLAMA_MOE_STATS_FILE"           # tandem writes its expert-cache counters to the file this variable names, about once a second
SETTLE = 1.5                                # seconds to wait after a run so the engine has written its last counters


class BenchmarkError(Exception):
    pass


def check_arguments(prompt_tokens: int, generate_tokens: int, repeats: int, context: int | None) -> None:
    for name, value in (("prompt_tokens", prompt_tokens), ("generate_tokens", generate_tokens), ("repeats", repeats)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise BenchmarkError(f"{name} must be a whole number")
    if not MIN_PROMPT_TOKENS <= prompt_tokens <= MAX_PROMPT_TOKENS:
        raise BenchmarkError(f"prompt_tokens must be between {MIN_PROMPT_TOKENS} and {MAX_PROMPT_TOKENS}")
    if not 1 <= generate_tokens <= MAX_GENERATE_TOKENS:
        raise BenchmarkError(f"generate_tokens must be between 1 and {MAX_GENERATE_TOKENS}")
    if not 1 <= repeats <= MAX_REPEATS:
        raise BenchmarkError(f"repeats must be between 1 and {MAX_REPEATS}")
    if context is not None and prompt_tokens + generate_tokens > context:
        raise BenchmarkError(f"prompt_tokens + generate_tokens ({prompt_tokens + generate_tokens}) do not fit in the context this model was loaded with ({context}): "
                             f"ask for fewer tokens or load it with a larger context")


def build_prompt(target_tokens: int, tokens_per_filler: float) -> str:
    n = max(1, round(target_tokens / max(tokens_per_filler, 0.1)))
    return FILLER * n


def parse_timings(body: str) -> dict | None:
    """One answer of /completion -> the numbers of this run, None when the server did not report its timings."""
    try:
        data = json.loads(body)
    except ValueError:
        return None
    t = data.get("timings") if isinstance(data, dict) else None
    if not isinstance(t, dict):
        return None
    prompt_n, gen_n = t.get("prompt_n"), t.get("predicted_n")
    pp, gp = t.get("prompt_per_second"), t.get("predicted_per_second")
    if not all(isinstance(x, (int, float)) for x in (prompt_n, gen_n, pp, gp)):
        return None
    return {"prompt_tokens": int(prompt_n), "generated_tokens": int(gen_n), "prefill_tps": round(float(pp), 2), "generation_tps": round(float(gp), 2)}


def run(post: Callable[[str, int, str, dict, float], tuple[int, str] | None], host: str, port: int, prompt_tokens: int, generate_tokens: int, repeats: int,
        progress: Callable[[str], None] = lambda s: None, timeout: float = 900.0) -> dict:
    """Calibrate how many tokens the filler text is (/tokenize), then `repeats` timed requests. Returns the medians and every run."""
    ratio = 1.0
    answer = post(host, port, "/tokenize", {"content": FILLER * 10}, 30.0)
    if answer and answer[0] == 200:
        try:
            ratio = len(json.loads(answer[1]).get("tokens", [])) / 10 or 1.0
        except (ValueError, AttributeError, TypeError):
            pass
    text = build_prompt(prompt_tokens, ratio)
    runs = []
    for i in range(repeats):
        progress(f"run {i + 1}/{repeats}")
        # the prompt differs from run to run in its first words, so no run can reuse the cache of the one before even if the server ignores cache_prompt
        reply = post(host, port, "/completion", {"prompt": f"[{i}] " + text, "n_predict": generate_tokens, "temperature": 0, "cache_prompt": False, "stream": False,
                                                  "ignore_eos": True}, timeout)
        if reply is None:
            raise BenchmarkError("the model server did not answer (it may have been stopped or ran out of memory)")
        if reply[0] != 200:
            raise BenchmarkError(f"the model server refused the request (HTTP {reply[0]}); a prompt this long may not fit its context")
        timings = parse_timings(reply[1])
        if timings is None:
            raise BenchmarkError("the model server answered without timings: it is not a llama.cpp server this test understands")
        runs.append(timings)
    return {"prompt_tokens": round(statistics.median(r["prompt_tokens"] for r in runs)), "generated_tokens": round(statistics.median(r["generated_tokens"] for r in runs)),
            "prefill_tps": round(statistics.median(r["prefill_tps"] for r in runs), 2), "generation_tps": round(statistics.median(r["generation_tps"] for r in runs), 2), "runs": runs}


def parse_stats(text: str) -> tuple[int, int] | None:
    """The last line of an engine's stats file -> (hits, misses) of the expert cache, None when there is no such line or no such numbers.
    The counters are cumulative since the engine started, so only the difference between two readings means anything."""
    for line in reversed((text or "").splitlines()):
        if not line.strip():
            continue
        try:
            d = json.loads(line)
        except ValueError:
            return None
        hits, misses = (d.get("hits"), d.get("misses")) if isinstance(d, dict) else (None, None)
        if all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in (hits, misses)):
            return hits, misses
        return None
    return None


def cache_rate(before: tuple[int, int] | None, after: tuple[int, int] | None) -> dict | None:
    """Hits and misses that happened between two readings, and the share of hits. None when a reading is missing, the counters went backwards (the engine restarted) or nothing was counted."""
    if before is None or after is None:
        return None
    hits, misses = after[0] - before[0], after[1] - before[1]
    if hits < 0 or misses < 0 or hits + misses == 0:
        return None
    return {"hits": hits, "misses": misses, "hit_rate": round(hits / (hits + misses), 4)}


class Results:
    """The JSON-lines file of past results."""

    def __init__(self, path: Path, clock: Callable[[], float] = time.time, max_rows: int = 0, archive_dir: Path | None = None):
        self.path, self._clock, self.max_rows, self.archive_dir = Path(path), clock, max_rows, archive_dir
        self._lock = threading.Lock()

    def add(self, record: dict) -> dict:
        record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(self._clock())), **record}
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.max_rows and self.archive_dir is not None and len(self._rows(self.path)) >= self.max_rows:
                try:
                    archive(self.path, self.archive_dir)
                except OSError:
                    pass                                     # it stays one longer file
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, separators=(",", ":")) + "\n")
        return record

    def read(self) -> list[dict]:
        """Every result ever made here, oldest first: the archive, then the current file."""
        with self._lock:                                     # not while the file is moving
            files = [*(archived(self.path, self.archive_dir) if self.archive_dir is not None else []), self.path]
            return [row for f in files for row in self._rows(f)]

    @staticmethod
    def _rows(path: Path) -> list[dict]:
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return []
        out = []
        for line in lines:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and "preset" in row:
                out.append(row)
        return out


def table(rows: list[dict]) -> list[dict]:
    """The newest result of every (preset, gpus, requested prompt size, generation size), sorted by prompt size then by generation speed, fastest first: the comparison."""
    latest: dict[tuple, dict] = {}
    for r in rows:
        latest[(r.get("preset"), tuple(r.get("gpus") or ()), r.get("requested_prompt_tokens"), r.get("requested_generate_tokens"))] = r
    keep = ("preset", "gpus", "context", "requested_prompt_tokens", "requested_generate_tokens", "prompt_tokens", "prefill_tps", "generation_tps", "moe_cache", "repeats", "time")
    return sorted(({k: r.get(k) for k in keep} for r in latest.values()), key=lambda r: (r["requested_prompt_tokens"] or 0, -(r["generation_tps"] or 0)))
